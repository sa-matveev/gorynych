"""Признаки Ridge Clean из Feature_Engineering для последнего минутного бара."""

from collections.abc import Collection, Sequence
from math import ceil

import numpy as np
import pandas as pd

from schemas import MinuteBar, RawSeries, TradingPeriod

TIMEZONE = "Europe/Moscow"
MINUTE = pd.Timedelta(minutes=1)
HISTORY_CUTOFF = pd.Timestamp("2019-01-01", tz=TIMEZONE)
MIN_VALID_RATIO = 0.8
MINUTE_WINDOWS = (5, 10, 20, 40, 60, 120)
DAY_WINDOWS = (1, 3, 5, 10, 20, 60, 120, 252)
STATISTICS = ("mean", "std", "min", "max", "skew")
CALENDAR_COLUMNS = ("session", "phase", "day_type")


def _prices(bars: Sequence[MinuteBar], label: str) -> pd.Series:
    index = pd.to_datetime([bar.ts_msk for bar in bars], utc=True).tz_convert(TIMEZONE)
    if index.has_duplicates:
        raise ValueError(f"В {label} повторяется временная метка.")
    return pd.Series([bar.close for bar in bars], index=index, dtype="float64").sort_index()


def _calendar(periods: Sequence[TradingPeriod]) -> pd.DataFrame:
    calendar = pd.DataFrame({
        "start": pd.to_datetime([period.start for period in periods], utc=True).tz_convert(TIMEZONE),
        "end": pd.to_datetime([period.end for period in periods], utc=True).tz_convert(TIMEZONE),
        "session": [period.session for period in periods],
        "phase": [period.phase for period in periods],
        "day_type": [period.day_type for period in periods],
    }).sort_values("start", ignore_index=True)
    if calendar["start"].lt(calendar["end"].shift()).any():
        raise ValueError("Торговые интервалы пересекаются.")
    return calendar


def _classify_bars(index: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.DataFrame:
    first = calendar["end"].searchsorted(index, side="right")
    stop = calendar["start"].searchsorted(index + MINUTE, side="left")
    # Как в ноутбуке, присваиваем метки только при пересечении с одним интервалом.
    matched = stop - first == 1
    labels = pd.DataFrame("unknown", index=index, columns=CALENDAR_COLUMNS)
    labels.loc[matched, :] = calendar.loc[first[matched], list(CALENDAR_COLUMNS)].to_numpy()
    return labels


def _log_returns(log_prices: pd.Series, session: pd.Series | None = None) -> pd.Series:
    times = log_prices.index.to_series()
    dates = times.dt.normalize()
    contiguous = times.diff().eq(MINUTE) & dates.eq(dates.shift())
    if session is not None:
        contiguous &= session.eq(session.shift())
    return log_prices.diff().where(contiguous)


def _intraday_features(log_prices: pd.Series, returns: pd.Series) -> dict[str, float]:
    last_bar = returns.index[-1]
    features = {"log_return_1m": float(returns.iat[-1])}
    lag_times = [last_bar - lag * MINUTE for lag in range(1, 41)]
    lag_values = returns.reindex(lag_times).to_numpy(dtype="float32")
    features.update({f"log_return_1m_lag_{lag}": float(value) for lag, value in enumerate(lag_values, 1)})

    squared = returns ** 2
    has_returns = returns.notna().any()
    for window in MINUTE_WINDOWS:
        min_periods = ceil(window * MIN_VALID_RATIO)
        rolling = returns.rolling(f"{window}min", min_periods=min_periods, closed="right")
        for name in STATISTICS:
            value = getattr(rolling, name)().iat[-1] if has_returns else np.nan
            features[f"return_{name}_{window}m"] = float(np.float32(value))
        variance = squared.rolling(f"{window}min", min_periods=min_periods, closed="right").sum().iat[-1]
        features[f"realized_vol_{window}m"] = float(np.float32(np.sqrt(variance)))
        old_price = log_prices.get(last_bar - window * MINUTE, np.nan)
        features[f"cumulative_return_{window}m"] = float(np.float32(log_prices.iat[-1] - old_price))

    # Квантили характеризуют 120 минут до текущего бара.
    prior_returns = returns.rolling("120min", min_periods=ceil(120 * MIN_VALID_RATIO), closed="left")
    features["return_q05_120m"] = float(np.float32(prior_returns.quantile(0.05).iat[-1]))
    features["return_q95_120m"] = float(np.float32(prior_returns.quantile(0.95).iat[-1]))
    return features


def _daily_features(daily_log_prices: pd.Series) -> dict[str, float]:
    returns = daily_log_prices.diff()
    squared = returns ** 2
    has_returns = returns.notna().any()
    features = {"daily_log_return": float(returns.iat[-1])}
    for window in DAY_WINDOWS:
        min_periods = ceil(window * MIN_VALID_RATIO)
        variance = squared.rolling(window, min_periods=min_periods).sum().iat[-1]
        if window > 1:
            rolling = returns.rolling(window, min_periods=min_periods)
            for name in STATISTICS:
                value = getattr(rolling, name)().iat[-1] if has_returns else np.nan
                features[f"daily_return_{name}_{window}d"] = float(np.float32(value))
            accumulated = daily_log_prices.diff(window).iat[-1]
            features[f"daily_cumulative_return_{window}d"] = float(np.float32(accumulated))
            features[f"daily_realized_vol_{window}d"] = float(np.float32(np.sqrt(variance)))

        ewma_variance = squared.ewm(halflife=window, adjust=True, ignore_na=False).mean().iat[-1]
        if np.isnan(variance):
            ewma_variance = np.nan
        features[f"daily_ewma_vol_halflife_{window}d"] = float(np.float32(np.sqrt(ewma_variance)))
    return features


def _expected_minutes(candle_index: pd.DatetimeIndex, calendar: pd.DataFrame) -> pd.Series:
    actual = candle_index.tz_localize(None)
    counts = actual.normalize().value_counts(sort=False).sort_index()
    starts = calendar["start"].dt.tz_localize(None)
    periods = pd.DataFrame({
        "start": starts,
        "end": calendar["end"].dt.tz_localize(None),
        "date": starts.dt.normalize(),
        "session": calendar["session"],
    })
    excluded = periods["session"].eq("evening") & periods["date"].between("2020-06-22", "2020-08-02")
    periods = periods.loc[~excluded & periods["date"].isin(counts.index)]
    for day, intervals in periods.groupby("date"):
        left = actual.searchsorted(day)
        right = actual.searchsorted(day + pd.Timedelta(days=1))
        expected = actual[left:right]
        for start, end in intervals[["start", "end"]].itertuples(index=False, name=None):
            planned = pd.date_range(start.floor("min"), end.ceil("min"), freq=MINUTE, inclusive="left")
            expected = expected.union(planned)
        counts.at[day] = len(expected)
    return counts


def _minute_ewma_features(
    returns: pd.Series, candles: pd.Series, calendar: pd.DataFrame
) -> dict[str, float]:
    # До 2019 года исходная история минутных доходностей взята из свечей MOEX.
    historical = _log_returns(np.log(candles.loc[candles.index < HISTORY_CUTOFF]))
    recent = returns.loc[returns.index >= HISTORY_CUTOFF]
    history = pd.concat([historical, recent])
    dates = history.index.tz_localize(None).normalize()
    expected = _expected_minutes(candles.index, calendar)
    if not dates.unique().difference(expected.index).empty:
        raise ValueError("Добавьте свечи MOEX для прошлых торговых дат, представленных в bars.")
    valid = history.groupby(dates).count().reindex(expected.index, fill_value=0)
    squares = (history ** 2).groupby(dates).sum().reindex(expected.index, fill_value=0.0)

    features = {}
    for window in DAY_WINDOWS:
        valid_count = valid.rolling(window, min_periods=window).sum().iat[-1]
        expected_count = expected.rolling(window, min_periods=window).sum().iat[-1]
        volatility = np.nan
        if valid_count / expected_count >= MIN_VALID_RATIO:
            weighted_squares = squares.ewm(halflife=window, adjust=True, ignore_na=False).mean().iat[-1]
            weighted_count = valid.ewm(halflife=window, adjust=True, ignore_na=False).mean().iat[-1]
            volatility = np.sqrt(weighted_squares / weighted_count)
        features[f"minute_ewma_vol_halflife_{window}d"] = float(np.float32(volatility))
    return features


def calculate_features(
    series: RawSeries, selected_names: Collection[str]
) -> tuple[dict[str, float], dict[str, str]]:
    prices = _prices(series.bars, "bars")
    calendar = _calendar(series.trading_periods)
    labels = _classify_bars(prices.index, calendar)
    log_prices = np.log(prices)
    returns = _log_returns(log_prices, labels["session"])

    last_day = prices.index[-1].normalize()
    latest_labels = labels.iloc[-1].to_dict()
    session_bars = (prices.index.normalize() == last_day) & labels["session"].eq(latest_labels["session"])
    features = _intraday_features(log_prices.loc[session_bars], returns.loc[session_bars])

    needs_daily = any(name.startswith("daily_") for name in selected_names)
    needs_minute_ewma = any(name.startswith("minute_ewma_vol_") for name in selected_names)
    if needs_daily or needs_minute_ewma:
        completed_candles = [
            candle for candle in series.moex_candles
            if candle.volume > 0 and candle.ts_msk < last_day
        ]
        candles = _prices(completed_candles, "moex_candles")
        if candles.empty:
            raise ValueError("Для дневных признаков нужны свечи MOEX за завершённые торговые дни.")
        if needs_daily:
            daily_prices = candles.groupby(candles.index.tz_localize(None).normalize()).last()
            features.update(_daily_features(np.log(daily_prices)))
        if needs_minute_ewma:
            features.update(_minute_ewma_features(returns.loc[returns.index < last_day], candles, calendar))

    missing = set(selected_names) - features.keys()
    if missing:
        raise ValueError(f"Для сырого ряда неизвестны признаки модели: {', '.join(sorted(missing))}.")
    return {name: features[name] for name in selected_names}, latest_labels
