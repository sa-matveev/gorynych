"""Memory-efficient train-only calibration for prepare_magn_bars.py."""
from itertools import product

import numpy as np
import pandas as pd
from numba import njit


@njit
def _scan(values, offsets, warmup_days, init, alpha_w, alpha_t,
          lower, upper, max_bars, hist_size):
    # Same EMA and day reset rules as _warmup_ema / _imbalance_ends.
    hist = np.zeros(hist_size + 1, dtype=np.int64)
    mu = np.nan
    et = init
    complete = 0
    incomplete = 0
    tail_ticks = 0
    total_complete_ticks = 0
    lower_hits = 0
    upper_hits = 0
    for day in range(len(offsets) - 1):
        lo, hi = offsets[day], offsets[day + 1]
        if day < warmup_days:
            for i in range(lo, hi):
                x = values[i]
                if np.isnan(mu):
                    mu = x
                else:
                    mu += alpha_w * (x - mu)
            continue
        theta = 0.0
        count = 0
        threshold = et * abs(mu)
        for i in range(lo, hi):
            x = values[i]
            theta += x
            count += 1
            mu += alpha_w * (x - mu)
            if abs(theta) >= threshold:
                hist[count] += 1
                complete += 1
                total_complete_ticks += count
                if et == lower:
                    lower_hits += 1
                if et == upper:
                    upper_hits += 1
                et += alpha_t * (count - et)
                et = min(upper, max(lower, et))
                threshold = et * abs(mu)
                theta = 0.0
                count = 0
                if max_bars > 0 and complete + incomplete > max_bars:
                    return (hist, complete, incomplete, tail_ticks,
                            total_complete_ticks, lower_hits, upper_hits, day)
        if count:
            incomplete += 1
            tail_ticks += count
            # A residual bar is retained, but does not update E[T].
            # E[w] has already seen every trade in the day.
            if max_bars > 0 and complete + incomplete > max_bars:
                return (hist, complete, incomplete, tail_ticks,
                        total_complete_ticks, lower_hits, upper_hits, day)
    return (hist, complete, incomplete, tail_ticks,
            total_complete_ticks, lower_hits, upper_hits, -1)


def _hist_quantiles(hist, probs):
    """Exact linear quantiles, equivalent to pandas Series.quantile."""
    cum = np.cumsum(hist)
    n = int(cum[-1])
    if n == 0:
        return [np.nan] * len(probs)
    out = []
    for p in probs:
        pos = (n - 1) * p
        lo, hi = int(np.floor(pos)), int(np.ceil(pos))
        a = np.searchsorted(cum, lo + 1)
        b = np.searchsorted(cum, hi + 1)
        out.append(float(a + (b - a) * (pos - lo)))
    return out


def tune_imbalance_bars(
    ticks, bar_type="Tick Imbalance", freq="1min", train_share=0.70,
    warmup_days=1, spans=(20, 50, 100, 150, 250, 500, 1000),
    prev_bars_grid=(20, 50, 100), lower_grid=(10, 20, 30, 38),
    upper_bound=380, max_imbalance_bars=2_000_000, verbose=True,
):
    """One bar type at a time. No test bars or OHLC DataFrames are built.

    Ranks completed runs by absolute log-distance from the Time-bar count,
    then by single-tick share. This ordering is not a final quality criterion.
    Failed runs have no full-period metrics; stop_date and bars_before_stop
    are supplied for diagnosis. Train-day split and initial E[T] match
    prepare_magn_bars, including the warmup days in initial calibration.
    """
    names = ("Tick Imbalance", "Volume Imbalance", "Dollar Imbalance")
    if bar_type not in names:
        raise ValueError(f"bar_type должен быть одним из {names}")
    if not 0 < train_share < 1:
        raise ValueError("Некорректный train_share")
    if ticks.empty or ticks["TRADE_TS"].hasnans or not ticks["TRADE_TS"].is_monotonic_increasing:
        raise ValueError("Нужны непустые ticks, отсортированные по TRADE_TS без NaT")
    freq_ns = pd.Timedelta(freq).value
    if freq_ns <= 0:
        raise ValueError("freq должен быть положительным")
    if not isinstance(warmup_days, (int, np.integer)) or warmup_days < 1:
        raise ValueError("warmup_days должен быть положительным целым")
    if max_imbalance_bars is not None and max_imbalance_bars < 1:
        raise ValueError("max_imbalance_bars должен быть положительным или None")

    # Identical calendar-day split; test timestamps only identify the boundary.
    ts = ticks["TRADE_TS"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    tz = "Europe/Moscow"
    first = pd.Timestamp(ts[0], unit="ns", tz="UTC").tz_convert(tz).normalize()
    last = pd.Timestamp(ts[-1], unit="ns", tz="UTC").tz_convert(tz).normalize()
    calendar = pd.date_range(first, last + pd.Timedelta(days=1), freq="D")
    midnight = calendar.to_numpy(dtype="datetime64[ns]").view(np.int64)
    ix = np.searchsorted(ts, midnight)
    days = [(calendar[i].date(), int(ix[i]), int(ix[i+1]), midnight[i])
            for i in range(len(ix)-1) if ix[i+1] > ix[i]]
    split = int(len(days) * train_share)
    if not warmup_days < split < len(days):
        raise ValueError("Нужно хотя бы два train-дня, включая прогрев, и test-день")
    train = days[:split]
    offsets = np.array([0] + [d[2] for d in train], dtype=np.int64)
    if train[0][1] != 0:
        raise RuntimeError("Неожиданная граница первого дня")
    # Cache only one signed-weight array for this bar type.
    values = np.empty(offsets[-1], dtype=np.int8 if bar_type == names[0] else np.float64)
    n_time = 0
    target_time = 0
    for j, (day, lo, hi, day_start) in enumerate(train):
        bucket = (ts[lo:hi] - day_start) // freq_ns
        n_bars = 1 + np.count_nonzero(bucket[1:] != bucket[:-1])
        n_time += n_bars
        if j >= warmup_days:
            target_time += n_bars
        d = ticks.iloc[lo:hi]
        direction = d["DIRECTION"]
        price = d["PRICE"].to_numpy(dtype=np.float64)
        qty = d["QUANTITY"].to_numpy(dtype=np.float64)
        if not direction.isin(["BUY", "SELL"]).all():
            raise ValueError(f"Некорректное DIRECTION: {day}")
        if not (np.isfinite(price).all() and np.isfinite(qty).all()
                and (price > 0).all() and (qty > 0).all()):
            raise ValueError(f"Некорректная цена или объём: {day}")
        sign = np.where(direction.to_numpy() == "BUY", 1, -1).astype(np.int8)
        if bar_type == names[0]:
            values[lo:hi] = sign
        else:
            lot_size = 100 if day < pd.Timestamp("2020-11-30").date() else 10
            volume = qty * lot_size
            values[lo:hi] = sign * (volume if bar_type == names[1] else price * volume)
    init = float(max(1, round(int(offsets[-1]) / n_time)))
    eval_days = split - warmup_days
    eval_ticks = int(offsets[-1] - offsets[warmup_days])
    hist_size = int(np.diff(offsets).max())
    cap = 0 if max_imbalance_bars is None else int(max_imbalance_bars)
    grid = list(product(spans, prev_bars_grid, lower_grid))
    if not grid:
        raise ValueError("Пустая сетка параметров")
    rows = []
    if verbose:
        print(f"{bar_type}: {len(grid)} комбинаций, train-дней после прогрева: {eval_days}, "
              f"E[T]_0={init:g}, Time-ориентир={target_time / eval_days:.2f} баров/день")
    for k, (span, prev, lower) in enumerate(grid, 1):
        row = dict(bar_type=bar_type, imbalance_span=span, num_prev_bars=prev,
                   lower=lower, upper=upper_bound, initial_expected_ticks=init,
                   target_bars_per_day=target_time / eval_days,
                   status="ok", stop_date=None, bars_before_stop=np.nan)
        if not (np.isfinite(span) and np.isfinite(prev) and min(span, prev) >= 1
                and 1 <= lower <= init <= upper_bound):
            row["status"] = "invalid_params"
        else:
            hist, n, tails, tail_ticks, sum_ticks, lower_hits, upper_hits, stop = _scan(
                values, offsets, warmup_days, init, 2 / (span + 1),
                2 / (prev + 1), float(lower), float(upper_bound), cap, hist_size)
            if stop >= 0:
                row.update(status="limit_exceeded", stop_date=train[stop][0],
                           bars_before_stop=n + tails)
            else:
                assert sum_ticks + tail_ticks == eval_ticks
                q01, q25, q50, q75, q95, q99 = _hist_quantiles(hist, (.01, .25, .5, .75, .95, .99))
                ratio = n / target_time
                row.update(status="ok" if n else "no_complete_bars",
                           complete_bars=n, incomplete_bars=tails,
                           bars_per_day=n / eval_days, bar_count_ratio=ratio,
                           frequency_gap=abs(np.log(ratio)) if ratio else np.inf,
                           mean_ticks=sum_ticks / n if n else np.nan,
                           median_ticks=q50, single_tick_pct=100 * hist[1] / n if n else np.nan,
                           incomplete_pct=100 * tails / (n + tails),
                           incomplete_ticks_pct=100 * tail_ticks / eval_ticks,
                           q01=q01, q25=q25, q50=q50, q75=q75, q95=q95, q99=q99,
                           max_ticks=int(np.flatnonzero(hist)[-1]) if n else np.nan,
                           et_at_lower_pct=100 * lower_hits / n if n else np.nan,
                           et_at_upper_pct=100 * upper_hits / n if n else np.nan)
        rows.append(row)
        if verbose and (k % 5 == 0 or k == len(grid)):
            print(f"{k}/{len(grid)} | {row['status']} | span={span}, prev={prev}, lower={lower}")
    df = pd.DataFrame(rows)
    for c in ("complete_bars", "incomplete_bars", "bars_per_day", "bar_count_ratio",
              "frequency_gap", "mean_ticks", "median_ticks", "single_tick_pct", "incomplete_pct",
              "incomplete_ticks_pct", "q01", "q25", "q50", "q75", "q95", "q99", "max_ticks",
              "et_at_lower_pct", "et_at_upper_pct"):
        if c not in df:
            df[c] = np.nan
    df = df.sort_values(["frequency_gap", "single_tick_pct"], na_position="last", kind="stable").reset_index(drop=True)
    return df
