import numpy as np
import pandas as pd
from numba import njit


@njit
def _standard_ends(values, threshold):
    """Exclusive end index for each completed bar."""
    ends = np.empty(len(values), dtype=np.int64)
    total = 0.0
    k = 0
    for i in range(len(values)):
        total += values[i]
        if total >= threshold:
            ends[k] = i + 1
            k += 1
            total = 0.0
    return ends[:k].copy()


@njit
def _warmup_ema(values, mu, alpha):
    for x in values:
        if np.isnan(mu):
            mu = x
        else:
            mu += alpha * (x - mu)
    return mu


@njit
def _imbalance_ends(values, mu, exp_ticks, alpha_w, alpha_t,
                    lower, upper):
    n = len(values)
    ends = np.empty(n, dtype=np.int64)
    info = np.empty((n, 3), dtype=np.float64)
    k = 0
    theta = 0.0
    count = 0
    threshold = exp_ticks * abs(mu)
    mu_at_open = mu

    for i in range(n):
        x = values[i]
        theta += x
        count += 1
        # Update running estimate, but NOT the current threshold.
        mu += alpha_w * (x - mu)

        if abs(theta) >= threshold:
            ends[k] = i + 1
            info[k, 0] = threshold
            info[k, 1] = exp_ticks
            info[k, 2] = mu_at_open
            k += 1

            # Only completed bars update the expected bar length.
            exp_ticks += alpha_t * (count - exp_ticks)
            exp_ticks = min(upper, max(lower, exp_ticks))
            mu_at_open = mu
            threshold = exp_ticks * abs(mu_at_open)
            theta = 0.0
            count = 0

    return ends[:k].copy(), info[:k].copy(), mu, exp_ticks


def _aggregate_day(ts, price, volume, turnover, sign, ends, day):
    """Aggregate contiguous complete bars; ends are exclusive."""
    starts = np.r_[0, ends[:-1]] if len(ends) else np.empty(0, dtype=np.int64)
    last = ends[-1] if len(ends) else 0

    def reduce_sum(x):
        return np.add.reduceat(x[:last], starts)

    close = price[ends - 1]
    returns = np.full(len(ends), np.nan)
    returns[1:] = np.diff(np.log(close))

    return pd.DataFrame({
        "date": [day] * len(ends),
        "start_time": pd.to_datetime(ts[starts], unit="ns", utc=True).tz_convert("Europe/Moscow"),
        "end_time": pd.to_datetime(ts[ends - 1], unit="ns", utc=True).tz_convert("Europe/Moscow"),
        "open": price[starts],
        "high": np.maximum.reduceat(price[:last], starts),
        "low": np.minimum.reduceat(price[:last], starts),
        "close": close,
        "ticks": ends - starts,
        "volume": reduce_sum(volume),
        "dollar_volume": reduce_sum(turnover),
        "tick_imbalance": reduce_sum(sign.astype(np.int64)),
        "volume_imbalance": reduce_sum(sign * volume),
        "dollar_imbalance": reduce_sum(sign * turnover),
        "duration_sec": (ts[ends - 1] - ts[starts]) / 1e9,
        "log_return": returns,
        "log_return_pct": returns * 100,
    })


def prepare_magn_bars(ticks,
                      freq="5min", 
                      train_share=0.7,
                      warmup_days=1, 
                      num_prev_bars=20,
                      imbalance_span=10000, 
                      expected_ticks_bounds=None,
                      max_imbalance_bars=2_000_000, 
                      imbalance_params=None):
    """Create seven bar types from clean, chronologically sorted MAGN ticks."""
    if not 0 < train_share < 1 or min(num_prev_bars, imbalance_span) < 1:
        raise ValueError("Некорректные параметры train/EWMA")
    if ticks.empty or ticks["TRADE_TS"].hasnans or not ticks["TRADE_TS"].is_monotonic_increasing:
        raise ValueError("Нужны непустые ticks, отсортированные по TRADE_TS без NaT")
    freq_ns = pd.Timedelta(freq).value
    if freq_ns <= 0:
        raise ValueError("freq должен быть положительным")

    # One timestamp array for the full history. Other arrays: one day at a time.
    ts = ticks["TRADE_TS"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    tz = "Europe/Moscow"
    first = pd.Timestamp(ts[0], unit="ns", tz="UTC").tz_convert(tz).normalize()
    last = pd.Timestamp(ts[-1], unit="ns", tz="UTC").tz_convert(tz).normalize()
    calendar = pd.date_range(first, last + pd.Timedelta(days=1), freq="D")
    midnight = calendar.to_numpy(dtype="datetime64[ns]").view(np.int64)
    offsets = np.searchsorted(ts, midnight)
    days = [(calendar[i].date(), int(offsets[i]), int(offsets[i+1]), midnight[i])
            for i in range(len(offsets)-1) if offsets[i+1] > offsets[i]]
    split = int(len(days) * train_share)
    if not 1 <= warmup_days <= split < len(days):
        raise ValueError("Недостаточно торговых дней")

    def day_arrays(day, lo, hi):
        d = ticks.iloc[lo:hi]
        price = d["PRICE"].to_numpy(dtype=np.float64)
        qty = d["QUANTITY"].to_numpy(dtype=np.float64)
        direction = d["DIRECTION"]
        if not direction.isin(["BUY", "SELL"]).all():
            raise ValueError(f"Некорректное DIRECTION: {day}")
        if not (np.isfinite(price).all() and np.isfinite(qty).all() and
                (price > 0).all() and (qty > 0).all()):
            raise ValueError(f"Некорректная цена или объём: {day}")
        lot_size = 100 if day < pd.Timestamp("2020-11-30").date() else 10
        volume = qty * lot_size
        sign = np.where(direction.to_numpy() == "BUY", 1, -1).astype(np.int8)
        return price, volume, price * volume, sign

    def time_ends(t, day_start):
        bucket = (t - day_start) // freq_ns
        return np.r_[np.flatnonzero(bucket[1:] != bucket[:-1]) + 1, len(t)]

    # Calibrate standard thresholds on train only.
    n_time = 0
    total_ticks = 0
    total_volume = total_turnover = 0.0
    for day, lo, hi, day_start in days[:split]:
        _, volume, turnover, _ = day_arrays(day, lo, hi)
        n_time += len(time_ends(ts[lo:hi], day_start))
        total_ticks += hi - lo
        total_volume += volume.sum()
        total_turnover += turnover.sum()

    thresholds = {"Tick": max(1, round(total_ticks / n_time)),
                  "Volume": total_volume / n_time,
                  "Dollar": total_turnover / n_time}
    init = float(thresholds["Tick"])
    lower, upper = (1.0, np.inf) if expected_ticks_bounds is None else expected_ticks_bounds
    if not 1 <= lower <= init <= upper:
        raise ValueError("Границы E[T] должны включать начальный размер бара")


    names = ["Time", "Tick", "Volume", "Dollar", "Tick Imbalance",
             "Volume Imbalance", "Dollar Imbalance"]
    parts = {name: [] for name in names}
    state = {name: (np.nan, init) for name in names[4:]}
    bar_counts = {name: 0 for name in names}
    coverage = []

    for j, (day, lo, hi, day_start) in enumerate(days):
        t = ts[lo:hi]
        price, volume, turnover, sign = day_arrays(day, lo, hi)
        n = hi - lo
        endpoints = {
            "Time": time_ends(t, day_start),
            "Tick": np.arange(thresholds["Tick"], n + 1, thresholds["Tick"], dtype=np.int64),
            "Volume": _standard_ends(volume, thresholds["Volume"]),
            "Dollar": _standard_ends(turnover, thresholds["Dollar"]),
        }
        diagnostic = {}
        for name, values in zip(names[4:], (sign, sign * volume, sign * turnover)):
            mu, exp_ticks = state[name]

            # Индивидуальные параметры каждого типа Imbalance Bars
            params = (imbalance_params or {}).get(name, {})

            span = params.get("imbalance_span", imbalance_span)
            prev_bars = params.get("num_prev_bars", num_prev_bars)

            bounds = params.get(
                "expected_ticks_bounds", (lower, upper)
            )

            if min(span, prev_bars) < 1:
                raise ValueError(f"Некорректные параметры EMA: {name}")
            
            alpha_w_local = 2 / (span + 1)
            alpha_t_local = 2 / (prev_bars + 1)

            lower_local, upper_local = bounds

            if not 1 <= lower_local <= init <= upper_local:
                raise ValueError(f"Некорректные границы E[T]: {name}")

            if j < warmup_days:
                mu = _warmup_ema(values, mu, alpha_w_local)
                state[name] = (mu, exp_ticks)
                continue

            ends, info, mu, exp_ticks = _imbalance_ends(
                values, mu, exp_ticks,
                alpha_w_local, alpha_t_local,
                lower_local, upper_local)

            
            state[name] = (mu, exp_ticks)
            endpoints[name] = ends
            diagnostic[name] = info
            
            if (max_imbalance_bars is not None and bar_counts[name] + len(ends) > max_imbalance_bars):

                sizes = np.diff(np.r_[0, ends])

                print("\nДиагностика:", name)
                print("Дата:", day)
                print("Начальный E[T]:", init)
                print("Текущий E[T]:", exp_ticks)
                print("Текущий E[w]:", mu)
                print("Средний порог:", info[:, 0].mean())
                print("Среднее число сделок в баре:", sizes.mean())
                print("Медианное число сделок:", np.median(sizes))
                print("Доля баров из одной сделки, %:",
                      (sizes == 1).mean() * 100)

                raise RuntimeError(f"{name}: превышен лимит баров")

        for name, ends in endpoints.items():

            # Количество полных баров
            n_complete = len(ends)

            # Последняя использованная сделка
            last_end = int(ends[-1]) if len(ends) else 0

            # Если остались сделки, формируем дополнительный бар
            if last_end < n:
                ends = np.append(ends, n)

            # Агрегируем все бары
            frame = _aggregate_day(
                t, price, volume, turnover, sign, ends, day
            )

            # Отмечаем полные и неполные бары
            frame["is_complete"] = np.arange(len(frame)) < n_complete
            if name in diagnostic:
                info = diagnostic[name]
                if len(frame) > len(info):
                    info = np.vstack([info, [np.nan, np.nan, np.nan]])
                frame["threshold"] = info[:, 0]
                frame["expected_ticks"] = info[:, 1]
                frame["expected_imbalance"] = info[:, 2]
                column = {"Tick Imbalance": "tick_imbalance", "Volume Imbalance": "volume_imbalance", "Dollar Imbalance": "dollar_imbalance"}[name]
                frame["theta"] = frame[column]
            parts[name].append(frame)
            bar_counts[name] += len(frame)
            used = int(ends[-1]) if len(ends) else 0
            coverage.append((day, name, n, used, n - used))
        for name in names[4:]:
            if j < warmup_days:
                coverage.append((day, name, n, 0, n))

        if (j + 1) % 50 == 0 or j == len(days) - 1:
            print(f"Обработано дней: {j+1}/{len(days)}")

    bars = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    return {"bars": bars, "thresholds": thresholds,
            "split": {"train_days": [d[0] for d in days[:split]],
                      "test_days": [d[0] for d in days[split:]]},
            "coverage": pd.DataFrame(coverage, columns=["date", "bar_type", "total_ticks", "used_ticks", "discarded_ticks"])}
