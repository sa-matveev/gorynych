"""Поиск отсутствующих МИНУТНЫХ СВЕЧЕЙ в разрешённых торговых фазах MOEX.

Передавайте календарь, уже отфильтрованный по историческому допуску MAGN:
    periods = filter_magn_sessions(get_moex_calendar(...), magn_exclusions)
    gap_events, gap_minutes = build_gap_tables(candles_1m, periods,
                                                output_dir='eda_gaps')

ВАЖНО:
- Отсутствующая свеча != ошибка выгрузки или остановка торгов. Сделок могло не быть.
- В `gap_minutes` остаются только минуты, которые хотя бы частично пересекаются
  с РАЗРЕШЁННЫМИ фазами переданного календаря; межсессионные перерывы исключены.
- Аукционы сохраняются с classification='auction' для описательной статистики,
  но не должны считаться проблемой качества минутных данных автоматически.
- `gap_events` сохраняет события-разрывы между свечами и краевые события.
  `missing_minutes` у события = количество отсутствующих минут внутри расписания;
  `clock_missing_minutes` = расстояние по часам между свечами минус 1,
  включая перерывы (только для between_candles).
- Целые дни без свечей включаются только при include_empty_days=True и только
  после независимой проверки покрытия файлами и фактического допуска инструмента.
- На граничных неполных минутах указывается active_seconds < 60; возможна
  классификация 'boundary_multiple_phases', если в одну минуту попадают
  сразу несколько последовательных фаз.

Ожидаемые исходные колонки trading_periods: calendar_date, day_type, session,
phase, start_msk, end_msk_exclusive. Время — московское, граница справа исключена.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

ONE_MIN = pd.Timedelta(minutes=1)
ONE_NS = pd.Timedelta(nanoseconds=1)


def _moscow_naive(values: pd.Series) -> pd.Series:
    ts = pd.to_datetime(values, errors="raise")
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    if ts.isna().any():
        raise ValueError("Обнаружены пустые временные метки ts_msk")
    if ((ts.dt.second != 0) | (ts.dt.microsecond != 0) |
            (ts.dt.nanosecond != 0)).any():
        raise ValueError("ts_msk должна указывать на начало минуты")
    return ts


def _minute_bounds(start, end):
    """Все целые *метки минут*, хоть частично попадающие в [start, end)."""
    return pd.Timestamp(start).floor("min"), (pd.Timestamp(end) - ONE_NS).floor("min")


def build_gap_tables(candles_1m: pd.DataFrame,
                     trading_periods: pd.DataFrame,
                     output_dir: str | Path | None = None,
                     include_empty_days: bool = False):
    """Вернуть (gap_events, gap_minutes), совместимые по event_id.

    Event types: between_candles, day_start, day_end, empty_day.
    Classification: continuous_unexplained, auction, mixed_uncertain,
    boundary_multiple_phases (редко). Вне расписания НЕ включается в эти таблицы.

    Для диагностики при output_dir создаются также:
      outside_schedule_candidates.csv — отсутствующие минуты в межсессионных
      промежутках между существующими свечами (НЕ торговые пропуски);
      skipped_empty_days.csv — дни календаря совсем без свечей (по умолчанию
      не считаются пропусками); gap_events.csv и gap_minutes.csv.
    """
    required_candles = {"ts_msk"}
    required_periods = {
        "calendar_date", "day_type", "session", "phase",
        "start_msk", "end_msk_exclusive",
    }
    if not required_candles.issubset(candles_1m.columns):
        raise ValueError("В candles_1m нужен столбец ts_msk")
    if not required_periods.issubset(trading_periods.columns):
        raise ValueError(f"Нет колонок календаря: {sorted(required_periods - set(trading_periods.columns))}")

    ts = _moscow_naive(candles_1m["ts_msk"])
    n_dups = int(ts.duplicated().sum())
    if n_dups:
        warnings.warn(f"В свечах {n_dups} повторных меток ts_msk. "
                      "Для поиска отсутствующих минут используются уникальные метки.")
    ts = ts.drop_duplicates().sort_values().reset_index(drop=True)
    if ts.empty:
        raise ValueError("Свечи отсутствуют: нельзя определить границы покрытия")

    periods = trading_periods.copy()
    if periods.empty:
        raise ValueError("Торговый календарь пуст")
    date_strings = pd.to_datetime(periods["calendar_date"], errors="raise").dt.strftime("%Y-%m-%d")
    periods["start_dt"] = pd.to_datetime(date_strings + " " + periods["start_msk"].astype(str), errors="raise")
    periods["end_dt"] = pd.to_datetime(date_strings + " " + periods["end_msk_exclusive"].astype(str), errors="raise")
    periods = periods.sort_values("start_dt").reset_index(drop=True)
    if (periods["end_dt"] <= periods["start_dt"]).any():
        raise ValueError("В календаре есть end_dt <= start_dt")
    if len(periods) > 1 and (periods["start_dt"].iloc[1:].to_numpy()
                             < periods["end_dt"].iloc[:-1].to_numpy()).any():
        raise ValueError("Торговые интервалы пересекаются")
    if (periods["start_dt"].dt.normalize() != periods["end_dt"].sub(ONE_NS).dt.normalize()).any():
        raise ValueError("Поддерживаются торговые фазы внутри одного календарного дня")

    # Важный QA: исходный календарь мог начинаться позднее данных, например
    # календарь с 2012 года при свечах с декабря 2011 года.
    first_calendar_day = periods["start_dt"].min().normalize()
    last_calendar_day = periods["end_dt"].max().normalize()
    min_day, max_day = ts.iloc[0].normalize(), ts.iloc[-1].normalize()
    if min_day < first_calendar_day or max_day > last_calendar_day:
        raise ValueError(
            f"Календарь охватывает {first_calendar_day.date()}–{last_calendar_day.date()}, "
            f"но свечи: {min_day.date()}–{max_day.date()}. "
            "Расширь календарь; иначе часть истории потеряется."
        )

    # A. Существующие внутридневные разрывы (расстояние по часам).
    prev_ts = ts.shift()
    dmin = (ts - prev_ts).dt.total_seconds() / 60
    between_mask = ts.dt.normalize().eq(prev_ts.dt.normalize()) & dmin.gt(1)
    events = pd.DataFrame({
        "prev_ts": prev_ts[between_mask].to_numpy(),
        "next_ts": ts[between_mask].to_numpy(),
        "gap_min": dmin[between_mask].astype("int64").to_numpy(),
    })
    events["clock_missing_minutes"] = events["gap_min"] - 1
    events["event_type"] = "between_candles"
    events["event_id"] = np.arange(1, len(events) + 1)
    rep = events.index.repeat(events["clock_missing_minutes"])
    inner = events.loc[rep, ["event_id", "prev_ts"]].reset_index(drop=True).copy()
    if len(inner):
        offsets = inner.groupby("event_id", sort=False).cumcount() + 1
        inner["ts_msk"] = inner["prev_ts"] + pd.to_timedelta(offsets, unit="min")
    else:
        inner["ts_msk"] = pd.Series(dtype="datetime64[ns]")
    inner = inner[["event_id", "ts_msk"]]

    # B. Краевые минуты (до первой свечи и после последней свечи дня).
    # Добавляем только метки минут, где по календарю могли происходить сделки.
    observed = pd.DataFrame({"ts_msk": ts, "day": ts.dt.normalize()})
    limits = observed.groupby("day")["ts_msk"].agg(first="min", last="max")
    observed_days = set(limits.index)
    edge_parts = []
    empty_days = set()
    for p in periods.itertuples(index=False):
        day = p.start_dt.normalize()
        if day < min_day or day > max_day:
            continue
        first, last = _minute_bounds(p.start_dt, p.end_dt)
        if first > last:
            continue
        if day in observed_days:
            low, high = limits.at[day, "first"], limits.at[day, "last"]
            a, b = first, min(last, low - ONE_MIN)
            if a <= b:
                edge_parts.append(pd.DataFrame({"ts_msk": pd.date_range(a, b, freq="min"),
                                               "event_type": "day_start"}))
            a, b = max(first, high + ONE_MIN), last
            if a <= b:
                edge_parts.append(pd.DataFrame({"ts_msk": pd.date_range(a, b, freq="min"),
                                               "event_type": "day_end"}))
        else:
            empty_days.add(day)
            if include_empty_days:
                edge_parts.append(pd.DataFrame({"ts_msk": pd.date_range(first, last, freq="min"),
                                               "event_type": "empty_day"}))

    if edge_parts:
        edge = pd.concat(edge_parts, ignore_index=True)
        edge = edge.drop_duplicates("ts_msk").sort_values("ts_msk").reset_index(drop=True)
        if edge["ts_msk"].isin(ts).any():
            raise AssertionError("Краевые минуты пересекаются с реальными свечами")
        # Склеиваем и разбиваем по времени и типу; различия фаз разметим позже.
        change = (edge["event_type"].ne(edge["event_type"].shift()) |
                  edge["ts_msk"].diff().ne(ONE_MIN) |
                  edge["ts_msk"].dt.normalize().ne(edge["ts_msk"].shift().dt.normalize()))
        edge["run_id"] = change.cumsum()
        edge_events = edge.groupby("run_id").agg(event_type=("event_type", "first")).reset_index()
        edge_events["event_id"] = np.arange(len(events) + 1, len(events) + len(edge_events) + 1)
        edge = edge.merge(edge_events[["run_id", "event_id"]], on="run_id", validate="many_to_one")
        edge_events["prev_ts"] = pd.NaT
        edge_events["next_ts"] = pd.NaT
        edge_events["gap_min"] = pd.NA
        edge_events["clock_missing_minutes"] = pd.NA
        events = pd.concat([events, edge_events[events.columns]], ignore_index=True)
        missing_candidates = pd.concat([inner, edge[["event_id", "ts_msk"]]], ignore_index=True)
    else:
        missing_candidates = inner

    if missing_candidates["ts_msk"].duplicated().any():
        raise AssertionError("Отсутствующая минута задублирована")

    # C. Размечаем ПЕРЕСЕЧЕНИЯ минут с торговыми фазами.
    # Вместо merge_asof проверяем каждый период напрямую: это также верно
    # для случая, когда в одной минуте закончилась одна и началась другая фаза.
    candidates = missing_candidates.sort_values("ts_msk").reset_index(drop=True)
    times = candidates["ts_msk"].to_numpy(dtype="datetime64[ns]")
    phase_rows = []
    for p in periods.itertuples(index=False):
        lo, hi = _minute_bounds(p.start_dt, p.end_dt)
        a = int(np.searchsorted(times, np.datetime64(lo), side="left"))
        b = int(np.searchsorted(times, np.datetime64(hi), side="right"))
        if a == b:
            continue
        subset = times[a:b]
        active_start = np.maximum(subset, np.datetime64(p.start_dt))
        active_end = np.minimum(subset + np.timedelta64(1, "m"), np.datetime64(p.end_dt))
        active_seconds = (active_end - active_start) / np.timedelta64(1, "s")
        if np.any(active_seconds <= 0):
            raise AssertionError("В разметку попала минута без торговой активности")
        phase_rows.append(pd.DataFrame({
            "row_idx": np.arange(a, b),
            "active_seconds": active_seconds,
            "day_type": p.day_type,
            "session": p.session,
            "phase": p.phase,
        }))

    if not phase_rows:
        # Например, внутри разрешённых торгов вообще нет отсутствующих свечей.
        if not candidates.empty:
            warnings.warn("Отсутствующие минуты найдены, но все они вне расписания; "
                          "проверь даты календаря и инструмент.")
        cols_minutes = ["event_id", "ts_msk", "day_type", "session", "phase",
                        "classification", "active_seconds", "partial_minute",
                        "multiple_phases_in_minute", "boundary_dataset_day", "event_type"]
        cols_events = ["prev_ts", "next_ts", "gap_min", "clock_missing_minutes",
                       "event_type", "event_id", "first_missing_ts", "last_missing_ts",
                       "missing_minutes", "classification", "first_session"]
        empty_minutes = pd.DataFrame(columns=cols_minutes)
        empty_events = pd.DataFrame(columns=cols_events)
        if output_dir is not None:
            folder = Path(output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            empty_events.to_csv(folder / "gap_events.csv", index=False)
            empty_minutes.to_csv(folder / "gap_minutes.csv", index=False)
            candidates.to_csv(folder / "outside_schedule_candidates.csv", index=False)
            pd.DataFrame({"calendar_date": sorted(empty_days)}).to_csv(
                folder / "skipped_empty_days.csv", index=False)
        return empty_events, empty_minutes
    assignments = pd.concat(phase_rows, ignore_index=True)
    overlap = assignments.groupby("row_idx", sort=False).agg(
        active_seconds=("active_seconds", "sum"),
        phase_count=("phase", "size"),
    )
    attrs = assignments.drop_duplicates("row_idx").set_index("row_idx")
    gap_minutes = candidates.join(attrs[["day_type", "session", "phase"]]).join(overlap)
    outside = gap_minutes.loc[gap_minutes["phase"].isna(), ["event_id", "ts_msk"]].copy()
    gap_minutes = gap_minutes.loc[gap_minutes["phase"].notna()].copy()
    gap_minutes["multiple_phases_in_minute"] = gap_minutes["phase_count"].gt(1)
    gap_minutes.loc[gap_minutes["multiple_phases_in_minute"], "session"] = "multiple"
    gap_minutes.loc[gap_minutes["multiple_phases_in_minute"], "phase"] = "boundary_multiple_phases"
    names = {"continuous": "continuous_unexplained", "auction": "auction",
             "mixed": "mixed_uncertain", "boundary_multiple_phases": "boundary_multiple_phases"}
    gap_minutes["classification"] = gap_minutes["phase"].map(names)
    if gap_minutes["classification"].isna().any():
        raise ValueError("Неизвестные значения phase в календаре")
    if gap_minutes["active_seconds"].gt(60.000001).any():
        raise AssertionError("Более 60 торговых секунд внутри одной минуты")
    gap_minutes["partial_minute"] = gap_minutes["active_seconds"].lt(60)
    gap_minutes["boundary_dataset_day"] = gap_minutes["ts_msk"].dt.normalize().isin([min_day, max_day])
    gap_minutes = gap_minutes[[
        "event_id", "ts_msk", "day_type", "session", "phase", "classification",
        "active_seconds", "partial_minute", "multiple_phases_in_minute", "boundary_dataset_day"
    ]]

    # D. Удаляем события, у которых отсутствующие минуты целиком приходились
    # вне торгов. Сумма событий теперь равна количеству минут ВНУТРИ торгов.
    grouped = gap_minutes.groupby("event_id").agg(
        first_missing_ts=("ts_msk", "min"), last_missing_ts=("ts_msk", "max"),
        missing_minutes=("ts_msk", "size"),
        classification=("classification", lambda s: s.iloc[0] if s.nunique() == 1 else "multiple_categories"),
        first_session=("session", "first"),
    )
    events = events.merge(grouped, on="event_id", how="inner", validate="one_to_one")
    events = events.sort_values("first_missing_ts").reset_index(drop=True)
    ids = pd.Series(np.arange(1, len(events) + 1), index=events["event_id"].to_numpy())
    gap_minutes["event_id"] = gap_minutes["event_id"].map(ids)
    events["event_id"] = np.arange(1, len(events) + 1)
    gap_minutes = gap_minutes.merge(events[["event_id", "event_type"]], on="event_id", validate="many_to_one")
    gap_minutes = gap_minutes.sort_values("ts_msk").reset_index(drop=True)
    events["gap_min"] = events["gap_min"].astype("Int64")
    events["clock_missing_minutes"] = events["clock_missing_minutes"].astype("Int64")

    if len(gap_minutes) != events["missing_minutes"].sum():
        raise AssertionError("Не сошлись числа минут gap_events и gap_minutes")
    if gap_minutes["ts_msk"].duplicated().any():
        raise AssertionError("В gap_minutes повторяется минута")
    if gap_minutes["ts_msk"].isin(ts).any():
        raise AssertionError("В пропусках оказались существующие свечи")

    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        events.to_csv(folder / "gap_events.csv", index=False)
        gap_minutes.to_csv(folder / "gap_minutes.csv", index=False)
        outside.to_csv(folder / "outside_schedule_candidates.csv", index=False)
        pd.DataFrame({"calendar_date": sorted(empty_days)}).to_csv(
            folder / "skipped_empty_days.csv", index=False)

    return events, gap_minutes
