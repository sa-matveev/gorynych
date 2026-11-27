"""Бесплатный реконструированный календарь фондового рынка MOEX для EDA MAGN.

Пример:
    from get_moex_calendar import get_moex_calendar
    periods = get_moex_calendar('2011-12-15', '2026-11-13')

Без запросов к платному API и без Интернета. Все интервалы в МСК
полуоткрытые: [start_msk, end_msk_exclusive).

ВАЖНО: это *рыночное* расписание, а не подтверждённая история доступности
каждой сессии именно для MAGN. В разные годы допуск к дополнительным
торгам менялся. Следовательно, не следует делать вывод, что MAGN обязан
иметь свечи внутри каждого выданного интервала.

Также дневной календарь до 2025 — библиотечный XMOS + известные
исключения, а не точный официальный архив всех торговых дней.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

COLUMNS = [
    'calendar_date', 'day_type', 'session', 'phase',
    'start_msk', 'end_msk_exclusive',
]
BASE_DIR = Path(__file__).resolve().parent
RULES_FILE = 'session_rules_2011_2026.csv'
DAYS_FILE = 'calendar_days_2011_2026.csv'
ALLOWED_SESSIONS = {'morning', 'main', 'evening', 'weekend'}
ALLOWED_DAY_TYPES = {'regular', 'weekend', 'closed'}


def _as_date(value, name):
    dt = pd.Timestamp(value)
    if dt.tzinfo is not None:
        raise ValueError(f'{name}: передайте дату без часового пояса (YYYY-MM-DD)')
    return dt.normalize()


def _load_inputs(base_dir):
    base_dir = Path(base_dir)
    rules_path = base_dir / RULES_FILE
    days_path = base_dir / DAYS_FILE
    if not rules_path.exists() or not days_path.exists():
        raise FileNotFoundError(
            f'В папке {base_dir} должны быть {RULES_FILE} и {DAYS_FILE}. '
            'Скопируйте оба CSV рядом с модулем.'
        )

    rules = pd.read_csv(rules_path, dtype=str).fillna('')
    days = pd.read_csv(days_path, dtype=str).fillna('')
    expected_rules = {
        'valid_from', 'valid_to', 'day_type', 'session', 'phase',
        'start_msk', 'end_msk_exclusive', 'verification', 'source',
    }
    expected_days = {'calendar_date', 'day_type', 'verification', 'source'}
    if not expected_rules.issubset(rules.columns):
        raise ValueError(f'{rules_path}: не хватает колонок {expected_rules-set(rules.columns)}')
    if not expected_days.issubset(days.columns):
        raise ValueError(f'{days_path}: не хватает колонок {expected_days-set(days.columns)}')

    rules['valid_from'] = pd.to_datetime(rules['valid_from'], errors='raise')
    rules['valid_to'] = pd.to_datetime(rules['valid_to'], errors='raise')
    days['calendar_date'] = pd.to_datetime(days['calendar_date'], errors='raise')
    if (rules['valid_from'] > rules['valid_to']).any():
        raise ValueError('Найдена строка правил с valid_from > valid_to')
    if days['calendar_date'].duplicated().any():
        raise ValueError('В calendar_days есть дубли дат')
    if not days['day_type'].isin(ALLOWED_DAY_TYPES).all():
        raise ValueError('Некорректный day_type в calendar_days')
    if not rules['session'].isin(ALLOWED_SESSIONS).all():
        raise ValueError('Некорректный session в session_rules')
    if not rules['day_type'].isin({'regular', 'weekend'}).all():
        raise ValueError('Некорректный day_type в session_rules')
    if (rules['start_msk'] >= rules['end_msk_exclusive']).any():
        raise ValueError('Начало торговой фазы должно предшествовать концу')
    return rules, days


def get_moex_calendar(start_date, end_date, *, base_dir=None,
                      include_sessions=None, return_days=False):
    """Вернуть торговые фазы фондового рынка MOEX за указанный интервал.

    Параметры
    ---------
    start_date, end_date : str | datetime-like
        Границы включительно, например 2013-01-01, 2026-11-13.
    base_dir : str | Path | None
        Папка с CSV-файлами; по умолчанию рядом с этим модулем.
    include_sessions : iterable[str] | None
        По умолчанию все: morning, main, evening, weekend.
        Для анализа только основной сессии: ('main',).
    return_days : bool
        True -> (periods, days) с отдельным статусом КАЖДОЙ даты,
        включая закрытые дни, ссылку на источник и степень достоверности.

    Возвращает
    ----------
    periods : pd.DataFrame
        РОВНО 6 колонок: calendar_date, day_type, session, phase,
        start_msk, end_msk_exclusive. Время МСК.

    Примечания
    ----------
    - Периоды *рынка акций*, а не подтверждённая история допуска MAGN
      к утренним/вечерним/выходным сессиям.
    - phase='mixed' означает, что статус 09:50–10:00 зависит от допуска
      конкретной акции к утренней сессии (аукцион/непрерывные торги).
    - В 2011 (с 15 декабря) дополнительно восстановлен послеторговый аукцион.
    - В 2012 — августе 2013 реконструирован только основной
      непрерывный торговый период. Отсутствующие фазы НЕ следует считать
      подтверждённым закрытием биржи.
    - Реконструкция не содержит всех внеплановых остановок, технических
      сбоев, специальных режимов и индивидуальных дискретных аукционов.
    """
    start = _as_date(start_date, 'start_date')
    end = _as_date(end_date, 'end_date')
    if start > end:
        raise ValueError('start_date должен быть <= end_date')
    selected = ALLOWED_SESSIONS if include_sessions is None else set(include_sessions)
    if not selected or not selected.issubset(ALLOWED_SESSIONS):
        raise ValueError(f'include_sessions должен содержать непустое подмножество {ALLOWED_SESSIONS}')

    rules, days = _load_inputs(BASE_DIR if base_dir is None else base_dir)
    lo, hi = days['calendar_date'].min(), days['calendar_date'].max()
    if start < lo or end > hi:
        raise ValueError(
            f'Для диапазона {start.date()} — {end.date()} нет готовых справочников. '
            f'Покрытие файла торговых дней: {lo.date()} — {hi.date()}. '
            'Нужны подтверждённые данные за новый период; не экстраполируем расписание.'
        )
    wanted = pd.date_range(start, end, freq='D')
    days = days.loc[days['calendar_date'].between(start, end)].copy()
    if len(days) != len(wanted) or not days['calendar_date'].sort_values().reset_index(drop=True).equals(pd.Series(wanted)):
        raise ValueError('В calendar_days есть пропущенные даты: нельзя принимать отсутствие строки за выходной')

    rules = rules.loc[
        (rules['valid_from'] <= end) & (rules['valid_to'] >= start) &
        rules['session'].isin(selected)
    ]
    matches = []
    uncertain = set()
    rules_by_type = {t: rules.loc[rules['day_type'].eq(t)] for t in ['regular', 'weekend']}

    for day in days.itertuples(index=False):
        if day.day_type == 'closed':
            continue
        rules_today = rules_by_type[day.day_type]
        rules_today = rules_today.loc[
            (rules_today['valid_from'] <= day.calendar_date) &
            (rules_today['valid_to'] >= day.calendar_date)
        ]
        if rules_today.empty:
            # If the user intentionally filtered sessions, empty is acceptable,
            # but for full calendar it indicates missing historical rules.
            if selected == ALLOWED_SESSIONS:
                raise ValueError(f'Не найдено торговых правил на {day.calendar_date.date()}')
            continue
        ds = day.calendar_date
        for r in rules_today.itertuples(index=False):
            matches.append((ds, day.day_type, r.session, r.phase,
                            r.start_msk, r.end_msk_exclusive))
            if r.verification != 'market_schedule' or r.phase == 'mixed':
                uncertain.add(str(ds.date()))

    result = pd.DataFrame(matches, columns=COLUMNS)
    result = result.drop_duplicates().sort_values(['calendar_date','start_msk','end_msk_exclusive'])
    result.reset_index(drop=True, inplace=True)
    result.attrs['scope'] = 'MOEX equity-market schedule (not MAGN instrument audit)'
    result.attrs['calendar_dates'] = (str(start.date()), str(end.date()))
    result.attrs['uncertain_schedule_dates'] = len(uncertain)
    result.attrs['sources'] = [str(BASE_DIR / RULES_FILE), str(BASE_DIR / DAYS_FILE)]
    if return_days:
        return result, days.reset_index(drop=True)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Бесплатный исторический календарь MOEX (акции)')
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--out', default='trading_periods.csv')
    parser.add_argument('--days-out', default='days_for_period.csv')
    args = parser.parse_args()
    periods, day_status = get_moex_calendar(args.start, args.end, return_days=True)
    periods.to_csv(args.out, index=False)
    day_status.to_csv(args.days_out, index=False)
    print(f'{len(periods):,} строк торговых фаз -> {args.out}')
    print(f'{len(day_status):,} строк торговых дат -> {args.days_out}')
    print('Это рыночная реконструкция. Сначала проверьте допуск MAGN к доп. сессиям.')
