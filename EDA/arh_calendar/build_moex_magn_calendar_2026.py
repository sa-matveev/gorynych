
"""
Создание торгового календаря Мосбиржи для акций ММК (MAGN) за 2026 год.

ЗАЧЕМ НУЖЕН ЭТОТ СКРИПТ
В минутных свечах ММК встречаются пропуски. Чтобы понять их причины,
нужно знать, когда биржа работала, когда проходили аукционы,
а когда торгов не должно было быть.

ЧТО ДЕЛАЕТ СКРИПТ
1. Создаёт список всех дней 2026 года.
2. Определяет тип каждого дня:
   - regular — обычный торговый день;
   - weekend_session — торги по расписанию выходного дня;
   - closed — торгов нет.
3. Для торговых дней создаёт интервалы по расписанию Мосбиржи:
   - continuous — непрерывные торги;
   - auction — аукционы открытия и закрытия;
   - scheduled_break — — плановый перерыв между аукционом закрытия и вечерней сессией.
4. Учитывает изменения расписания в течение 2026 года.
5. Сохраняет результаты в два CSV-файла:
   - moex_magn_2026_days.csv — календарь дней;
   - moex_magn_2026_periods.csv — интервалы торговых сессий.

ОТКУДА БЕРУТСЯ ДАННЫЕ
Календарь не скачивается с биржи в готовом виде.
Скрипт самостоятельно строит его по официальным правилам Мосбиржи.

ВАЖНЫЕ ОГРАНИЧЕНИЯ
- Это плановое расписание, а не история фактически прошедших торгов.
- Внеплановые остановки и дискретные аукционы не учитываются.
- Время указано московское (UTC+3).
- Используются календарные даты, а не торговые даты Мосбиржи.
- Начало каждого интервала включается, конец — не включается.
- Во время аукционов свечи не обязаны появляться каждую минуту.
- Отсутствие свечи не всегда означает ошибку: сделок могло не быть.

ИСТОЧНИКИ
https://www.moex.com/media/files/news/kratkij-torg-kalendar.pdf
https://www.moex.com/n96571
https://www.moex.com/n103931
https://www.moex.com/n103379
https://www.moex.com/s1167
https://www.moex.com/a1684
https://www.moex.com/a8920
https://www.moex.com/en/stocks/magn
"""


from datetime import date, timedelta
from pathlib import Path
import csv

YEAR = 2026
OUT = Path(__file__).resolve().parent

# All public nontrading dates specified by MOEX's revised 2026 calendar.
CLOSED = {
    "2026-01-01", "2026-01-02", "2026-01-07",
    "2026-03-08", "2026-05-09", "2026-12-31",
}
WEEKEND_CLOSED = {
    f"2026-{m}" for m in (
        "01-03", "01-04", "01-10", "01-11",
        "02-14", "02-15", "03-07", "03-08", "03-21", "03-22",
        "05-09", "05-10", "06-20", "06-21",
        "08-01", "08-02", "08-15", "08-16",
        "09-12", "09-13", "10-24", "10-25",
        "11-28", "11-29",
    )
}
CLOSED |= WEEKEND_CLOSED
# Holidays with a special weekend-style session (not ordinary full-day trading).
HOLIDAY_WEEKEND_SESSION = {
    "2026-02-23", "2026-05-01", "2026-06-12", "2026-11-04"
}


def make_calendar():
    days, periods = [], []
    d = date(YEAR, 1, 1)
    while d.year == YEAR:
        ds = d.isoformat()
        is_weekend = d.weekday() >= 5
        if ds in CLOSED:
            kind = "closed"
        elif is_weekend or ds in HOLIDAY_WEEKEND_SESSION:
            kind = "weekend_session"
        else:
            kind = "regular"

        days.append({"calendar_date": ds, "weekday": d.strftime("%A"), "day_type": kind})

        rows = []

        if kind == "regular":

            main_start = (
                "09:00:00" if ds >= "2026-09-14"
                else "09:50:00"
            )

            # До 23 марта действовало старое расписание
            if ds < "2026-03-23":
                main_end = "18:40:01"
                auction_start = "18:40:01"
                auction_end = "18:50:01"

            # С 23 марта новое расписание
            else:
                main_end = "18:55:00"
                auction_start = "18:55:00"
                auction_end = "18:59:31"

            rows = [
                ("auction_open_morning", "auction",
                "06:50:00", "07:00:00"),

                ("morning", "continuous",
                "07:00:00", main_start),

                ("main", "continuous",
                main_start, main_end),

                ("auction_close", "auction",
                auction_start, auction_end),

                ("break_before_evening", "scheduled_break",
                auction_end, "19:00:01"),

                ("evening", "continuous",
                "19:00:01", "23:50:00"),
            ]

        elif kind == "weekend_session":
            rows = [
                ("auction_open_weekend", "auction",
                "09:50:00", "10:00:00"),

                ("weekend", "continuous",
                "10:00:00", "19:00:00"),
            ]

        for session, phase, start, end in rows:
            periods.append({
                "calendar_date": ds,
                "day_type": kind,
                "session": session,
                "phase": phase,
                "start_msk": f"{ds} {start}",
                "end_msk_exclusive": f"{ds} {end}",
            })

        d += timedelta(days=1)

    assert len(days) == 365
    counts = {key: sum(d["day_type"] == key for d in days)
              for key in ("regular", "weekend_session", "closed")}
    assert counts == {"regular": 253, "weekend_session": 84, "closed": 28}, counts
    return days, periods, counts


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    days, periods, counts = make_calendar()
    write_csv(OUT / "moex_magn_2026_days.csv", days)
    write_csv(OUT / "moex_magn_2026_periods.csv", periods)
    print(f"Trading dates: {counts['regular'] + counts['weekend_session']}")
    print(f"Regular dates: {counts['regular']}")
    print(f"Weekend-style dates: {counts['weekend_session']}")
    print(f"Closed dates: {counts['closed']}")
    print(f"Session intervals: {len(periods)}")
    print("Saved files:")
    print(OUT / "moex_magn_2026_days.csv")
    print(OUT / "moex_magn_2026_periods.csv")
