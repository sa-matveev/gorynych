"""Разовое воспроизводимое создание справочников (не требуется при вызове API)."""
from pathlib import Path
import csv
import pandas as pd
import exchange_calendars as xc

ROOT=Path(__file__).resolve().parent
FIRST='2012-01-01'; LAST='2026-12-31'
EXCH='https://www.moex.com/s727'
M2025='https://www.moex.com/n73701'
W2025='https://www.moex.com/n77967'
S2022='https://www.moex.com/n45532'
S2026='https://www.moex.com/ru/tradingcalendar'

cal=xc.get_calendar('XMOS',start=FIRST,end=LAST)
sess={d.date() for d in cal.sessions}
closed_2025={'2025-01-01','2025-01-02','2025-01-07','2025-02-23','2025-03-08','2025-05-01','2025-05-09','2025-06-12','2025-11-04','2025-12-31'}
open_2025={'2025-01-03','2025-01-06','2025-01-08','2025-05-02','2025-06-13','2025-11-03','2025-11-01'}
weekend_excl_2025={'2025-03-08','2025-03-09','2025-03-22','2025-03-23','2025-04-19','2025-04-20','2025-05-24','2025-05-25','2025-06-21','2025-06-22','2025-08-02','2025-08-03','2025-09-20','2025-09-21','2025-10-25','2025-10-26','2025-11-02','2025-11-22','2025-11-23','2025-08-09','2025-08-10','2025-12-06','2025-12-07'}
# Исходная таблица 2026 ранее составлена вручную из краткого календаря MOEX.
src2026=ROOT/'days_2026_source.csv'
moex26=pd.read_csv(src2026).set_index('calendar_date')['day_type'].to_dict()
rows=[]
for dt in pd.date_range(FIRST,LAST):
    ds=dt.strftime('%Y-%m-%d'); year=dt.year
    is_open=dt.date() in sess
    day_type='regular' if is_open else 'closed'
    source='exchange_calendars/XMOS; '+EXCH
    quality='third_party_baseline'
    note='Calendar XMOS models trading-day holidays; not a record of emergency halts'
    if year==2022 and '2022-02-28' <= ds <= '2022-03-23':
        day_type='closed'; quality='moex_override';source=S2022;note='Equity market suspended, March reopening'
    if year==2025:
        if ds in closed_2025: day_type='closed';source=M2025;quality='moex_override';note='Official 2025 holiday closure'
        elif ds in open_2025: day_type='regular';source=M2025;quality='moex_override';note='Official 2025 special open day'
        elif ds >= '2025-03-01' and dt.weekday()>=5:
            day_type='closed' if ds in weekend_excl_2025 else 'weekend'
            source=W2025;quality='moex_schedule';note='2025 weekend trading plan; instrument admission may differ'
            if ds in {'2025-08-09','2025-08-10'}:
                source='https://www.moex.com/n92346'
                quality='moex_override'
                note='Official MOEX cancellation of weekend equity trading due to testing'
            elif ds in {'2025-11-22','2025-11-23'}:
                source='https://www.moex.com/n95363'
                quality='moex_override'
                note='Official MOEX cancellation of weekend equity trading due to maintenance'
    if year==2026:
        day_type=moex26[ds];source=S2026;quality='reconstructed_2026';note='Reconstructed from MOEX 2026 calendars; verify special later changes'
    if ds=='2025-03-01': note+='; first weekend session began 14:00'
    rows.append([ds,day_type,quality,source,note])
with (ROOT/'calendar_days_2012_2026.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f); w.writerow(['calendar_date','day_type','verification','source','note']);w.writerows(rows)

rule_rows=[]
def add(lo,hi,day,session,phase,start,end,source,verification='market_schedule'):
    rule_rows.append([lo,hi,day,session,phase,start,end,verification,source])
def group(lo,hi,day,phase_set,source,verification='market_schedule'):
    for session,phase,start,end in phase_set:
        add(lo,hi,day,session,phase,start,end,source,verification)

PRE='https://www.moex.com/n20033'
POST='https://www.moex.com/n3770'
EV20='https://www.moex.com/n29024'
AM21='https://www.moex.com/n38437'
HALT22='https://www.moex.com/n41782'
RE22='https://www.moex.com/n45532'
FULL22='https://www.moex.com/n46390'
EV22='https://www.moex.com/n51095'
AM25='https://www.moex.com/n77059'
EV25='https://fs.moex.com/f/22847/izmenenie-v-raspisanii-na-rynke-akciy-2209.pdf'
AM26='https://www.moex.com/n103379'
ACT26='https://www.moex.com/a1684'
WEEKEND='https://www.moex.com/n77931'

def normal_main(opening='auction',start='09:50:00',cont_start='10:00:00',cont_end='18:40:00',close_end='18:50:01'):
    # preserve 1-second end of closing auction (18:50:00 inclusive by MOEX)
    result=[]
    if opening: result.append(('main',opening,start,cont_start))
    result+=[('main','continuous',cont_start,cont_end),('main','auction',cont_end,close_end)]
    return result

# 2012–01.09.2013: only continuous period supported, surrounding phases unknown.
group('2012-01-01','2013-09-01','regular',[
 ('main','continuous','10:00:00','18:45:00')],PRE,'partial_legacy')

# 02.09.2013–21.06.2020
group('2013-09-02','2020-06-21','regular',normal_main(),POST)

# 22.06.2020–05.12.2021; evening introduced to stock market (not initially MAGN).
normal20=normal_main()+[('evening','auction','19:00:01','19:05:00'),('evening','continuous','19:05:00','23:50:00')]
group('2020-06-22','2021-12-05','regular',normal20,EV20)

# 06.12.2021 - 24.02.2022 morning added for eligible equities. 09:50-10:00 ambiguous.
normal21=[('morning','auction','06:50:00','07:00:00'),
          ('morning','continuous','07:00:00','09:50:00'),
          ('main','mixed','09:50:00','10:00:00'),
          ('main','continuous','10:00:00','18:40:00'),
          ('main','auction','18:40:00','18:50:01'),
          ('evening','auction','19:00:01','19:05:00'),
          ('evening','continuous','19:05:00','23:50:00')]
group('2021-12-06','2022-02-24','regular',normal21,AM21)
# Cancel morning session on 25 Feb; main continued.
group('2022-02-25','2022-02-25','regular',normal_main(),HALT22)
# Interrupted trading Feb 28 to Mar 23 handled via calendar_days.
short22=[('main','auction','09:50:00','10:00:00'),('main','continuous','10:00:00','13:40:00'),('main','auction','13:40:00','13:50:01')]
group('2022-03-24','2022-03-30','regular',short22,RE22)
# Full session 31 March onward, no morning/evening until Sep.
group('2022-03-31','2022-09-11','regular',normal_main(),FULL22)
# Evening resumed Sep 12 (no morning)
group('2022-09-12','2025-01-26','regular',normal20,EV22)

# 2025 morning resumed. On re-open morning-eligible tickers do not have a 09:50 OA.
group('2025-01-27','2025-09-21','regular',normal21,AM25)
# 2025-09-22 opening auction removed for evening session.
normal25=[('morning','auction','06:50:00','07:00:00'),
          ('morning','continuous','07:00:00','09:50:00'),
          ('main','mixed','09:50:00','10:00:00'),
          ('main','continuous','10:00:00','18:40:00'),
          ('main','auction','18:40:00','18:50:01'),
          ('evening','continuous','19:00:01','23:50:00')]
group('2025-09-22','2026-09-13','regular',normal25,EV25)
# New main starts at 09:00 and closes via auction 18:55 to ~19:00.
normal26=[('morning','auction','06:50:00','07:00:00'),
          ('morning','continuous','07:00:00','09:00:00'),
          ('main','continuous','09:00:00','18:55:00'),
          ('main','auction','18:55:00','18:59:31'),
          ('evening','continuous','19:00:01','23:50:00')]
group('2026-09-14','2026-12-31','regular',normal26,ACT26)
# Weekends. First 2025 weekend had special 14:00 start.
group('2025-03-01','2025-03-01','weekend',[
    ('weekend','auction','14:00:00','14:10:00'),
    ('weekend','continuous','14:10:00','19:00:00')],
    'https://www.moex.com/n77933')
group('2025-03-02','2026-12-31','weekend',[
    ('weekend','auction','09:50:00','10:00:00'),
    ('weekend','continuous','10:00:00','19:00:00')],WEEKEND)

with (ROOT/'session_rules_2012_2026.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f);w.writerow(['valid_from','valid_to','day_type','session','phase','start_msk','end_msk_exclusive','verification','source']);w.writerows(rule_rows)
print('days',len(rows),'rules',len(rule_rows),'day_types:',pd.Series([r[1] for r in rows]).value_counts().to_dict())
