from pathlib import Path
import unittest
import pandas as pd
from get_moex_calendar import get_moex_calendar, COLUMNS

class TestHistoricalCalendar(unittest.TestCase):
    def f(self, date):
        return get_moex_calendar(date,date)
    def test_2011_trading_day(self):
        x=self.f('2011-12-15')
        self.assertEqual(len(x),2)
        self.assertEqual(set(x.phase), {'continuous','auction'})
        self.assertEqual(x.loc[x.phase=='continuous','start_msk'].iloc[0],'10:00:00')
        self.assertEqual(x.loc[x.phase=='auction','end_msk_exclusive'].iloc[0],'18:50:00')
    def test_2011_merger_weekday(self):
        self.assertEqual(len(self.f('2011-12-19')),2)
        self.assertNotIn('evening',set(self.f('2011-12-19').session))
    def test_2011_30_dec(self):
        self.assertEqual(len(self.f('2011-12-30')),2)
    def test_2011_weekend_closed(self):
        self.assertTrue(self.f('2011-12-17').empty)
        self.assertTrue(self.f('2011-12-31').empty)
    def test_full_requested_span(self):
        x,d=get_moex_calendar('2011-12-15','2026-11-04',return_days=True)
        self.assertEqual(d.calendar_date.min(),pd.Timestamp('2011-12-15'))
        self.assertEqual(d.calendar_date.max(),pd.Timestamp('2026-11-04'))
        self.assertFalse(x.empty)
    def test_2011_out_of_bounds(self):
        with self.assertRaises(ValueError):self.f('2011-12-14')
    def test_columns(self):
        self.assertEqual(list(self.f('2019-07-01').columns),COLUMNS)
    def test_archive_2019(self):
        x=self.f('2019-07-01')
        self.assertEqual(set(x.session),{'main'})
        self.assertEqual(len(x),3)
        self.assertEqual(x.loc[x.phase=='continuous','start_msk'].iloc[0], '10:00:00')
    def test_2020_evening_introduced(self):
        self.assertNotIn('evening',set(self.f('2020-06-19').session))
        self.assertIn('evening',set(self.f('2020-06-22').session))
    def test_2021_morning_introduced(self):
        self.assertNotIn('morning',set(self.f('2021-12-03').session))
        self.assertIn('morning',set(self.f('2021-12-06').session))
    def test_2022_no_morning_25_feb(self):
        self.assertNotIn('morning',set(self.f('2022-02-25').session))
    def test_2022_halt(self):
        self.assertTrue(self.f('2022-03-10').empty)
    def test_2022_short(self):
        x=self.f('2022-03-24')
        self.assertEqual(x.iloc[-1].end_msk_exclusive, '13:50:01')
        self.assertNotIn('evening',set(x.session))
    def test_2022_31_march_normal(self):
        x=self.f('2022-03-31')
        self.assertEqual(x.iloc[-1].end_msk_exclusive, '18:50:01')
    def test_2022_evening_resume(self):
        self.assertIn('evening',set(self.f('2022-09-12').session))
    def test_2025_morning_resume(self):
        self.assertNotIn('morning',set(self.f('2025-01-24').session))
        self.assertIn('morning',set(self.f('2025-01-27').session))
    def test_2025_first_weekend_special(self):
        x=self.f('2025-03-01')
        self.assertEqual(x.iloc[0].start_msk,'14:00:00')
        self.assertEqual(set(x.session), {'weekend'})
    def test_2025_no_trading_special_weekend(self):
        self.assertTrue(self.f('2025-03-08').empty)
    def test_2025_august_testing_no_equity_session(self):
        self.assertTrue(self.f('2025-08-09').empty)
        self.assertTrue(self.f('2025-08-10').empty)
    def test_2025_november_maintenance_no_equity_session(self):
        self.assertTrue(self.f('2025-11-22').empty)
        self.assertTrue(self.f('2025-11-23').empty)
    def test_2025_special_working_saturday(self):
        x=self.f('2025-11-01')
        self.assertEqual(set(x.session),{'morning','main','evening'})
    def test_2025_open_days_equity(self):
        _, days=get_moex_calendar('2025-01-01','2025-12-31',return_days=True)
        self.assertEqual(int(days.day_type.ne('closed').sum()),316)
    def test_2026_open_days_equity(self):
        _, days=get_moex_calendar('2026-01-01','2026-12-31',return_days=True)
        self.assertEqual(int(days.day_type.ne('closed').sum()),337)
    def test_2025_evening_auction_removed(self):
        x=self.f('2025-09-22')
        self.assertEqual(set(x.loc[x.session=='evening','phase']),{'continuous'})
    def test_2026_main_9am(self):
        x=self.f('2026-09-14')
        self.assertEqual(x.loc[x.session=='main','start_msk'].iloc[0], '09:00:00')
    def test_dates_complete(self):
        result, days = get_moex_calendar('2012-01-01','2026-12-31',return_days=True)
        self.assertEqual(len(days),5479)
        self.assertEqual(len(days.loc[days.day_type=='closed']) > 1000,True)
        self.assertTrue(result.calendar_date.is_monotonic_increasing)
    def test_out_of_bounds(self):
        with self.assertRaises(ValueError): self.f('2027-01-02')
    def test_only_main(self):
        x=get_moex_calendar('2026-11-02','2026-11-04',include_sessions=('main',))
        self.assertEqual(set(x.session),{'main'})
    def test_reversed_dates(self):
        with self.assertRaises(ValueError):get_moex_calendar('2026-02-10','2025-02-10')

if __name__=='__main__': unittest.main()
