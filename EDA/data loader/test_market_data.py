"""Offline tests for universal market_data.py (no real HTTP calls)."""
import csv
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import market_data as m


class Response:
    def __init__(self, code=200, payload=None, content=b''):
        self.status_code = code
        self.payload = payload
        self.content = content

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')


class FakeMoexSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        if url.endswith('candleborders.json'):
            return Response(payload={'borders': {
                'columns': ['interval', 'begin', 'end'],
                'data': [[1, '2011-12-15 10:00:00', '2026-11-04 18:59:00'],
                         [10, '2011-12-08 10:00:00', '2026-11-04 18:59:00']]}})
        if params['start'] == 0:
            return Response(payload={'candles': {
                'columns': ['open', 'high', 'low', 'close', 'value', 'volume', 'begin', 'end'],
                'data': [[22, 23, 21, 22, 2200, 10, '2026-11-03 10:00:00', '2026-11-03 10:00:59'],
                         [23, 24, 22, 23, 2300, 10, '2026-11-03 10:01:00', '2026-11-03 10:01:59']]}})
        return Response(payload={'candles': {
            'columns': ['open', 'high', 'low', 'close', 'value', 'volume', 'begin', 'end'],
            'data': []}})


class FakeTbankSession:
    def __init__(self, code=200):
        self.calls = []
        self.code = code

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        if url.endswith('2026-11-04'):
            return Response(content=(
                b'TRADE_TS,TICKER_CC,DIRECTION,PRICE,QUANTITY,TRADE_SOURCE,INSTRUMENT_UID\n'
                b'2026-11-04T08:00:00Z,SBER_TQBR,BUY,300,10,EXCHANGE,abc\n'
            ))
        return Response(code=404 if self.code == 200 else self.code)


class DownloaderTests(unittest.TestCase):
    def test_moex_sber_dates_pagination_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = m.parse_args(['candles', '--ticker', 'sber', '--start', '2026-11-03',
                                 '--end', '2026-11-04', '--out', tmp, '--moex-pause', '0'])
            session = FakeMoexSession()
            with patch.object(m, 'new_session', return_value=session):
                target = m.download_candles(args)
                with target.open(newline='', encoding='utf-8') as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]['close'], '22')
                self.assertIn('/SBER/candles.json', session.calls[1][0])
                self.assertEqual(session.calls[1][1]['from'], '2026-11-03')
                self.assertEqual(session.calls[1][1]['till'], '2026-11-04')
                n_calls = len(session.calls)
                m.download_candles(args)
                # Second run only fetches borders; monthly candles are cached.
                self.assertEqual(len(session.calls), n_calls + 1)
            self.assertTrue((Path(tmp) / 'SBER/candles_1m_moex/months/SBER_1m_2026-11.csv').is_file())

    def test_other_ticker_independent_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = m.parse_args(['candles', '--ticker', 'GAZP', '--start', '2026-11-03',
                                 '--end', '2026-11-04', '--out', tmp, '--moex-pause', '0'])
            session = FakeMoexSession()
            with patch.object(m, 'new_session', return_value=session):
                target = m.download_candles(args)
            self.assertIn('/GAZP/', session.calls[0][0])
            self.assertTrue(target.name == 'GAZP_1m_all.csv')
            self.assertFalse((Path(tmp) / 'SBER').exists())

    def test_ticks_sber_archive_resume_and_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = m.parse_args(['ticks', '--ticker', 'SBER', '--start', '2026-11-03',
                                 '--end', '2026-11-04', '--out', tmp])
            session = FakeTbankSession()
            with patch.object(m, 'new_session', return_value=session), patch.object(m.time, 'sleep'):
                m.download_ticks(args)
                m.download_ticks(args)
            self.assertEqual(len(session.calls), 2)
            self.assertEqual(session.calls[0][1]['instrumentId'], 'SBER_TQBR')
            archived = Path(tmp) / 'SBER/ticks_tbank/daily/2026/SBER_TQBR_trades_2026-11-04.csv'
            self.assertTrue(archived.is_file())
            with (Path(tmp) / 'SBER/ticks_tbank/manifest.csv').open(newline='', encoding='utf-8') as handle:
                statuses = {r['date']: r['status'] for r in csv.DictReader(handle)}
            self.assertEqual(statuses, {'2026-11-03': '404', '2026-11-04': 'ok'})

    def test_tbank_class_code_folder_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = m.parse_args(['ticks', '--ticker', 'SBER', '--class-code', 'TQTF',
                                 '--start', '2026-11-04', '--end', '2026-11-04', '--out', tmp])
            fake = FakeTbankSession()
            with patch.object(m, 'new_session', return_value=fake), patch.object(m.time, 'sleep'):
                m.download_ticks(args)
            self.assertEqual(fake.calls[0][1]['instrumentId'], 'SBER_TQTF')
            self.assertTrue((Path(tmp) / 'SBER/ticks_tbank_TQTF/download_state.sqlite').is_file())

    def test_invalid_dates_symbols_and_pause(self):
        for argv in (
            ['candles', '--ticker', '../BAD'],
            ['candles', '--ticker', 'SBER', '--start', '2026-11-05', '--end', '2026-11-04'],
            ['ticks', '--ticker', 'SBER', '--tbank-pause', '1.5'],
            ['ticks', '--ticker', 'SBER', '--max-tick-days', '0'],
        ):
            with self.subTest(argv=argv), patch('sys.stderr'):
                with self.assertRaises(SystemExit):
                    m.parse_args(argv)

    def test_archive_file_signatures(self):
        self.assertEqual(m.get_archive_format(b'TRADE_TS,PRICE\na,b\n'), 'csv')
        self.assertEqual(m.get_archive_format(b'PK\x03\x04xx'), 'zip')
        self.assertEqual(m.get_archive_format(gzip.compress(b'TRADE_TS,PRICE\na,b\n')), 'csv.gz')
        with self.assertRaises(ValueError):
            m.get_archive_format(b'<html>bad response</html>')

    def test_tick_days_include_weekends(self):
        self.assertEqual(list(m.candidate_dates(
            m.date(2026, 11, 1), m.date(2026, 11, 3)
        )), [m.date(2026, 11, 3), m.date(2026, 11, 2), m.date(2026, 11, 1)])

    def test_magn_legacy_month_cache_recognized(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'MAGN/candles_1m_moex/months'
            base.mkdir(parents=True)
            (base / 'MAGN_1m_2026-11.csv').write_text('open,close,begin\n1,1,2026-11-03\n', encoding='utf-8')
            (base / 'MAGN_1m_2026-11.json').write_text(
                '{"from":"2026-11-03","till":"2026-11-04","source":"MOEX_ISS"}',
                encoding='utf-8'
            )
            args = m.parse_args(['candles', '--ticker', 'MAGN', '--start', '2026-11-03',
                                 '--end', '2026-11-04', '--out', tmp])
            session = FakeMoexSession()
            with patch.object(m, 'new_session', return_value=session):
                m.download_candles(args)
            self.assertEqual(len(session.calls), 1)


if __name__ == '__main__':
    unittest.main()
