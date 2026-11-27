"""Offline conversion tests; mock Parquet writer if pyarrow is not installed."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import prepare_market_data as p


class PrepareTests(unittest.TestCase):
    def test_convert_candles_sber(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'SBER'
            folder = base / 'candles_1m_moex'
            folder.mkdir(parents=True)
            (folder / 'SBER_1m_all.csv').write_text(
                'open,high,low,close,value,volume,begin,end\n'
                '300,301,299,300.5,1000,5,2026-11-04 10:00:00,2026-11-04 10:00:59\n',
                encoding='utf-8'
            )
            converted = []
            def fake_to_parquet(frame, path, **kwargs):
                converted.append((frame.copy(), path, kwargs))
            with patch.object(pd.DataFrame, 'to_parquet', fake_to_parquet):
                target = p.convert_candles(base, 'SBER')
            self.assertEqual(target.name, 'SBER_1min.parquet')
            self.assertEqual(converted[0][0]['close'].iloc[0], 300.5)
            self.assertEqual(converted[0][1], target)

    def test_convert_ticks_filters_requested_ticker(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'SBER'
            folder = base / 'ticks_tbank/daily/2026'
            folder.mkdir(parents=True)
            (folder / 'SBER_TQBR_trades_2026-11-04.csv').write_text(
                'TRADE_TS,TICKER_CC,PRICE,QUANTITY\n'
                '2026-11-04T08:00:00Z,SBER_TQBR,300.25,2\n'
                '2026-11-04T08:01:00Z,MAGN_TQBR,20.0,4\n', encoding='utf-8'
            )
            converted = []
            def fake_to_parquet(frame, path, **kwargs):
                converted.append((frame.copy(), path))
            with patch.object(pd.DataFrame, 'to_parquet', fake_to_parquet):
                target = p.convert_ticks(base, 'SBER', 'TQBR')
            self.assertEqual(target.name, 'coverage.csv')
            self.assertEqual(len(converted[0][0]), 1)
            self.assertEqual(converted[0][0]['TICKER_CC'].iloc[0], 'SBER_TQBR')
            self.assertTrue(str(converted[0][0]['TRADE_TS'].dtype).endswith('UTC]'))
            with target.open(newline='', encoding='utf-8') as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(rows[0]['trade_rows'], '1')


if __name__ == '__main__':
    unittest.main()
