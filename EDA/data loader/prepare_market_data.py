#!/usr/bin/env python3
"""Convert downloaded MOEX candles and T-Bank trade archives to Parquet.

Requires pandas and pyarrow. Reads data/<TICKER>/ (same folder scheme as MAGN).
"""
import argparse
import csv
import re
import zipfile
from pathlib import Path

import pandas as pd


def valid_symbol(value):
    value = value.strip().upper()
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9._-]{0,31}', value):
        raise argparse.ArgumentTypeError('Invalid ticker or class-code')
    return value


def convert_candles(base, ticker):
    source = base / 'candles_1m_moex' / f'{ticker}_1m_all.csv'
    if not source.is_file():
        print('No combined candles CSV:', source)
        return None
    frame = pd.read_csv(source, low_memory=False)
    if frame.empty:
        print('Empty candles CSV:', source)
        return None
    for field in ('open', 'high', 'low', 'close', 'volume', 'value'):
        if field in frame:
            frame[field] = pd.to_numeric(frame[field], errors='coerce')
    for field in ('begin', 'end'):
        if field in frame:
            frame[field] = pd.to_datetime(frame[field], errors='coerce')
    if 'begin' in frame:
        frame = frame.sort_values('begin', kind='stable')
    target = base / 'analysis' / f'{ticker}_1min.parquet'
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False, compression='zstd')
    print('Minute candles:', target, f'({len(frame):,} rows)')
    print('MOEX candle timestamps represent local exchange clock time, not UTC.')
    return target


def open_trade_csv(file):
    if file.suffix == '.zip':
        with zipfile.ZipFile(file) as archive:
            for member in archive.namelist():
                if member.lower().endswith('.csv'):
                    with archive.open(member) as handle:
                        yield pd.read_csv(handle, low_memory=False)
    elif file.name.endswith('.csv.gz'):
        yield pd.read_csv(file, low_memory=False, compression='gzip')
    elif file.suffix == '.csv':
        yield pd.read_csv(file, low_memory=False)


def convert_ticks(base, ticker, class_code):
    ticker_cc = f'{ticker}_{class_code}'
    folder = 'ticks_tbank' if class_code == 'TQBR' else f'ticks_tbank_{class_code}'
    root = base / folder / 'daily'
    if not root.exists():
        print('No T-Bank trade archives:', root)
        return None
    output = base / 'analysis' / ('ticks_by_day' if class_code == 'TQBR' else f'ticks_by_day_{class_code}')
    output.mkdir(parents=True, exist_ok=True)
    candidates = sorted(
        file for file in root.glob(f'*/{ticker_cc}_trades_*')
        if file.is_file() and (file.suffix in ('.csv', '.zip', '.gz'))
    )
    coverage = []
    for file in candidates:
        pieces = []
        for frame in open_trade_csv(file):
            if frame.empty or 'TRADE_TS' not in frame:
                continue
            if 'TICKER_CC' in frame.columns:
                frame = frame.loc[frame['TICKER_CC'] == ticker_cc].copy()
            if frame.empty:
                continue
            frame['TRADE_TS'] = pd.to_datetime(frame['TRADE_TS'], utc=True, errors='coerce')
            for field in ('PRICE', 'QUANTITY'):
                if field in frame:
                    frame[field] = pd.to_numeric(frame[field], errors='coerce')
            frame = frame.dropna(subset=['TRADE_TS']).sort_values('TRADE_TS', kind='stable')
            if not frame.empty:
                pieces.append(frame)
        if not pieces:
            print('No matching records:', file)
            continue
        frame = pd.concat(pieces, ignore_index=True)
        day = file.name.split('_trades_')[-1].split('.')[0]
        target = output / f'{ticker}_ticks_{day}.parquet'
        frame.to_parquet(target, index=False, compression='zstd')
        coverage.append([day, len(frame), str(frame['TRADE_TS'].min()),
                         str(frame['TRADE_TS'].max()), str(target)])
        print('Trades:', day, f'{len(frame):,} rows')
    report = base / 'analysis' / ('coverage.csv' if class_code == 'TQBR' else f'coverage_{class_code}.csv')
    with report.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['date', 'trade_rows', 'first_trade_utc', 'last_trade_utc', 'file'])
        writer.writerows(coverage)
    print('Trade coverage report:', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Convert downloaded market data to Parquet')
    parser.add_argument('--ticker', type=valid_symbol, required=True)
    parser.add_argument('--class-code', type=valid_symbol, default='TQBR')
    parser.add_argument('--out', default='data')
    parser.add_argument('--mode', choices=['candles', 'ticks', 'all'], default='all')
    args = parser.parse_args(argv)
    base = Path(args.out) / args.ticker
    if args.mode in ('all', 'candles'):
        convert_candles(base, args.ticker)
    if args.mode in ('all', 'ticks'):
        convert_ticks(base, args.ticker, args.class_code)


if __name__ == '__main__':
    main()
