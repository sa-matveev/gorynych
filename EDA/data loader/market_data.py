#!/usr/bin/env python3
"""Universal MOEX share downloader: one-minute candles and T-Bank daily trade archives.

Python >= 3.9; dependency: requests.  No API token for these two endpoints.

Examples:
    python market_data.py candles --ticker SBER --start 2011-12-15 --end 2026-11-04
    python market_data.py ticks --ticker SBER --start 2026-11-01 --end 2026-11-04
    python market_data.py all --ticker MAGN --start 2026-11-01 --end 2026-11-04
    python market_data.py report --ticker SBER

Files for each ticker are isolated under <out>/<TICKER>/.
Candles are the unqualified MOEX shares-market series, consistent with the
original MAGN downloader. T-Bank trade archives use TICKER_CLASSCODE (TQBR
by default); class codes other than TQBR have separate storage directories.
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import ssl
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MSK = timezone(timedelta(hours=3))
MOEX_BASE = 'https://iss.moex.com/iss/engines/stock/markets/shares/securities'
TBANK_ROOT = 'https://invest-public-api.tbank.ru/history-trades'
DEFAULT_TICK_START = date(2005, 12, 26)


def msk_today():
    return datetime.now(MSK).date()


def valid_symbol(value):
    value = value.strip().upper()
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9._-]{0,31}', value):
        raise argparse.ArgumentTypeError('Only Latin letters, numbers, ., _ and - are allowed')
    return value


def new_session():
    sess = requests.Session()
    retry = Retry(
        total=6, connect=6, read=4, backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(['GET']),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    sess.mount('https://', HTTPAdapter(max_retries=retry))
    sess.headers['User-Agent'] = 'MOEX-shares-independent-research-downloader/2.0'
    return sess


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def iss_block(sess, ticker, endpoint, section, params=None):
    query = {'iss.meta': 'off', 'iss.only': section}
    if params:
        query.update(params)
    url = f'{MOEX_BASE}/{ticker}/{endpoint}'
    response = sess.get(url, params=query, timeout=(12, 70))
    response.raise_for_status()
    payload = response.json()
    block = payload.get(section)
    if not isinstance(block, dict) or 'columns' not in block or 'data' not in block:
        raise RuntimeError(f'Unexpected MOEX ISS response for {ticker}: {str(payload)[:350]}')
    return block['columns'], block['data']


def next_month(day):
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def fetch_minute_borders(sess, ticker):
    columns, rows = iss_block(sess, ticker, 'candleborders.json', 'borders')
    parsed = [dict(zip(columns, row)) for row in rows]
    minute_borders = [r for r in parsed if str(r.get('interval')) == '1']
    if not minute_borders:
        raise RuntimeError(f'No minute candles available from MOEX for {ticker}')
    first = min(date.fromisoformat(str(r['begin'])[:10]) for r in minute_borders)
    last = max(date.fromisoformat(str(r['end'])[:10]) for r in minute_borders)
    return first, last, minute_borders


def validate_range(start, end):
    if start > end:
        raise ValueError(f'Start date {start} is after end date {end}')


def download_candles(args):
    ticker = args.ticker
    sess = new_session()
    first, last, borders = fetch_minute_borders(sess, ticker)
    requested_start = date.fromisoformat(args.start) if args.start else first
    requested_end = date.fromisoformat(args.end) if args.end else msk_today()
    validate_range(requested_start, requested_end)
    leftmost, rightmost = max(requested_start, first), min(requested_end, last)
    if leftmost > rightmost:
        raise RuntimeError(
            f'No MOEX minute candles for {ticker} in {requested_start}..{requested_end}; '
            f'MOEX reports {first}..{last}'
        )

    out = Path(args.out) / ticker / 'candles_1m_moex'
    parts = out / 'months'
    parts.mkdir(parents=True, exist_ok=True)
    atomic_write(out / 'borders.json', json.dumps(borders, indent=2, ensure_ascii=False).encode('utf-8'))
    print(f'\n[MOEX {ticker}] Available minute history: {first} .. {last}')
    print(f'[MOEX {ticker}] Requested {requested_start} .. {requested_end}; downloading {leftmost} .. {rightmost}')

    month = leftmost.replace(day=1)
    while month <= rightmost:
        until = next_month(month) - timedelta(days=1)
        left, right = max(month, leftmost), min(until, rightmost)
        target = parts / f'{ticker}_1m_{month:%Y-%m}.csv'
        meta = parts / f'{ticker}_1m_{month:%Y-%m}.json'
        signature = {'from': str(left), 'till': str(right), 'source': 'MOEX_ISS', 'ticker': ticker}
        if target.is_file() and meta.is_file() and not args.refresh and right < msk_today():
            try:
                cached_meta = json.loads(meta.read_text(encoding='utf-8'))
                # Accept signatures of files produced by the old MAGN script.
                legacy = {'from': str(left), 'till': str(right), 'source': 'MOEX_ISS'}
                if cached_meta in (signature, legacy):
                    print(f'  {month:%Y-%m}: already downloaded')
                    month = next_month(month)
                    continue
            except (OSError, json.JSONDecodeError):
                pass

        # Download into a temporary file; never destroy previous data on failure.
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', newline='', encoding='utf-8', dir=parts, suffix='.tmp', delete=False
            ) as temp:
                temporary = Path(temp.name)
                writer = csv.writer(temp)
                columns = None
                rows_count = 0
                offset = 0
                while True:
                    cols, rows = iss_block(sess, ticker, 'candles.json', 'candles', {
                        'interval': '1', 'from': str(left), 'till': str(right), 'start': offset,
                    })
                    if columns is None:
                        columns = cols
                        writer.writerow(cols)
                    if columns != cols:
                        raise RuntimeError(f'MOEX changed minute-candle columns for {ticker}')
                    if not rows:
                        break
                    writer.writerows(rows)
                    rows_count += len(rows)
                    offset += len(rows)
                    time.sleep(args.moex_pause)
        except BaseException:
            if 'temporary' in locals():
                temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, target)
        atomic_write(meta, json.dumps(signature, indent=2).encode('utf-8'))
        print(f'  {month:%Y-%m}: {rows_count:,} bars')
        month = next_month(month)

    # Aggregate all locally stored months for this ticker (including previous runs).
    # Stream CSVs to disk rather than loading the full history into RAM.
    combined = out / f'{ticker}_1m_all.csv'
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', newline='', encoding='utf-8', dir=out, suffix='.tmp', delete=False
        ) as temp:
            temporary = Path(temp.name)
            writer = csv.writer(temp)
            header = None
            total = 0
            for part in sorted(parts.glob(f'{ticker}_1m_????-??.csv')):
                with part.open(newline='', encoding='utf-8') as source:
                    reader = csv.reader(source)
                    this_header = next(reader, None)
                    if this_header is None:
                        continue
                    if header is None:
                        header = this_header
                        writer.writerow(header)
                    elif this_header != header:
                        raise RuntimeError(f'Incompatible candle columns in {part}')
                    for record in reader:
                        writer.writerow(record)
                        total += 1
    except BaseException:
        if 'temporary' in locals():
            temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, combined)
    print(f'[MOEX {ticker}] Combined {total:,} minute bars -> {combined}')
    return combined


def tick_base(args):
    # Preserve MAGN's existing folder layout for the default class code.
    folder = 'ticks_tbank' if args.class_code == 'TQBR' else f'ticks_tbank_{args.class_code}'
    return Path(args.out) / args.ticker / folder


def connect_db(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute('''CREATE TABLE IF NOT EXISTS tick_downloads (
        trade_date TEXT PRIMARY KEY, status TEXT NOT NULL,
        path TEXT, bytes INTEGER, checked_utc TEXT NOT NULL)''')
    connection.commit()
    return connection


def status_record(connection, day, status, path='', nbytes=0):
    connection.execute('INSERT OR REPLACE INTO tick_downloads VALUES (?,?,?,?,?)',
                       (str(day), status, str(path), nbytes, datetime.now(timezone.utc).isoformat()))
    connection.commit()


def get_status(connection, day):
    row = connection.execute('SELECT status,path FROM tick_downloads WHERE trade_date=?',
                             (str(day),)).fetchone()
    return row if row is not None else (None, None)


def candidate_dates(first, last):
    """Yield every calendar day: historical special Saturday sessions exist."""
    day = last
    while day >= first:
        yield day
        day -= timedelta(days=1)


def get_archive_format(payload):
    if payload.startswith(b'PK\x03\x04'):
        return 'zip'
    if payload.startswith(b'\x1f\x8b'):
        return 'csv.gz'
    if payload.lstrip().lower().startswith((b'<html', b'<!doctype', b'{"error"', b'{"code"')):
        raise ValueError('Received HTML/JSON instead of archived trades')
    if b'PRICE' not in payload[:1024].upper() and b'TRADE_TS' not in payload[:1024].upper():
        raise ValueError('Response is not recognized as a trades CSV/ZIP/GZIP')
    return 'csv'


def save_trade_archive(base, ticker_cc, day, payload):
    suffix = get_archive_format(payload)
    destination = base / str(day.year) / f'{ticker_cc}_trades_{day}.{suffix}'
    atomic_write(destination, payload)
    return destination


def prepare_tbank_ca_bundle(root_file, sub_file, destination):
    """Use provided Russian Trusted CA certificates in this HTTPS session only."""
    def to_pem(path):
        raw = Path(path).read_bytes()
        if b'-----BEGIN CERTIFICATE-----' in raw:
            return raw.decode('ascii').strip() + '\n'
        return ssl.DER_cert_to_PEM_cert(raw)

    atomic_write(destination, (to_pem(root_file) + to_pem(sub_file)).encode('ascii'))
    return destination


def export_manifest(connection, path):
    records = connection.execute('''SELECT trade_date,status,path,bytes,checked_utc
                                    FROM tick_downloads ORDER BY trade_date''').fetchall()
    with path.open('w', newline='', encoding='utf-8') as source:
        writer = csv.writer(source)
        writer.writerow(['date', 'status', 'file', 'bytes', 'checked_utc'])
        writer.writerows(records)


def download_ticks(args):
    start = date.fromisoformat(args.start) if args.start else DEFAULT_TICK_START
    end = date.fromisoformat(args.end) if args.end else msk_today() - timedelta(days=1)
    validate_range(start, end)
    ticker_cc = f'{args.ticker}_{args.class_code}'
    out = tick_base(args)
    out.mkdir(parents=True, exist_ok=True)
    connection = connect_db(out / 'download_state.sqlite')
    sess = new_session()
    if bool(args.tbank_ca_root) != bool(args.tbank_ca_sub):
        connection.close()
        raise ValueError('Provide both --tbank-ca-root and --tbank-ca-sub')
    if args.tbank_ca_root:
        bundle = prepare_tbank_ca_bundle(
            args.tbank_ca_root, args.tbank_ca_sub, out / 'tbank_ca_bundle.pem'
        )
        sess.verify = str(bundle.resolve())
        print('[T-Bank] Using CA bundle only for this HTTPS session:', bundle)

    print(f'\n[T-Bank {ticker_cc}] Searching daily archives {start} .. {end}')
    print(f'[T-Bank] Minimum time between requests: {args.tbank_pause:.2f}s')
    requests_made = 0
    counts = {'downloaded': 0, 'missing_404': 0, 'cached': 0, 'server_errors': 0}
    consecutive_errors = 0
    last_request = 0.0
    try:
        for day in candidate_dates(start, end):
            status, old_path = get_status(connection, day)
            expected = out / 'daily' / str(day.year)
            old_file_found = bool(old_path and (Path(old_path).is_file() or (expected / Path(old_path).name).is_file()))
            if status == 'ok' and old_file_found and not args.refresh:
                counts['cached'] += 1
                continue
            if status == '404' and not args.recheck_missing and not args.refresh:
                counts['cached'] += 1
                continue
            if args.max_tick_days is not None and requests_made >= args.max_tick_days:
                break
            wait = args.tbank_pause - (time.monotonic() - last_request)
            if wait > 0:
                time.sleep(wait)
            last_request = time.monotonic()
            try:
                response = sess.get(f'{TBANK_ROOT}/{day}', params={'instrumentId': ticker_cc},
                                    timeout=(15, 180))
            except requests.RequestException:
                # Network failures should never be recorded as absent trading data.
                raise
            requests_made += 1
            if 500 <= response.status_code < 600:
                status_record(connection, day, f'http_{response.status_code}')
                counts['server_errors'] += 1
                consecutive_errors += 1
                print(f'  {day}: HTTP {response.status_code}; will retry on next run')
                if consecutive_errors >= args.max_server_errors:
                    raise RuntimeError('Stopping after repeated T-Bank server failures')
                continue
            consecutive_errors = 0
            if response.status_code == 404:
                status_record(connection, day, '404')
                counts['missing_404'] += 1
            elif response.status_code == 200:
                target = save_trade_archive(out / 'daily', ticker_cc, day, response.content)
                # Store absolute paths to allow resuming in another working directory.
                status_record(connection, day, 'ok', target.resolve(), len(response.content))
                counts['downloaded'] += 1
                print(f'  {day}: {len(response.content)/1e6:.2f} MB -> {target.name}')
            elif response.status_code in (401, 403):
                raise RuntimeError(f'T-Bank denied archive access (HTTP {response.status_code})')
            else:
                response.raise_for_status()
                raise RuntimeError(f'Unexpected T-Bank response HTTP {response.status_code}')
            if requests_made % 100 == 0:
                print(f'  progress: {requests_made} requests, {counts}')
    finally:
        export_manifest(connection, out / 'manifest.csv')
        connection.close()
    print('[T-Bank] Summary:', counts)
    print('[T-Bank] Manifest:', out / 'manifest.csv')


def report(args):
    ticker = args.ticker
    base = Path(args.out) / ticker
    months = sorted((base / 'candles_1m_moex' / 'months').glob(f'{ticker}_1m_????-??.csv'))
    print('Ticker:', ticker)
    print('Data directory:', base.resolve())
    print('MOEX candle months:', len(months))
    if months:
        print('First:', months[0], 'Last:', months[-1])
        combined = base / 'candles_1m_moex' / f'{ticker}_1m_all.csv'
        print('Combined CSV exists:', combined.exists())
    db_path = tick_base(args) / 'download_state.sqlite'
    if db_path.exists():
        connection = connect_db(db_path)
        try:
            print('T-Bank trade archives by status:')
            for status, count in connection.execute('SELECT status, COUNT(*) FROM tick_downloads GROUP BY status'):
                print(' ', status, count)
            dates = connection.execute(
                "SELECT MIN(trade_date), MAX(trade_date) FROM tick_downloads WHERE status='ok'"
            ).fetchone()
            print('Successfully downloaded dates:', dates)
        finally:
            connection.close()
    else:
        print('No T-Bank archive manifest yet')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Download MOEX 1-minute candles and T-Bank trade archives')
    parser.add_argument('mode', choices=['candles', 'ticks', 'all', 'report'])
    parser.add_argument('--ticker', required=True, type=valid_symbol, help='MOEX security ID, e.g. SBER or MAGN')
    parser.add_argument('--class-code', type=valid_symbol, default='TQBR', help='T-Bank class code (default TQBR)')
    parser.add_argument('--start', help='First date YYYY-MM-DD; candles default to MOEX earliest')
    parser.add_argument('--end', help='Last date YYYY-MM-DD (inclusive)')
    parser.add_argument('--out', default='data', help='Directory containing <TICKER>/ folders')
    parser.add_argument('--moex-pause', type=float, default=0.25)
    parser.add_argument('--tbank-pause', type=float, default=2.1)
    parser.add_argument('--tbank-ca-root', help='Root CA .cer file; no Windows installation')
    parser.add_argument('--tbank-ca-sub', help='Subordinate CA .cer file')
    parser.add_argument('--max-tick-days', type=int, default=None, help='Maximum T-Bank HTTP requests this run')
    parser.add_argument('--refresh', action='store_true', help='Re-download matching cached data')
    parser.add_argument('--recheck-missing', action='store_true', help='Retry days previously marked 404')
    parser.add_argument('--max-server-errors', type=int, default=3)
    args = parser.parse_args(argv)
    try:
        if args.start:
            date.fromisoformat(args.start)
        if args.end:
            date.fromisoformat(args.end)
    except ValueError:
        parser.error('--start and --end must use YYYY-MM-DD')
    if args.start and args.end and args.start > args.end:
        parser.error('--start must not be after --end')
    if args.moex_pause < 0:
        parser.error('--moex-pause must be nonnegative')
    if args.tbank_pause < 2.0:
        parser.error('T-Bank limit is 30 archive files per minute: --tbank-pause must be >= 2')
    if args.max_tick_days is not None and args.max_tick_days < 1:
        parser.error('--max-tick-days must be >= 1')
    if args.max_server_errors < 1:
        parser.error('--max-server-errors must be >= 1')
    if bool(args.tbank_ca_root) != bool(args.tbank_ca_sub):
        parser.error('Provide both --tbank-ca-root and --tbank-ca-sub')
    return args


def main(argv=None):
    args = parse_args(argv)
    failures = []
    if args.mode in ('all', 'candles'):
        try:
            download_candles(args)
        except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
            failures.append(('candles', str(exc)))
            print('[MOEX] ERROR:', exc, file=sys.stderr)
    if args.mode in ('all', 'ticks'):
        try:
            download_ticks(args)
        except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
            failures.append(('ticks', str(exc)))
            print('[T-Bank] ERROR:', exc, file=sys.stderr)
    if args.mode == 'report' or args.mode == 'all':
        report(args)
    if failures:
        print('Source errors:', failures, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
