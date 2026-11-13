"""H2 免费数据采集和输入审计；不运行投资回测、不推断公司行动。"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import parse_qs, urlparse

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'data/quant-research/experiments/personal-active-quant/inputs/h2'
H2_POOL = ('SH518880', 'SZ159985', 'SH513100', 'SH510300', 'SZ159915',
           'SZ159992', 'SH515700', 'SH510150', 'SH515790', 'SH515880',
           'SH512720', 'SH512660', 'SZ159740')
DATA_SYMBOLS = H2_POOL + ('SH511010',)
# 仅决定请求起点，不构成上市日期核验。确认性运行另需原件支持的 review。
COLLECTION_START_HINTS = dict(zip(DATA_SYMBOLS, (
    '2013-07-29', '2019-12-05', '2013-05-15', '2012-05-28', '2011-12-09',
    '2020-04-10', '2020-02-10', '2011-02-25', '2020-12-18', '2019-09-06',
    '2019-08-16', '2016-08-08', '2021-05-27', '2013-03-25')))
ACTION_COLUMNS = ['symbol', 'action_type', 'action_date', 'record_date', 'pay_date',
                  'tradable_date', 'cash_per_share', 'share_multiplier', 'source_url']
SINA_DECODER_SHA256 = '39a599c94dde4df1c2eb0882d4bff9560160cfd52ead0797cebb04b3122c2f52'


class InputError(ValueError):
    """输入无法证明所需事实，不能继续确认性实验。"""


def public_url(value):
    return isinstance(value, str) and bool(re.match(r'^https?://[^/\s]+/', value))


def tencent_url(symbol, start, end, mode):
    if mode not in {'raw', 'qfq'}:
        raise InputError('unsupported adjustment mode')
    if symbol not in DATA_SYMBOLS:
        raise InputError('symbol is outside the frozen data universe')
    suffix = '' if mode == 'raw' else 'qfq'
    return ('https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param='
            + f'{symbol.lower()},day,{start},{end},640,{suffix}')


def http_get(url):
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(request, timeout=25) as response:
        body = response.read(12_000_001)
    if not body or len(body) > 12_000_000:
        raise InputError('empty or oversized provider response')
    return body


def cached_get(cache, url, transport=http_get):
    """每个公开查询单独缓存；异常响应不伪装成空数据。"""
    cache = Path(cache)
    key = hashlib.sha256(url.encode()).hexdigest()
    path, meta_path = cache / (key + '.bin'), cache / (key + '.meta.json')
    if path.is_file() and meta_path.is_file():
        body = path.read_bytes()
        metadata = json.loads(meta_path.read_text())
        if metadata.get('url') != url or metadata.get('sha256') != hashlib.sha256(body).hexdigest():
            raise InputError('cache provenance or checksum mismatch')
        return body
    body = transport(url)
    if not isinstance(body, bytes) or not body:
        raise InputError('provider returned no bytes')
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    meta_path.write_text(json.dumps({
        'url': url, 'fetched_utc': datetime.now(timezone.utc).isoformat(),
        'sha256': hashlib.sha256(body).hexdigest(), 'bytes': len(body),
    }, ensure_ascii=False, indent=2) + '\n')
    return body


def normalize_sina_history(rows, symbol):
    if not isinstance(rows, list) or not rows:
        raise InputError('empty independent Sina price history')
    frame = pd.DataFrame(rows)
    required = ['date', 'open', 'high', 'low', 'close', 'volume', 'amount']
    if not set(required).issubset(frame):
        raise InputError('incomplete independent Sina price fields')
    frame = frame[required].rename(columns={'date': 'trade_date'})
    frame['trade_date'] = pd.to_datetime(frame.trade_date, utc=True).dt.tz_localize(None).dt.normalize()
    for column in required[1:]:
        frame[column] = pd.to_numeric(frame[column], errors='coerce').astype(float)
        if not frame[column].map(math.isfinite).all():
            raise InputError('invalid independent Sina numeric field')
    if (frame[['open', 'high', 'low', 'close']] <= 0).any().any() or (frame[['volume', 'amount']] < 0).any().any():
        raise InputError('invalid independent Sina price or liquidity')
    if ((frame.high < frame[['open', 'close', 'low']].max(axis=1)) |
            (frame.low > frame[['open', 'close', 'high']].min(axis=1))).any() or frame.trade_date.duplicated().any():
        raise InputError('inconsistent independent Sina OHLC or duplicate date')
    frame.insert(0, 'symbol', symbol)
    frame['price_kind'], frame['volume_unit'], frame['price_source'] = 'raw-executable', 'fund-shares', 'sina'
    return frame.sort_values('trade_date').reset_index(drop=True)


def decode_sina_history(body, symbol, decoder):
    if hashlib.sha256(decoder.encode()).hexdigest() != SINA_DECODER_SHA256:
        raise InputError('unreviewed Sina decoder source')
    text = body.decode() if isinstance(body, bytes) else body
    match = re.search(r'=\s*"([^"]+)"', text)
    if match is None:
        raise InputError('unrecognized encoded Sina daily history')
    # 被审查并固定哈希的纯解码函数；行情字符串不作为代码执行。
    program = ("const fs=require('fs'),vm=require('vm');"
               "const x=JSON.parse(fs.readFileSync(0,'utf8')),c=vm.createContext({});"
               "vm.runInContext(x.decoder,c,{timeout:1000});c.input=x.encoded;"
               "process.stdout.write(JSON.stringify(vm.runInContext('d(input)',c,{timeout:5000}))); ")
    result = subprocess.run(['node', '-e', program], input=json.dumps({'decoder': decoder, 'encoded': match.group(1)}),
                            text=True, capture_output=True, check=True, timeout=15)
    return normalize_sina_history(json.loads(result.stdout), symbol)


def collect_sina_history(output, *, end, transport=http_get):
    output = Path(output)
    source_url = 'https://raw.githubusercontent.com/akfamily/akshare/master/akshare/stock/cons.py'
    source = cached_get(output / 'primary-documents', source_url, transport).decode()
    decoder = None
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'hk_js_decode'
                                                    for target in statement.targets):
            decoder = ast.literal_eval(statement.value)
            break
    if not isinstance(decoder, str):
        raise InputError('Sina decoder constant missing')
    frames, evidence = {}, []
    for symbol in DATA_SYMBOLS:
        url = 'https://finance.sina.com.cn/realstock/company/' + symbol.lower() + '/hisdata_klc2/klc_kl.js'
        frame = decode_sina_history(cached_get(output / 'sina-history-raw', url, transport), symbol, decoder)
        frame = frame[frame.trade_date <= pd.Timestamp(end)].copy()
        directory = output / symbol
        directory.mkdir(parents=True, exist_ok=True)
        frame.to_csv(directory / 'sina-raw-bars.csv', index=False)
        frames[symbol] = frame
        primary_path = directory / 'raw-bars.csv'
        comparisons = []
        if primary_path.is_file():
            primary = pd.read_csv(primary_path, parse_dates=['trade_date'])
            merged = primary[['trade_date', 'close', 'volume']].merge(
                frame[['trade_date', 'close', 'volume']], on='trade_date', suffixes=('_tencent', '_sina'))
            for row in merged[merged.volume_sina > 0].tail(3).to_dict('records'):
                comparisons.append({'trade_date': str(row['trade_date'].date()),
                    'tencent_shares': row['volume_tencent'], 'sina_shares': row['volume_sina'],
                    'close_tencent': row['close_tencent'], 'close_sina': row['close_sina'],
                    'consistent': abs(row['close_tencent'] - row['close_sina']) <= .00101 and
                        abs(row['volume_tencent'] - row['volume_sina']) <= max(100., row['volume_sina'] * .001)})
        evidence.append({'symbol': symbol, 'source_url': url, 'raw_rows': len(frame),
                         'raw_first': str(frame.trade_date.min().date()), 'raw_last': str(frame.trade_date.max().date()),
                         'comparisons': comparisons,
                         'volume_unit_verified': len(comparisons) == 3 and all(row['consistent'] for row in comparisons)})
        print(json.dumps({'sina_symbol': symbol, 'rows': len(frame),
                          'volume_verified': evidence[-1]['volume_unit_verified']}), flush=True)
    (output / 'sina-independent-evidence.json').write_text(json.dumps({
        'decoder_source_url': source_url, 'decoder_sha256': SINA_DECODER_SHA256,
        'scope': 'independent raw history and fund-share volume; no investment returns',
        'assets': evidence}, ensure_ascii=False, indent=2) + '\n')
    return frames


def eastmoney_url(symbol, begin, end):
    secid = ('1.' if symbol.startswith('SH') else '0.') + symbol[2:]
    return ('https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=' + secid
            + '&klt=101&fqt=0&beg=' + pd.Timestamp(begin).strftime('%Y%m%d')
            + '&end=' + pd.Timestamp(end).strftime('%Y%m%d')
            + '&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61')


def parse_eastmoney(payload, symbol):
    if isinstance(payload, (bytes, str)):
        payload = json.loads(payload)
    data = payload.get('data')
    if payload.get('rc') != 0 or not isinstance(data, dict) or data.get('code') != symbol[2:]:
        raise InputError('invalid Eastmoney response, not evidence of no quote')
    if not isinstance(data.get('klines'), list):
        raise InputError('Eastmoney daily history is absent')
    rows = []
    for value in data['klines']:
        fields = value.split(',')
        if len(fields) < 7:
            raise InputError('invalid Eastmoney daily layout')
        rows.append({'date': fields[0], 'open': fields[1], 'close': fields[2],
                     'high': fields[3], 'low': fields[4], 'volume': float(fields[5]) * 100.,
                     'amount': fields[6]})
    if not rows:
        return pd.DataFrame(columns=['symbol', 'trade_date', 'open', 'high', 'low', 'close',
                                     'volume', 'amount', 'price_kind', 'volume_unit', 'price_source'])
    frame = normalize_sina_history(rows, symbol)
    frame['price_source'] = 'eastmoney'
    nonzero = frame[frame.volume > 0]
    average = nonzero.amount / nonzero.volume
    if ((average < nonzero.low - .0011) | (average > nonzero.high + .0011)).any():
        raise InputError('Eastmoney amount/share units do not reconcile with OHLC')
    return frame


def supplement_warmup(prefix, symbol, calendar, first_required, boundary, output, transport):
    dates = pd.DatetimeIndex(pd.to_datetime(calendar))
    expected = set(dates[(dates >= first_required) & (dates < boundary)])
    missing = sorted(expected - set(prefix.trade_date))
    if not missing:
        return prefix, []
    begin, end = missing[0] - pd.Timedelta(days=7), missing[-1] + pd.Timedelta(days=7)
    url = eastmoney_url(symbol, begin, end)
    cache = Path(output) / 'eastmoney-raw'
    body = None
    for metadata_path in cache.glob('*.meta.json'):
        metadata = json.loads(metadata_path.read_text())
        candidate = metadata['url']
        query = parse_qs(urlparse(candidate).query)
        if (query.get('secid') == [('1.' if symbol.startswith('SH') else '0.') + symbol[2:]] and
                query.get('fqt') == ['0'] and
                pd.Timestamp(query.get('beg', ['19000101'])[0]) <= missing[0] and
                pd.Timestamp(query.get('end', ['19000101'])[0]) >= missing[-1]):
            body, url = cached_get(cache, candidate), candidate
            break
    if body is None:
        body = cached_get(cache, url, transport)
    other = parse_eastmoney(body, symbol)
    if other.empty:
        raise InputError('empty surrounding Eastmoney interval cannot prove isolated no-quote dates')
    overlap = prefix[['trade_date', 'close']].merge(other[['trade_date', 'close']], on='trade_date', suffixes=('_sina', '_em'))
    if not overlap.empty and (abs(overlap.close_sina - overlap.close_em) > .0011).any():
        raise InputError('Sina/Eastmoney overlapping warmup prices conflict')
    additions = other[other.trade_date.isin(missing)]
    combined = pd.concat([prefix, additions], ignore_index=True).sort_values('trade_date')
    absent = sorted(set(missing) - set(other.trade_date))
    evidence = [{'date': str(day.date()), 'verified': True, 'evidence_grade': 'C',
                 'classification': 'two-provider-no-quote-not-official-suspension',
                 'source_url': url,
                 'source_urls': [url, 'https://finance.sina.com.cn/realstock/company/' + symbol.lower() + '/hisdata_klc2/klc_kl.js'],
                 'order_policy': 'reject', 'valuation_policy': 'carry-mark-unless-documented-action'} for day in absent]
    other.to_csv(Path(output) / symbol / 'eastmoney-warmup-crosscheck.csv', index=False)
    return combined, evidence


def cached_covering_interval(cache, symbol, mode, begin, finish, calendar):
    dates = pd.DatetimeIndex(pd.to_datetime(calendar)) if calendar is not None else pd.DatetimeIndex([])
    required = dates[(dates >= pd.Timestamp(begin)) & (dates <= pd.Timestamp(finish))]
    first = required.min() if not required.empty else pd.Timestamp(begin)
    last = required.max() if not required.empty else pd.Timestamp(finish)
    for meta_path in Path(cache).glob('*.meta.json'):
        metadata = json.loads(meta_path.read_text())
        url = metadata.get('url', '')
        if '?param=' not in url:
            continue
        fields = url.split('?param=', 1)[1].split(',')
        if (len(fields) != 6 or fields[0] != symbol.lower() or
                fields[-1] != ('' if mode == 'raw' else 'qfq')):
            continue
        if pd.Timestamp(fields[2]) <= first and pd.Timestamp(fields[3]) >= last:
            return cached_get(cache, url)
    return None


def parse_tencent(payload, symbol, mode, *, allow_identity=False):
    if isinstance(payload, bytes):
        payload = json.loads(payload)
    elif isinstance(payload, str):
        payload = json.loads(payload)
    if mode not in {'raw', 'qfq'} or payload.get('code', 0) != 0:
        raise InputError('provider error or unsupported mode')
    key = 'day' if mode == 'raw' else 'qfqday'
    data = payload.get('data', {}).get(symbol.lower(), {})
    identity = mode == 'qfq' and key not in data and allow_identity and 'day' in data
    rows = data.get('day' if identity else key)
    if not isinstance(rows, list) or not rows:
        raise InputError('provider did not supply requested ' + key)
    if any(not isinstance(row, list) or len(row) < 6 for row in rows):
        raise InputError('invalid Tencent daily row layout')
    frame = pd.DataFrame([row[:6] for row in rows],
                         columns=['trade_date', 'open', 'close', 'high', 'low', 'volume'])
    frame['trade_date'] = pd.to_datetime(frame.trade_date, errors='coerce').dt.normalize()
    if frame.trade_date.isna().any():
        raise InputError('invalid quote date')
    for column in ['open', 'close', 'high', 'low', 'volume']:
        frame[column] = pd.to_numeric(frame[column], errors='coerce').astype(float)
        if not frame[column].map(math.isfinite).all():
            raise InputError('non-finite quote ' + column)
    if (frame[['open', 'close', 'high', 'low']] <= 0).any().any() or (frame.volume < 0).any():
        raise InputError('invalid price or negative volume')
    if ((frame.high < frame[['open', 'close', 'low']].max(axis=1)) |
            (frame.low > frame[['open', 'close', 'high']].min(axis=1))).any():
        raise InputError('inconsistent OHLC range')
    if frame.groupby('trade_date').nunique().max().max() > 1:
        raise InputError('conflicting duplicate daily rows')
    frame = frame.drop_duplicates('trade_date').sort_values('trade_date').reset_index(drop=True)
    frame.insert(0, 'symbol', symbol)
    if mode == 'raw':
        # 腾讯该日线端点的成交量单位为手；review 必须补独立份额单位核验。
        frame['volume'] *= 100.
        frame['price_kind'] = 'raw-executable'
        frame['volume_unit'] = 'fund-shares'
    else:
        frame = frame.drop(columns='volume').rename(
            columns={column: 'signal_' + column for column in ['open', 'close', 'high', 'low']})
        frame['price_kind'] = 'identity-qfq-response' if identity else 'qfq-crosscheck-only'
    return frame


def parse_action_candidates(html, symbol):
    """网页结果永远是待核验候选；暂无记录不等于完整无分红事实。"""
    if isinstance(html, bytes):
        html = html.decode('utf-8', errors='replace')
    recognized_empty = bool(re.search(r'暂无(?:分红|拆分)(?:信息|记录)?', html))
    try:
        tables = pd.read_html(io.StringIO(html), flavor='lxml')
    except (ValueError, ImportError):
        tables = []
    candidates, recognized = [], recognized_empty
    for table in tables:
        columns = [str(column) for column in table.columns]
        if '除息日' in columns:
            recognized = True
            cash_column = next((column for column in columns if '每10份' in column), None)
            if cash_column is None:
                raise InputError('unrecognized cash dividend layout')
            for row in table.to_dict('records'):
                if '暂无' in str(row):
                    continue
                numbers = re.findall(r'\d+(?:\.\d+)?', str(row[cash_column]))
                if not numbers:
                    raise InputError('cash dividend candidate missing amount')
                candidates.append({
                    'symbol': symbol, 'action_type': 'cash_dividend',
                    'action_date': str(pd.Timestamp(row['除息日']).date()),
                    'record_date': str(row.get('权益登记日', '')),
                    'pay_date': str(row.get('分红发放日', '')),
                    'cash_per_share': float(numbers[-1]) / 10., 'verified': False,
                })
        elif any('拆分' in column or '折算' in column for column in columns):
            recognized = True
            # 拆分表结构跨产品不同，保留行原件，绝不从价差猜比例或生效日。
            candidates.extend({'symbol': symbol, 'action_type': 'share-change-candidate',
                               'provider_row': {str(k): str(v) for k, v in row.items()},
                               'verified': False} for row in table.to_dict('records')
                              if '暂无' not in str(row))
    if not recognized:
        raise InputError('unrecognized corporate action page; not evidence of no actions')
    return {'status': 'retrieved-unverified', 'complete': False, 'candidate_events': candidates}


def parse_sina_actions(text, symbol):
    if isinstance(text, bytes):
        text = text.decode('utf-8', errors='strict')
    if not text.lstrip().startswith('var ') or '=' not in text:
        raise InputError('unrecognized Sina action response')
    try:
        obj, _ = json.JSONDecoder().raw_decode(text.split('=', 1)[1].lstrip())
        records = obj['data']
        if not records or int(obj['total']) != len(records):
            raise InputError('incomplete Sina action records')
        ordered = sorted(records, key=lambda row: row['d'])
        if ordered[0]['d'] != '1900-01-01' or float(ordered[0]['u']) != 0:
            raise InputError('Sina cumulative dividend baseline is missing')
        cash_events, share_candidates = [], []
        previous_u, previous_s = 0., float(ordered[0]['s'])
        for row in ordered[1:]:
            date = str(pd.Timestamp(row['d']).date())
            cumulative, shares = float(row['u']), float(row['s'])
            if not all(math.isfinite(value) for value in (cumulative, shares)) or shares <= 0:
                raise InputError('invalid Sina action values')
            change = cumulative - previous_u
            if change < -1e-8:
                raise InputError('Sina cumulative dividends decrease; basis review required')
            if change > 1e-8:
                cash_events.append({'symbol': symbol, 'action_date': date,
                                    'cash_per_share': change, 'verified': False})
            if abs(shares / previous_s - 1.) > 1e-8:
                share_candidates.append({'symbol': symbol, 'first_adjusted_trade_date': date,
                                         'share_multiplier': shares / previous_s, 'verified': False})
            previous_u, previous_s = cumulative, shares
        return {'status': 'retrieved-unverified', 'cash_events': cash_events,
                'share_change_candidates': share_candidates, 'records': records}
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as error:
        raise InputError('invalid Sina corporate action response: ' + str(error)) from error


def crosscheck_actions(symbol, first, second):
    eastmoney = 'https://fundf10.eastmoney.com/fhsp_' + symbol[2:] + '.html'
    sina = 'https://finance.sina.com.cn/realstock/company/' + symbol.lower() + '/hfq.js'
    left = {row['action_date']: row for row in first['candidate_events']
            if row.get('action_type') == 'cash_dividend'}
    right = {row['action_date']: row for row in second['cash_events']}
    matched = set(left) == set(right) and all(
        abs(left[date]['cash_per_share'] - right[date]['cash_per_share']) <= 1e-6 for date in left)
    events = []
    if matched:
        for date in sorted(left):
            row = dict(left[date])
            row.update(crosschecked=True, source_urls=[eastmoney, sina], source_url=eastmoney)
            events.append(row)
    return {'evidence_grade': 'B-two-provider-cash-tables',
            'cash_actions_complete': matched,
            'share_actions_complete': not second['share_change_candidates'],
            'source_urls': [eastmoney, sina], 'events': events,
            'cash_crosscheck_match': matched,
            'cash_crosscheck_only_left': sorted(set(left) - set(right)),
            'cash_crosscheck_only_right': sorted(set(right) - set(left)),
            'share_change_candidates': second['share_change_candidates']}


def reviewed_actions(symbol, review):
    info = review.get(symbol)
    if not isinstance(info, dict):
        raise InputError('missing corporate action review')
    if (info.get('cash_actions_complete') is not True or
            info.get('share_actions_complete') is not True or
            not info.get('source_urls') or not all(public_url(url) for url in info['source_urls'])):
        raise InputError('incomplete or unsourced corporate action review')
    if not isinstance(info.get('events'), list):
        raise InputError('review must explicitly list events, including reviewed zero events')
    rows = []
    for event in info['events']:
        urls = event.get('source_urls', [])
        two_sources = (event.get('crosschecked') is True and len(urls) >= 2 and
                       all(public_url(url) for url in urls) and
                       len({urlparse(url).hostname for url in urls}) >= 2)
        if (event.get('verified') is not True and not two_sources) or not public_url(event.get('source_url')):
            raise InputError('unverified or unsourced corporate action')
        kind = event.get('action_type')
        if kind not in {'cash_dividend', 'split'}:
            raise InputError('unsupported corporate action type')
        date = pd.Timestamp(event['action_date']).normalize()
        if pd.isna(date):
            raise InputError('invalid action_date')
        row = {name: event.get(name) for name in ACTION_COLUMNS}
        row.update(symbol=symbol, action_date=date, cash_per_share=0., share_multiplier=1.)
        if kind == 'cash_dividend':
            if not event.get('pay_date'):
                raise InputError('cash dividend requires pay_date')
            row['pay_date'] = pd.Timestamp(event['pay_date']).normalize()
            row['cash_per_share'] = float(event['cash_per_share'])
            if (pd.isna(row['pay_date']) or row['pay_date'] < date or
                    not math.isfinite(row['cash_per_share']) or row['cash_per_share'] <= 0):
                raise InputError('invalid dividend amount or payment date')
        else:
            row['share_multiplier'] = float(event['share_multiplier'])
            if not math.isfinite(row['share_multiplier']) or row['share_multiplier'] <= 0:
                raise InputError('invalid share multiplier')
        rows.append(row)
    frame = pd.DataFrame(rows, columns=ACTION_COLUMNS)
    if not frame.empty and frame.duplicated(['symbol', 'action_type', 'action_date']).any():
        raise InputError('duplicate reviewed corporate action')
    return frame


def total_return_signal(raw, actions):
    """只构造信号输入；现金可交易到账仍由账户按 pay_date 单独处理。"""
    rows, factor, previous_date = [], 1., None
    for row in raw.sort_values('trade_date').to_dict('records'):
        if previous_date is not None:
            interval = actions[(pd.to_datetime(actions.action_date) > previous_date) &
                               (pd.to_datetime(actions.action_date) <= row['trade_date'])]
            split = float(interval.share_multiplier.prod()) if not interval.empty else 1.
            cash = float(interval.cash_per_share.sum()) if not interval.empty else 0.
            if split != 1. and cash:
                raise InputError('simultaneous cash and split need explicit share basis')
            factor *= split + cash / row['close']
        rows.append({'symbol': row['symbol'], 'trade_date': row['trade_date'],
                     'signal_close': row['close'] * factor, 'action_factor': factor,
                     'price_kind': 'documented-action-total-return-signal-only'})
        previous_date = row['trade_date']
    return pd.DataFrame(rows)


def audit_asset(symbol, raw, signal, review, *, start, end, calendar, crosscheck_start=None):
    problems = []
    info = review.get(symbol, {})
    if not (info.get('listing_verified') is True and public_url(info.get('listing_source_url'))):
        problems.append('listing review is missing or unverified')
    if not (info.get('volume_unit_verified') is True and public_url(info.get('volume_source_url'))):
        problems.append('volume unit review is missing or unverified')
    listing = pd.Timestamp(info.get('listing_date', start)).normalize()
    first_required, last_required = max(pd.Timestamp(start), listing), pd.Timestamp(end)
    try:
        actions = reviewed_actions(symbol, review)
    except (InputError, ValueError, TypeError, KeyError) as error:
        actions = pd.DataFrame(columns=ACTION_COLUMNS)
        problems.append('action review: ' + str(error))
    coverage_start = pd.Timestamp(info.get('coverage_start', None))
    coverage_end = pd.Timestamp(info.get('coverage_end', None))
    if (pd.isna(coverage_start) or pd.isna(coverage_end) or
            coverage_start > first_required or coverage_end < last_required):
        problems.append('corporate action review coverage is insufficient')
    if raw.empty or signal.empty:
        problems.append('raw or signal prices are empty')
    if not raw.empty and (raw.trade_date < listing).any():
        problems.append('prices precede reviewed listing date')
    raw_dates = set(pd.to_datetime(raw.trade_date).dt.strftime('%Y-%m-%d'))
    signal_dates = set(pd.to_datetime(signal.trade_date).dt.strftime('%Y-%m-%d'))
    check_begin = str(pd.Timestamp(crosscheck_start or start).date())
    if {day for day in raw_dates if day >= check_begin} != {day for day in signal_dates if day >= check_begin}:
        problems.append('raw and signal calendar mismatch')
    missing = []
    if calendar is None:
        problems.append('trading calendar is missing')
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
        if dates.empty or dates.max() < last_required or dates.min() > first_required:
            problems.append('trading calendar does not cover requested start/end; include prior trading session for holiday starts')
        expected = set(dates[(dates >= first_required) & (dates <= last_required)].strftime('%Y-%m-%d'))
        explained = {str(pd.Timestamp(row['date']).date())
                     for row in info.get('nontrading_dates', [])
                     if row.get('verified') is True and public_url(row.get('source_url'))}
        missing = sorted(expected - raw_dates - explained)
        if missing:
            problems.append('unexplained missing trading dates')
    discrepancies = []
    merged = raw[['trade_date', 'close']].merge(signal[['trade_date', 'signal_close']], on='trade_date')
    merged = merged.sort_values('trade_date')
    if (signal.price_kind.eq('identity-qfq-response').any() and not actions.empty and
            (pd.to_datetime(actions.action_date) >= raw.trade_date.min()).any()):
        problems.append('identity qfq response cannot verify a history containing actions')
    for current in merged.to_dict('records'):
        future = actions[pd.to_datetime(actions.action_date) > current['trade_date']]
        splits = future[future.action_type == 'split']
        multiplier = float(splits.share_multiplier.prod()) if not splits.empty else 1.
        deduction = 0.
        for dividend in future[future.action_type == 'cash_dividend'].to_dict('records'):
            after_dividend = splits[pd.to_datetime(splits.action_date) > dividend['action_date']]
            unit_scale = float(after_dividend.share_multiplier.prod()) if not after_dividend.empty else 1.
            deduction += dividend['cash_per_share'] / unit_scale
        # 腾讯 qfq 是未来现金的加减与份额折算，不是现金再投资总收益。
        expected = current['close'] / multiplier - deduction
        if abs(expected - current['signal_close']) > .002 + .001 / multiplier:
            discrepancies.append(str(current['trade_date'].date()))
    if discrepancies:
        problems.append('unexplained raw/signal adjustment discrepancies')
    return {'symbol': symbol, 'confirmation_ready': not problems,
            'blocking_reasons': sorted(set(problems)), 'raw_rows': len(raw),
            'signal_rows': len(signal), 'raw_first': min(raw_dates) if raw_dates else None,
            'raw_last': max(raw_dates) if raw_dates else None,
            'missing_calendar_dates': missing, 'adjustment_discrepancy_dates': discrepancies,
            'independent_price_crosscheck_start': check_begin,
            'reviewed_action_count': len(actions),
            'volume_multiplier': 100., 'amount_available': False}


def assert_confirmation_ready(audit):
    if audit.get('confirmation_ready') is not True:
        raise InputError('H2 inputs are not approved for a confirmation experiment')


def merge_review(base, overlay):
    merged = {**base, **overlay}
    for field, keys in [('events', ('action_type', 'action_date')), ('nontrading_dates', ('date',))]:
        records = {tuple(row.get(key) for key in keys): row for row in base.get(field, [])}
        records.update({tuple(row.get(key) for key in keys): row for row in overlay.get(field, [])})
        merged[field] = list(records.values())
    return merged


def collect_inputs(output=DEFAULT_OUTPUT, start='2014-01-02', end=None, *,
                   review=None, calendar=None, transport=http_get, crosscheck_start=None,
                   use_sina_history=False):
    if end is None or pd.Timestamp(start) > pd.Timestamp(end):
        raise InputError('explicit valid start/end are required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    review = review or {}
    prior_audit = json.loads((output / 'audit.json').read_text()) if (output / 'audit.json').is_file() else {}
    prior_errors = {row['symbol']: row.get('download_errors', []) + row.get('warmup_source_limitations', [])
                    for row in prior_audit.get('assets', [])}
    sina_history = collect_sina_history(output, end=end, transport=transport) if use_sina_history else {}
    assets, review_candidates, effective_reviews = [], {}, {}
    for symbol in DATA_SYMBOLS:
        directory = output / symbol
        directory.mkdir(exist_ok=True)
        errors, frames, no_quote_evidence = [], {}, []
        hint = review.get(symbol, {}).get('listing_date', COLLECTION_START_HINTS[symbol])
        query_start = max(pd.Timestamp(start), pd.Timestamp(hint),
                          pd.Timestamp(crosscheck_start or start) if sina_history else pd.Timestamp(start))
        for mode in ('raw', 'qfq'):
            pieces = []
            for year in range(query_start.year, pd.Timestamp(end).year + 1):
                begin = max(query_start, pd.Timestamp(year, 1, 1)).strftime('%Y-%m-%d')
                finish = min(pd.Timestamp(end), pd.Timestamp(year, 12, 31)).strftime('%Y-%m-%d')
                url = tencent_url(symbol, begin, finish, mode)
                try:
                    body = cached_covering_interval(output / 'raw', symbol, mode, begin, finish, calendar)
                    if body is None:
                        body = cached_get(output / 'raw', url, transport)
                    part = parse_tencent(body, symbol, mode, allow_identity=True)
                    part = part[(part.trade_date >= pd.Timestamp(begin)) &
                                (part.trade_date <= pd.Timestamp(finish))]
                    if part.empty:
                        raise InputError('requested interval has no quotes')
                    pieces.append(part)
                except Exception as error:
                    errors.append({'scope': mode, 'start': begin, 'end': finish,
                                   'error': type(error).__name__ + ': ' + str(error)})
            if pieces:
                frame = pd.concat(pieces, ignore_index=True).sort_values('trade_date')
                if frame.trade_date.duplicated().any():
                    raise InputError('overlapping annual data chunks')
                frames[mode] = frame
        if symbol in sina_history:
            prefix = sina_history[symbol]
            prefix = prefix[(prefix.trade_date >= max(pd.Timestamp(start), pd.Timestamp(hint))) &
                            (prefix.trade_date < pd.Timestamp(crosscheck_start or start))]
            if calendar is not None and crosscheck_start is not None:
                try:
                    prefix, no_quote_evidence = supplement_warmup(prefix, symbol, calendar,
                        max(pd.Timestamp(start), pd.Timestamp(hint)), pd.Timestamp(crosscheck_start), output, transport)
                except Exception as error:
                    errors.append({'scope': 'warmup-crosscheck', 'error': type(error).__name__ + ': ' + str(error)})
            if 'raw' in frames:
                frames['raw']['price_source'] = 'tencent'
                frames['raw'] = pd.concat([prefix, frames['raw']], ignore_index=True).sort_values('trade_date')
            elif not prefix.empty:
                frames['raw'] = prefix
        for mode, frame in frames.items():
            frame.to_csv(directory / ('raw-bars.csv' if mode == 'raw' else 'qfq-check.csv'), index=False)
        candidates, sina_actions = None, None
        try:
            url = 'https://fundf10.eastmoney.com/fhsp_' + symbol[2:] + '.html'
            candidates = parse_action_candidates(cached_get(output / 'raw', url, transport), symbol)
            candidates['source_url'] = url
            (directory / 'action-candidates.json').write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + '\n')
        except Exception as error:
            errors.append({'scope': 'action-candidates', 'error': type(error).__name__ + ': ' + str(error)})
        try:
            url = 'https://finance.sina.com.cn/realstock/company/' + symbol.lower() + '/hfq.js'
            sina_actions = parse_sina_actions(cached_get(output / 'raw', url, transport), symbol)
            sina_actions['source_url'] = url
            (directory / 'sina-action-candidates.json').write_text(json.dumps(sina_actions, ensure_ascii=False, indent=2) + '\n')
        except Exception as error:
            errors.append({'scope': 'sina-actions', 'error': type(error).__name__ + ': ' + str(error)})
        proposed = {'listing_date': hint, 'listing_verified': False,
                    'volume_unit_verified': False, 'coverage_start': start, 'coverage_end': end}
        if symbol in sina_history and calendar is not None and 'raw' in frames:
            dates = pd.DatetimeIndex(pd.to_datetime(calendar))
            wanted = set(dates[(dates >= query_start) & (dates <= pd.Timestamp(end))])
            absent = wanted - set(frames['raw'].trade_date) - set(sina_history[symbol].trade_date)
            sina_url = 'https://finance.sina.com.cn/realstock/company/' + symbol.lower() + '/hisdata_klc2/klc_kl.js'
            for day in sorted(absent):
                year = day.year
                tencent = tencent_url(symbol, '2014-01-02' if year == 2014 else f'{year}-01-01', f'{year}-12-31', 'raw')
                no_quote_evidence.append({'date': str(day.date()), 'verified': True, 'evidence_grade': 'C',
                    'classification': 'two-provider-no-quote-not-official-suspension',
                    'source_url': sina_url, 'source_urls': [sina_url, tencent],
                    'order_policy': 'reject', 'valuation_policy': 'carry-mark-unless-documented-action'})
        proposed['nontrading_dates'] = no_quote_evidence
        if candidates is not None and sina_actions is not None:
            proposed.update(crosscheck_actions(symbol, candidates, sina_actions))
        review_candidates[symbol] = proposed
        effective_review = {symbol: merge_review(proposed, review.get(symbol, {}))}
        effective_reviews[symbol] = effective_review[symbol]
        try:
            actions = reviewed_actions(symbol, effective_review)
            actions.to_csv(directory / 'actions.csv', index=False)
            if 'raw' in frames:
                total_return_signal(frames['raw'], actions).to_csv(directory / 'signal-bars.csv', index=False)
        except (InputError, ValueError, TypeError, KeyError) as error:
            errors.append({'scope': 'reviewed-actions', 'error': str(error)})
        if 'raw' in frames and 'qfq' in frames:
            result = audit_asset(symbol, frames['raw'], frames['qfq'], effective_review,
                                 start=start, end=end, calendar=calendar, crosscheck_start=crosscheck_start)
        else:
            result = {'symbol': symbol, 'confirmation_ready': False,
                      'blocking_reasons': ['raw and signal downloads are required'],
                      'raw_rows': len(frames.get('raw', [])), 'signal_rows': len(frames.get('qfq', []))}
        result['download_errors'] = errors
        result['warmup_source_limitations'] = [row for row in prior_errors.get(symbol, [])
            if row.get('end') and row['end'] < str(crosscheck_start or start)] if sina_history else []
        result['confirmation_ready'] = result['confirmation_ready'] and not errors
        assets.append(result)
        print(json.dumps({'symbol': symbol, 'raw_rows': result.get('raw_rows', 0),
                          'cash_crosscheck': proposed.get('cash_crosscheck_match', False),
                          'confirmation_ready': result['confirmation_ready'],
                          'errors': len(errors)}), flush=True)
    audit = {'schema_version': 1, 'study_id': 'personal-active-quant', 'hypothesis': 'H2',
             'created_utc': datetime.now(timezone.utc).isoformat(), 'start': start, 'end': end,
             'confirmation_ready': all(asset['confirmation_ready'] for asset in assets),
             'frozen_pool': list(H2_POOL), 'benchmark_only_extra_symbols': ['SH511010'],
             'assets': assets,
             'execution_contract': 'raw OHLC and unadjusted fund shares; actions explicit; qfq signal-only',
             'warmup_contract': {'independent_price_crosscheck_start': crosscheck_start or start,
                 'pre_crosscheck_raw_sources': ['sina', 'eastmoney-gap-supplement'] if sina_history else [],
                 'no_synthetic_quotes': True},
             'qdii_scope': 'price-based historical comparison only; no timestamped NAV/IOPV, premium, PCF or FX feed verified; no deployment approval',
             'investment_returns_computed': False}
    (output / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    (output / 'review-candidates.json').write_text(json.dumps(review_candidates, ensure_ascii=False, indent=2) + '\n')
    (output / 'effective-review.json').write_text(json.dumps(effective_reviews, ensure_ascii=False, indent=2) + '\n')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--start', default='2014-01-02')
    parser.add_argument('--end', required=True)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--calendar', type=Path, help='交易日CSV（trade_date列）或日期文本')
    parser.add_argument('--sina-history', action='store_true')
    parser.add_argument('--crosscheck-start', help='仅限明确批准的单源预热；评价区间必须完整独立核验')
    args = parser.parse_args()
    review = json.loads(args.review.read_text()) if args.review else {}
    calendar = None
    if args.calendar:
        if args.calendar.suffix.lower() == '.csv':
            calendar = pd.read_csv(args.calendar)['trade_date'].tolist()
        else:
            calendar = args.calendar.read_text().splitlines()
    result = collect_inputs(args.output, args.start, args.end, review=review, calendar=calendar,
                            crosscheck_start=args.crosscheck_start, use_sina_history=args.sina_history)
    print(json.dumps({'confirmation_ready': result['confirmation_ready'],
                      'asset_count': len(result['assets']), 'investment_returns_computed': False}))


if __name__ == '__main__':
    main()
