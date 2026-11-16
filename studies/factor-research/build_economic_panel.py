"""离线物化四个经济因子的完整请求网格；不读取标签或计算IC/收益。

复用已独立验收的income快照与旧两表响应，保留原行、冲突、时点与缺采来源。
请求成功、因果组件可用和完整历史认证分别记录；不认证旧超范围CF查询完整。
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from quant_research.factors.economic import (
    FIELDS as ECONOMIC_FIELDS, FACTOR_INPUTS, build_economic_snapshots, compute_economic_factors)
from quant_research.factors.financial import _symbol
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
IDENTITY = ('ts_code', 'ann_date', 'f_ann_date', 'end_date', 'report_type', 'comp_type', 'update_flag')
FIELDS = {'balancesheet': IDENTITY + ('total_assets',),
          'cashflow': IDENTITY + ('n_cashflow_act', 'net_profit')}
TYPES = ('1', '4', '5')
SOURCE_FILES = ('studies/factor-research/build_economic_panel.py',
                'src/quant_research/factors/economic.py', 'src/quant_research/factors/financial.py',
                'src/quant_research/factors/features.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def request_id(public):
    # Match the original collector's request identities, not a new JSON encoding.
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def ts_code(symbol):
    symbol = _symbol(symbol)
    return symbol[2:] + '.' + symbol[:2]


def inside(base, relative):
    result = (Path(base) / relative).resolve()
    if not result.is_relative_to(Path(base).resolve()):
        raise ValueError('artifact path escapes declared input')
    return result


def load_initial(directory, acceptance, *, expected_run_signature):
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    accepted = json.loads(Path(acceptance).read_text())
    if not accepted.get('passed') or accepted.get('summary_sha256') != file_hash(directory / 'summary.json'):
        raise ValueError('income acceptance or summary hash mismatch')
    if (accepted.get('run_signature') != expected_run_signature
            or summary.get('run_signature') != expected_run_signature):
        raise ValueError('income run signature mismatch')
    partitions = summary.get('partitions', [])
    symbols = [_symbol(p['symbol']) for p in partitions]
    if (len(symbols) != len(set(symbols)) or len(symbols) != summary['requested_symbols']
            or accepted['scope']['requested_symbols'] != len(symbols)
            or accepted['scope']['observations'] != summary['observations']
            or summary['context_rows'] != len(symbols) * summary['observations']):
        raise ValueError('accepted income grid metadata mismatch')
    return summary


def read_initial_partition(directory, partition, observations):
    frames = {}
    for name in ('financial', 'context'):
        artifact = partition['artifacts'][name]
        path = inside(directory, artifact['path'])
        if file_hash(path) != artifact['sha256']:
            raise ValueError('accepted income partition hash mismatch')
        frames[name] = pd.read_parquet(path)
        if len(frames[name]) != artifact['rows'] or file_hash(path) != artifact['sha256']:
            raise ValueError('income partition row/hash changed while reading')
    days = pd.DatetimeIndex(frames['financial'].observation_date)
    symbol = _symbol(partition['symbol'])
    if (days.has_duplicates or days.hasnans or not days.is_monotonic_increasing
            or not days.equals(days.normalize())
            or not frames['financial'].symbol.eq(symbol).all()
            or not frames['context'].symbol.eq(symbol).all()
            or not pd.DatetimeIndex(frames['context'].forecast_date).equals(days)
            or observations is not None and not days.equals(observations)):
        raise ValueError('accepted income/context grid mismatch')
    frames['financial']['source_ref'] = 'accepted-initial-income/' + partition['artifacts']['financial']['sha256']
    return frames['financial'], frames['context'], days


def project_response(response, public, key):
    """保留每个实体原行与独立序号，不去重同值版本或隐藏冲突。"""
    api, params = public['api_name'], public['params']
    if request_id(public) != key or api not in FIELDS:
        raise ValueError('collection request identity mismatch')
    if any(response.get(k) != public[k] for k in ('api_name', 'params', 'fields')):
        raise ValueError('collection response identity mismatch')
    names, items = response.get('response_fields'), response.get('items')
    if (not isinstance(names, list) or len(set(names)) != len(names)
            or not isinstance(items, list)
            or items and set(names) != set(FIELDS[api])
            or any(not isinstance(row, list) or len(row) != len(names) for row in items)):
        raise ValueError('collection response schema mismatch')
    result = []
    for number, values in enumerate(items):
        row = dict(zip(names, values))
        try:
            if (row['ts_code'] != params['ts_code']
                    or Decimal(str(row['report_type'])) != Decimal(params['report_type'])):
                raise ValueError('collection row identity mismatch')
        except (KeyError, InvalidOperation) as error:
            raise ValueError('collection row identity mismatch') from error
        row.update(source_record_id=key + ':' + str(number),
                   source_ref='cached-tushare-compatible/' + api + '/' + key)
        result.append(row)
    return result


def load_collection(directory, symbols):
    directory = Path(directory)
    windows = json.loads((directory / 'request-windows.json').read_text())
    requested = set(symbols)
    rows = {s: {api: [] for api in FIELDS} for s in symbols}
    coverage = {api + ':' + kind: Counter() for api in FIELDS for kind in TYPES}
    seen, statuses, inventory = set(), defaultdict(dict), []
    nonconforming = 0
    for node in windows:
        public = node['public']; api, params = public['api_name'], public['params']
        symbol, kind, key = _symbol(params['ts_code']), params['report_type'], node['request_id']
        if (symbol not in requested or api not in FIELDS or kind not in TYPES
                or key != request_id(public) or public['fields'] != ','.join(FIELDS[api])
                or (symbol, api, kind) in seen or node.get('parent') is not None or node.get('children')):
            raise ValueError('collection graph differs from bounded six-root scope')
        seen.add((symbol, api, kind))
        path = directory / 'cache' / (key + '.json')
        status = 'unattempted'
        if node.get('response_sha256'):
            if not path.is_file() or file_hash(path) != node['response_sha256']:
                raise ValueError('collection response hash mismatch')
            response = json.loads(path.read_text())
            status = response['status']
            if status != node.get('status') or file_hash(path) != node['response_sha256']:
                raise ValueError('collection status/hash changed while reading')
            inventory.append((key, node['response_sha256']))
            if status in {'success', 'empty'}:
                if node['state'] != 'complete':
                    raise ValueError('successful response lacks completed request node')
                projected = project_response(response, public, key)
                if (status == 'empty') != (len(projected) == 0):
                    raise ValueError('collection empty/success status disagrees with rows')
                rows[symbol][api].extend(projected)
                coverage[api + ':' + kind]['returned_rows'] += len(projected)
                if api == 'cashflow':
                    span = pd.Timestamp(params['end_date']) - pd.Timestamp(params['start_date'])
                    nonconforming += span > pd.Timedelta(days=370)
        elif path.exists() or node['state'] != 'queued':
            raise ValueError('unbound collection response or unresolved graph state')
        statuses[symbol][api + ':' + kind] = status
        coverage[api + ':' + kind][status] += 1
    if len(seen) != len(symbols) * 6:
        raise ValueError('collection request grid lost a symbol/table/type')
    complete = [s for s in symbols if all(v in {'success', 'empty'} for v in statuses[s].values())]
    uncollected = [s for s in symbols if not any(v in {'success', 'empty'} for v in statuses[s].values())]
    return dict(rows=rows, statuses=dict(statuses), inventory_sha256=digest(sorted(inventory)),
        windows_sha256=file_hash(directory / 'request-windows.json'),
        coverage=dict(by_api_report_type={k: dict(v) for k, v in coverage.items()},
            complete_six_request_symbols=len(complete), uncollected_symbols=len(uncollected),
            complete_six_by_exchange=dict(Counter(s[:2] for s in complete)),
            uncollected_by_exchange=dict(Counter(s[:2] for s in uncollected)),
            legacy_cashflow_range_nonconforming_responses=int(nonconforming),
            response_inventory_sha256=digest(sorted(inventory)),
            complete_financial_versions_certified=False))


def build_symbol(symbol, observations, rows, income, context, correction_notices):
    observations = pd.DatetimeIndex(observations)
    if (len(income) != len(observations) or len(context) != len(observations)
            or not pd.DatetimeIndex(income.observation_date).equals(observations)
            or not pd.DatetimeIndex(context.forecast_date).equals(observations)
            or not income.symbol.eq(symbol).all() or not context.symbol.eq(symbol).all()):
        raise ValueError('economic income/context grid mismatch')
    snapshots = build_economic_snapshots(rows['balancesheet'], rows['cashflow'], observations,
        [symbol], income_snapshots=income, correction_notices=correction_notices)
    inputs = snapshots.for_symbol(symbol)
    features = compute_economic_factors(snapshots, symbol).to_long_frame()
    ordinary = context.set_index('forecast_date').ordinary_a_share
    unsupported = ~features.forecast_date.map(ordinary).astype(bool)
    features.loc[unsupported, 'value'] = np.nan
    features.loc[unsupported, 'status'] = 'unsupported_instrument_units'
    features.loc[unsupported, 'available_at'] = pd.NaT
    if (len(inputs) != len(observations) or len(features) != len(observations) * 4
            or features.duplicated(['symbol', 'forecast_date', 'factor_id']).any()
            or not set(features.factor_id) == set(FACTOR_INPUTS)):
        raise ValueError('economic output grid lost requested cells')
    ok = features.status.eq('ok')
    if (not np.isfinite(features.loc[ok, 'value']).all()
            or features.loc[~ok, 'value'].notna().any()
            or (pd.to_datetime(features.loc[ok, 'available_at'], utc=True)
                > pd.to_datetime(features.loc[ok, 'decision_at'], utc=True)).any()):
        raise ValueError('economic output availability/value contract failed')
    lineage = snapshots.lineage.copy()
    for field in ('source_row_ids', 'source_refs', 'correction_sources'):
        lineage[field] = lineage[field].map(lambda v: json.dumps(v, ensure_ascii=False))
    raw = {api: pd.DataFrame(rows[api], columns=FIELDS[api] + ('source_record_id', 'source_ref'))
           for api in FIELDS}
    return dict(inputs=inputs, factors=features, lineage=lineage,
        periods=snapshots.periods.reset_index(),
        context=context[['symbol', 'forecast_date', 'ordinary_a_share', 'historical_member',
                         'cohort_eligible', 'instrument_scope']].copy(),
        raw_balancesheet=raw['balancesheet'], raw_cashflow=raw['cashflow'], audit=snapshots.audit)


def write_partition(output, symbol, panel):
    base = Path(output) / 'partitions' / ('symbol=' + symbol)
    base.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, frame in panel.items():
        if name == 'audit':
            continue
        path = base / (name.replace('_', '-') + '.parquet')
        temporary = path.with_suffix('.parquet.tmp')
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
        artifacts[name] = dict(path=str(path.relative_to(output)), sha256=file_hash(path), rows=len(frame))
    write_json(base / 'source-audit.json', panel['audit'])
    return dict(symbol=symbol, artifacts=artifacts)


def materialize(initial, collection, output, *, acceptance, expected_run_signature,
                correction_notices, contract_files=()):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('existing economic evidence must not be silently overwritten')
    accepted = load_initial(initial, acceptance, expected_run_signature=expected_run_signature)
    symbols = [p['symbol'] for p in accepted['partitions']]
    source = load_collection(collection, symbols)
    versions = dict(source_sha256={p: file_hash(ROOT / p) for p in SOURCE_FILES},
        initial_summary_sha256=file_hash(Path(initial) / 'summary.json'),
        initial_acceptance_sha256=file_hash(acceptance), initial_run_signature=expected_run_signature,
        collection_windows_sha256=source['windows_sha256'],
        collection_response_inventory_sha256=source['inventory_sha256'],
        correction_notices_sha256=digest(correction_notices),
        contracts={str(Path(p).relative_to(ROOT)): file_hash(p) for p in contract_files})
    signature = digest(versions)
    output.mkdir(parents=True, exist_ok=True)
    started = now(); observations = None; partitions = []
    factor_status = defaultdict(Counter); field_status = defaultdict(Counter)
    strata = defaultdict(lambda: defaultdict(Counter)); totals = Counter()
    write_json(output / 'input-binding.json', dict(run_signature=signature, versions=versions))
    try:
        for number, partition in enumerate(accepted['partitions'], 1):
            symbol = partition['symbol']
            income, context, days = read_initial_partition(initial, partition, observations)
            if observations is None:
                observations = days
                if len(days) != accepted['observations']:
                    raise ValueError('economic observation count differs from accepted input')
            panel = build_symbol(symbol, days, source['rows'][symbol], income, context, correction_notices)
            partitions.append(write_partition(output, symbol, panel))
            for field in ECONOMIC_FIELDS:
                field_status[field].update(panel['inputs'][field + '__status'])
            for factor, group in panel['factors'].groupby('factor_id'):
                factor_status[factor].update(group.status)
            member = context.set_index('forecast_date').cohort_eligible
            company = source['statuses'][symbol]
            source_group = ('six_requests_observed' if all(v in {'success', 'empty'} for v in company.values())
                            else 'incomplete_or_uncollected_requests')
            for factor, group in panel['factors'].groupby('factor_id'):
                strata[source_group][factor].update(group.status)
                strata['historical_ordinary_members'][factor].update(
                    group.loc[group.forecast_date.map(member).astype(bool), 'status'])
                strata['exchange_' + symbol[:2]][factor].update(group.status)
            totals.update(input_rows=len(panel['inputs']), factor_rows=len(panel['factors']),
                lineage_rows=len(panel['lineage']), historical_member_rows=int(context.historical_member.sum()),
                historical_ordinary_rows=int(context.cohort_eligible.sum()),
                unsupported_instrument_rows=int((~context.ordinary_a_share).sum()))
            if number % 25 == 0 or number == len(symbols):
                write_json(output / 'progress.json', dict(status='materializing-inputs', pid=os.getpid(),
                    updated_at_utc=now(), started_at_utc=started, completed_symbols=number,
                    requested_symbols=len(symbols), run_signature=signature, computed_ic=False,
                    computed_strategy_returns=False))
                print(json.dumps(dict(completed_symbols=number, requested_symbols=len(symbols))), flush=True)
        check = load_collection(collection, symbols)
        if (check['inventory_sha256'] != source['inventory_sha256']
                or check['windows_sha256'] != source['windows_sha256']
                or any(file_hash(ROOT / p) != h for p, h in versions['source_sha256'].items())
                or file_hash(Path(initial) / 'summary.json') != versions['initial_summary_sha256']):
            raise ValueError('economic input/source binding changed while materializing')
        if totals['input_rows'] != len(symbols) * accepted['observations']:
            raise ValueError('economic global grid incomplete')
        result = dict(schema_version=1, status='complete-request-grid-partial-source-input-diagnostic',
            run_signature=signature, started_at_utc=started, finished_at_utc=now(),
            requested_symbols=len(symbols), observations=len(observations), **totals,
            observation_grid=accepted['observation_grid'], versions=versions,
            request_coverage=source['coverage'],
            input_field_status_counts={k: dict(v) for k, v in field_status.items()},
            factor_status_counts={k: dict(v) for k, v in factor_status.items()},
            stratified_factor_status_counts={s: {k: dict(v) for k, v in x.items()} for s, x in strata.items()},
            partitions=partitions, full_financial_history_certified=False, statistics_released=False,
            computed_ic=False, computed_models=False, computed_strategy_returns=False,
            source=dict(kind='local-reference', files=list(SOURCE_FILES)),
            limitations=[
                'Full requested grid is preserved; uncollected securities are acquisition gaps, not random missing economics.',
                'Legacy cashflow requests exceeded newly supplied range guard; actual rows retained as observed evidence only.',
                'Successful or empty responses do not certify complete periods or issuer disclosure vintages.',
                'Income known-disclosure/status metadata and explicit asset-correction barriers remain active.',
                'This is a partial-source input diagnostic, with no released IC, model or strategy statistics.'])
        write_json(output / 'summary.json', result)
        write_json(output / 'progress.json', dict(status=result['status'], pid=os.getpid(),
            completed_symbols=len(symbols), requested_symbols=len(symbols), run_signature=signature,
            updated_at_utc=now(), computed_ic=False, computed_strategy_returns=False))
        return result
    except BaseException as error:
        write_json(output / 'progress.json', dict(status='failed-input-materialization', pid=os.getpid(),
            completed_symbols=len(partitions), requested_symbols=len(symbols), run_signature=signature,
            exception_type=type(error).__name__, updated_at_utc=now(), computed_ic=False,
            computed_strategy_returns=False))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--collection', type=Path, default=data_path('quant-research/experiments/factor-research/next-economic-collection'))
    parser.add_argument('--output', type=Path, default=data_path('quant-research/experiments/factor-research/economic-panel'))
    parser.add_argument('--public-summary', type=Path, default=HERE / 'inputs/economic-panel-coverage.json')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
        raise ValueError('raw input diagnostics must stay in private research experiments')
    plan = json.loads((HERE / 'next-economic-collection-plan.json').read_text())
    notices = json.loads((HERE / 'inputs/economic-correction-notices.json').read_text())['notices']
    contracts = [HERE / p for p in ('economic-input-contract.json', 'next-economic-collection-plan.json',
                                   'inputs/economic-correction-notices.json')]
    result = materialize(args.initial, args.collection, args.output,
        acceptance=HERE / 'inputs/initial-panel-acceptance.json',
        expected_run_signature=plan['accepted_initial_model_input_signature'],
        correction_notices=notices, contract_files=contracts)
    public = {k: v for k, v in result.items() if k != 'partitions'}
    write_json(args.public_summary, public)
    print(json.dumps({k: result[k] for k in ('status', 'requested_symbols', 'observations',
        'input_rows', 'factor_rows', 'statistics_released')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
