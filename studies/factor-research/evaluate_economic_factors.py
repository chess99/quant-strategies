"""固定568前缀的经济输入开发诊断；默认只显示计划，冻结后才可执行。

真实目标只读取2018—2020观察的20日格，先构造全部X/common20，再读取
严格成熟于2021-01-01上海零时的Y。只保存20格诊断，60格ledger的q暂空。
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from quant_research.factors.diagnostics import diagnose_frame, summarize_ic
from quant_research.factors.economic_diagnostics import OLD_FACTORS, conditional_rank_ic
from quant_research.paths import data_path
from quant_research.result_export import input_summary, local_code_source, prepare_result_directory

HERE = Path(__file__).resolve().parent
PRIORS = {'asset_growth_yoy': 'negative', 'gross_profit_to_assets': 'positive',
          'cashflow_yield_ttm': 'positive', 'accruals_to_assets': 'negative'}
KEYS = ['forecast_date', 'symbol']
LABEL_FIELDS = {'gross_return', 'label_start', 'label_end', 'matured', 'horizon'}
SOURCE_FILES = ('studies/factor-research/evaluate_economic_factors.py',
                'src/quant_research/factors/economic_diagnostics.py',
                'src/quant_research/factors/diagnostics.py', 'src/quant_research/result_export.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def plain(value):
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)): return [plain(v) for v in value]
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, pd.Timestamp): return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')


def validate_plan(plan):
    expected = {(f, s, c) for f in PRIORS for c in ('own', 'common20')
                for s in ('raw', 'industry-size-adjusted')}
    expected |= {(f, 'old16-industry-size-conditional', 'common20') for f in PRIORS}
    actual = [(r['factor_id'], r['style'], r['cohort']) for r in plan['trials']]
    timing, stats = plan['timing'], plan['statistics']
    if (plan['experiment_id'] != 'economic-four-fixed-prefix-development'
            or {r['id']: r['direction'] for r in plan['factors']} != PRIORS
            or tuple(plan['old_control_factor_ids']) != OLD_FACTORS
            or len(actual) != 20 or set(actual) != expected
            or any(r['horizon_sessions'] != 20 for r in plan['trials'])
            or any(r['key'] != r['factor_id'] + '__h20__' + r['style'] + '__' + r['cohort'] for r in plan['trials'])
            or len({r['key'] for r in plan['trials']}) != 20):
        raise ValueError('economic fixed factor/trial grid changed')
    if (timing['forecast_start'] != '2018-01-02' or timing['forecast_end'] != '2020-12-31'
            or timing['horizon_sessions'] != 20 or timing['observation_stride_sessions'] != 20
            or timing['label_end_strictly_before'] != '2021-01-01T00:00:00+08:00'
            or plan['scope']['symbols'] != 568 or plan['scope']['capital_is_discovery_filter'] is not False
            or plan['scope']['deployment'] is not False):
        raise ValueError('economic prefix time/universe changed')
    if (stats['minimum_pairs'] != 50 or stats['minimum_residual_df'] != 20
            or stats['primary_block_observations'] != 3 or stats['sensitivity_block_observations'] != 6
            or stats['bootstrap_replications'] != 2000 or stats['seed'] != 20261116
            or plan['multiplicity']['total_primary_hypotheses'] != 60
            or plan['multiplicity']['current_by_q'] is not None
            or plan['multiplicity']['pending_p_values_imputed'] is not False):
        raise ValueError('economic inference/ledger definition changed')
    if ([r['id'] for r in plan['stages']] != ['prefix-training-development',
            'full-training-development', 'full-outer-retrospective']
            or plan['active_stage'] != 'prefix-training-development'
            or any(v is not False for v in plan['release'].values())):
        raise ValueError('economic release gate or model scope changed')


def trial_ledger(plan):
    return [dict(trial_id=stage['id'] + '__' + trial['key'], stage=stage['id'], **trial,
                 execution_status='not-run', p_value=None, by_q=None)
            for stage in plan['stages'] for trial in plan['trials']]


def load_frozen_plan(path):
    plan = json.loads(Path(path).read_text()); validate_plan(plan)
    if plan['status'] != 'frozen-before-prefix-statistics':
        raise ValueError('economic proposal must be reviewed and frozen before real targets are read')
    if set(plan['frozen_algorithm_sources']) != set(SOURCE_FILES):
        raise ValueError('economic source freeze is incomplete')
    for name, expected in plan['frozen_algorithm_sources'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('economic frozen algorithm source changed')
    acceptance_path = ROOT / plan['acceptance']['path']
    if sha(acceptance_path) != plan['acceptance']['sha256']:
        raise ValueError('economic prefix acceptance changed')
    if sha(ROOT / plan['catalog']['path']) != plan['catalog']['sha256']:
        raise ValueError('original catalogue changed')
    return plan, json.loads(acceptance_path.read_text())


def true(series):
    return series.map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value))


def prepare_predictors(old_features, new_features, context, plan):
    """完整X/common20先形成；此函数拒绝任何未来标签列。"""
    old, new, context = old_features.copy(), new_features.copy(), context.copy()
    if any(LABEL_FIELDS.intersection(f) for f in (old, new, context)):
        raise ValueError('predictor construction cannot receive label columns')
    if context.duplicated(KEYS).any(): raise ValueError('duplicate predictor context')
    index = pd.MultiIndex.from_frame(context[KEYS]).sort_values()
    for frame, names in ((old, OLD_FACTORS), (new, tuple(PRIORS))):
        if frame.duplicated(KEYS + ['factor_id']).any(): raise ValueError('duplicate feature grid cell')
        if (set(frame.factor_id) != set(names) or len(frame) != len(index) * len(names)
                or not pd.MultiIndex.from_frame(frame[KEYS]).isin(index).all()
                or not frame.groupby(KEYS).size().eq(len(names)).all()):
            raise ValueError('predictor grid missing declared factor cells')
        expected = pd.DatetimeIndex(frame.forecast_date).tz_localize('Asia/Shanghai') + pd.Timedelta(days=1)
        actual = pd.to_datetime(frame.decision_at, utc=True)
        if not np.array_equal(pd.DatetimeIndex(actual).as_unit('ns').asi8,
                              expected.tz_convert('UTC').as_unit('ns').asi8):
            raise ValueError('predictor decision differs from fixed batch')
        numeric = pd.to_numeric(frame.value, errors='coerce')
        known = pd.to_datetime(frame.available_at, utc=True)
        supplied = true(frame.feature_eligible) if 'feature_eligible' in frame else True
        visible = frame.feature_status.eq('ok') & supplied & np.isfinite(numeric) & known.notna() & known.le(actual)
        frame['feature_eligible'] = visible
        frame['_visible_value'] = numeric.where(visible)
    all_features = pd.concat([old, new], ignore_index=True)
    wide = all_features.pivot(index=KEYS, columns='factor_id', values='_visible_value').reindex(index)
    wide = wide.reindex(columns=list(OLD_FACTORS) + list(PRIORS)); wide.columns.name = None
    base = true(context.set_index(KEYS).reindex(index).cohort_eligible)
    common = base & wide.notna().all(axis=1)
    context['common20'] = pd.MultiIndex.from_frame(context[KEYS]).map(common).to_numpy(bool)
    return dict(features=new.drop(columns='_visible_value'), wide=wide, context=context,
                dates=pd.DatetimeIndex(sorted(context.forecast_date.unique())))


def mature_prefix_labels(labels, plan):
    timing = plan['timing']
    # Date/horizon metadata are selected before accessing any target values.
    result = labels.loc[labels.forecast_date.between(pd.Timestamp(timing['forecast_start']),
        pd.Timestamp(timing['forecast_end'])) & labels.horizon.eq(20)].copy()
    if result.duplicated(KEYS).any(): raise ValueError('duplicate prefix20 target cells')
    ends = pd.to_datetime(result.label_end, utc=True)
    cutoff = pd.Timestamp(timing['label_end_strictly_before'])
    known = ends.notna() & ends.lt(cutoff)
    result.loc[~known, 'gross_return'] = np.nan
    result.loc[ends.ge(cutoff), 'status'] = 'not_matured'
    result.loc[ends.isna() & result.status.eq('ok'), 'status'] = 'missing_label_end'
    result['matured'] = true(result.matured) & known
    result.loc[~(result.status.eq('ok') & result.matured), 'gross_return'] = np.nan
    return result


def complete_dates(daily, dates, factor):
    daily = daily.set_index('forecast_date').reindex(dates).rename_axis('forecast_date').reset_index()
    for field in ('n_requested', 'n_pairs', 'n_adjusted'):
        if field not in daily: daily[field] = 0
        daily[field] = daily[field].fillna(0).astype(int)
    for field in ('status', 'raw_status', 'adjusted_status', 'group_status'):
        if field in daily: daily[field] = daily[field].fillna('empty_cohort')
    daily['factor_id'] = factor
    return daily


def analyze(prepared, labels, plan):
    """纯合成/已授权数据诊断；生产入口另受完整冻结与来源门控制。"""
    labels = mature_prefix_labels(labels, plan)
    context = prepared['context']
    features = prepared['features'].merge(context, on=KEYS, how='left', validate='many_to_one')
    base = true(features.cohort_eligible)
    ledger = trial_ledger(plan); tables, estimates, coverage = [], [], []
    daily_cache = {}
    for trial in plan['trials']:
        factor, style, cohort = trial['factor_id'], trial['style'], trial['cohort']
        selected = base & features.factor_id.eq(factor)
        if cohort == 'common20': selected &= true(features.common20)
        cell = features.loc[selected].merge(labels, on=KEYS, how='left', validate='one_to_one')
        cell['status'] = cell.status.fillna('missing_label_cell')
        cell['matured'] = true(cell.matured)
        identity = plan['active_stage'] + '__' + trial['key']
        if style == 'old16-industry-size-conditional':
            controls = prepared['wide'][list(OLD_FACTORS)].reset_index()
            conditional = cell.merge(controls, on=KEYS, how='left', validate='one_to_one')
            daily = conditional_rank_ic(conditional, factor, min_pairs=50, min_residual_df=20)
            daily = complete_dates(daily, prepared['dates'], factor)
            daily['ic'], daily['analysis_status'] = daily.ic_conditional, daily.status
        else:
            key = (factor, cohort)
            if key not in daily_cache:
                daily_cache[key] = complete_dates(diagnose_frame(cell, factor), prepared['dates'], factor)
            daily = daily_cache[key].copy()
            metric = 'ic_raw' if style == 'raw' else 'ic_adjusted'
            daily['ic'] = daily[metric]
            daily['analysis_status'] = daily.raw_status if style == 'raw' else daily.adjusted_status
        daily['trial_id'], daily['style'], daily['cohort'] = identity, style, cohort
        tables.append(daily)
        coverage.append(dict(trial_id=identity, requested_cells=len(cell),
            visible_features=int(true(cell.feature_eligible).sum()),
            feature_status=cell.feature_status.value_counts(dropna=False).to_dict(),
            label_status=cell.status.value_counts(dropna=False).to_dict(),
            paired_count_by_date=daily[['forecast_date', 'n_pairs']].to_dict('records')))
        for block in (3, 6):
            estimate = summarize_ic(daily.set_index('forecast_date').ic, block=block)
            mean = estimate['mean_ic']
            estimates.append(dict(trial_id=identity, factor_id=factor, style=style, cohort=cohort,
                prior=PRIORS[factor], prior_oriented_mean_ic=None if mean is None else mean * (1 if PRIORS[factor] == 'positive' else -1),
                by_q=None, **estimate))
            if block == 3:
                entry = next(row for row in ledger if row['trial_id'] == identity)
                entry.update(execution_status='executed-inference-defined' if estimate['status'] == 'ok'
                    else 'executed-inference-undefined', p_value=estimate['p_value'])
    return dict(per_date=pd.concat(tables, ignore_index=True), estimates=estimates, coverage=coverage,
        ledger=ledger, requested_predictor_cells=len(context), common20_cells=int(true(context.common20).sum()),
        historical_ordinary_cells=int(true(context.cohort_eligible).sum()),
        multiplicity_status='pending-full-sixty-ledger', computed_models=False,
        computed_strategy_returns=False, full_population_claim=False, capital_decision=False)


def bound_artifact(directory, item):
    path = (Path(directory) / item['path']).resolve()
    if not path.is_relative_to(Path(directory).resolve()) or sha(path) != item['sha256']:
        raise ValueError('accepted input partition path/hash changed')
    return path


def load_predictor_inputs(initial, economic, legacy, plan, acceptance):
    """只读X及来源身份；此阶段不读取任何标签表。"""
    for name, expected in acceptance['source_audits'].items():
        if sha(ROOT / name) != expected: raise ValueError('economic source audit changed')
    universe = acceptance['universe']
    if sha(ROOT / universe['registry_path']) != universe['registry_sha256']:
        raise ValueError('original1403 universe registry changed')
    public = acceptance['economic_input']
    if sha(ROOT / public['public_audit']) != public['public_audit_sha256']:
        raise ValueError('economic public coverage audit changed')
    initial, economic, legacy = Path(initial), Path(economic), Path(legacy)
    for directory, key in ((initial, 'initial_input'), (economic, 'economic_input')):
        if sha(directory / 'summary.json') != acceptance[key]['summary_sha256']:
            raise ValueError('accepted input summary hash changed')
    old_summary = json.loads((initial / 'summary.json').read_text())
    new_summary = json.loads((economic / 'summary.json').read_text())
    if (old_summary['run_signature'] != acceptance['initial_input']['run_signature']
            or new_summary['run_signature'] != public['run_signature']):
        raise ValueError('accepted economic/input run signature changed')
    accepted = acceptance['initial_input']
    if sha(ROOT / accepted['acceptance_path']) != accepted['acceptance_sha256']:
        raise ValueError('original income/label acceptance changed')
    old_scope = acceptance['legacy_collection']
    if sha(legacy / 'request-windows.json') != old_scope['request_windows_sha256']:
        raise ValueError('original economic request graph changed')
    nodes = json.loads((legacy / 'request-windows.json').read_text())
    grouped, inventory = {}, []
    for node in nodes:
        grouped.setdefault(node['public']['params']['ts_code'], []).append(node)
        if node.get('response_sha256'):
            if sha(legacy / 'cache' / (node['request_id'] + '.json')) != node['response_sha256']:
                raise ValueError('original economic response changed')
            inventory.append((node['request_id'], node['response_sha256']))
    prefix = sorted(s for s, rows in grouped.items() if len(rows) == 6
        and all(n['state'] == 'complete' and n.get('status') in {'success', 'empty'} for n in rows))
    if (len(nodes) != 8418 or len(prefix) != 568
            or digest(prefix) != old_scope['complete_symbols_sha256']
            or digest(sorted(inventory)) != old_scope['response_inventory_sha256']):
        raise ValueError('fixed568 prefix/source binding changed')
    symbols = [s[-2:] + s[:6] for s in prefix]
    old_parts = {p['symbol']: p for p in old_summary['partitions']}
    new_parts = {p['symbol']: p for p in new_summary['partitions']}
    filters = [('forecast_date', '>=', pd.Timestamp('2018-01-02')),
               ('forecast_date', '<=', pd.Timestamp('2020-12-31'))]
    old, new, contexts = [], [], []
    for symbol in symbols:
        p = old_parts[symbol]
        old.append(pd.read_parquet(bound_artifact(initial, p['artifacts']['features']), filters=filters))
        contexts.append(pd.read_parquet(bound_artifact(initial, p['artifacts']['context']), filters=filters,
            columns=['symbol', 'forecast_date', 'cohort_eligible', 'industry', 'total_market_cap', 'is_st']))
        q = new_parts[symbol]
        frame = pd.read_parquet(bound_artifact(economic, q['artifacts']['factors']), filters=filters)
        new.append(frame.rename(columns={'status': 'feature_status'}))
    prepared = prepare_predictors(pd.concat(old, ignore_index=True), pd.concat(new, ignore_index=True),
                                 pd.concat(contexts, ignore_index=True), plan)
    return prepared, old_parts, symbols


def read_mature_labels(initial, parts, symbols, plan):
    """逻辑过滤先于目标值消费；元数据与已成熟Y分开读取，不审计2021+Y。"""
    result = []; cutoff = pd.Timestamp(plan['timing']['label_end_strictly_before']).tz_convert(
        'Asia/Shanghai').as_unit('ns')
    filters = [('forecast_date', '>=', pd.Timestamp('2018-01-02')),
               ('forecast_date', '<=', pd.Timestamp('2020-12-31')), ('horizon', '=', 20)]
    metadata = ['forecast_date', 'symbol', 'horizon', 'label_end', 'status', 'matured', 'reason_codes']
    for symbol in symbols:
        path = bound_artifact(initial, parts[symbol]['artifacts']['labels'])
        frame = pd.read_parquet(path, filters=filters, columns=metadata)
        # The backend may read whole physical column blocks. Only these logical mature cells are consumed.
        values = pd.read_parquet(path, filters=filters + [('label_end', '<', cutoff)],
                                 columns=KEYS + ['gross_return'])
        frame = frame.merge(values, on=KEYS, how='left', validate='one_to_one')
        result.append(mature_prefix_labels(frame, plan))
    return pd.concat(result, ignore_index=True)


def export_result(result, output, plan, acceptance, *, plan_path=None):
    target = prepare_result_directory(output, experiment='factor-research-economic-prefix-development', repo_root=ROOT)
    raw = target / 'raw'; raw.mkdir(exist_ok=True)
    result['per_date'].to_csv(raw / 'per-date.csv', index=False)
    pd.DataFrame(result['estimates']).to_csv(raw / 'estimates.csv', index=False)
    write_json(raw / 'trial-ledger.json', result['ledger'])
    write_json(raw / 'coverage.json', result['coverage'])
    phases = result['per_date'].assign(year=result['per_date'].forecast_date.dt.year).groupby(
        ['trial_id', 'year'], sort=True).agg(requested_dates=('ic', 'size'),
            finite_dates=('ic', 'count'), mean_ic=('ic', 'mean'), paired_rows=('n_pairs', 'sum')).reset_index()
    phases.to_csv(raw / 'calendar-phases.csv', index=False)
    metadata = {k: v for k, v in result.items() if k not in {'per_date', 'ledger', 'coverage'}}
    metadata.update(experiment_id=plan['experiment_id'], platform='local-research',
        scope='fixed568 historical800-prefix training development; allSZ, retrospective',
        timing=plan['timing'], registered_hypotheses=60, executed_hypotheses=20,
        plan_sha256=sha(plan_path or HERE / 'economic-development-plan.json'),
        acceptance_sha256=sha(ROOT / plan['acceptance']['path']),
        input_identity={k: acceptance[k] for k in ('economic_input', 'initial_input', 'legacy_collection')},
        inputs=[input_summary('economic-prefix-observed-versions', dict(provider='cached Tushare-compatible statements',
            version=acceptance['economic_input']['run_signature'], start='2018-01-02', end='2020-12-31',
            symbol_count=568, quality_grade='observed supplier versions; history completeness unknown'))],
        source=local_code_source(list(SOURCE_FILES), repo_root=ROOT),
        software=dict(pandas=pd.__version__, numpy=np.__version__),
        limitations=acceptance['limitations'] + ['行业/规模与条件IC是标签诊断；q待完整60格，未证明净交易或资金价值。'])
    write_json(target / 'manifest.json', metadata)
    rows = ['# 四经济因子固定前缀开发诊断', '',
        '本结果仅覆盖已采568家深圳证券的2018—2020成熟20日标签。完整20格及负结果均保留；原始版本完整性未知，未形成全A或资金结论。', '',
        '| 因子 | 口径 | 样本 | IC均值 | 95%区间 | 有效日期 | raw p |',
        '|---|---|---|---:|---|---:|---:|']
    for item in result['estimates']:
        if item['block_observations'] != 3: continue
        value = lambda x: '未定义' if x is None else f'{x:.5f}'
        rows.append('| {} | {} | {} | {} | {} | {} | {} |'.format(item['factor_id'], item['style'],
            item['cohort'], value(item['mean_ic']), ' / '.join(value(x) for x in item['ci95']),
            item['n_finite'], value(item['p_value'])))
    rows += ['', 'raw p与区间为开发诊断，不能作为删因子或赢家门。60格ledger中另外40格未执行，全部q暂空；分阶段及120日块敏感性保留在原始表。', '',
        '所有X及common20先于Y构造。标签元数据和成熟Y分开按日期、预测期及截止时点过滤；底层可能读取完整物理列块，不据此声称完全没有物理访问其他年度。', '',
        '本实验未拟合或选择新模型，未生成账户收益、容量或资金采用判断。']
    (target / 'report.md').write_text('\n'.join(rows) + '\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan', type=Path, default=HERE / 'economic-development-plan.json')
    parser.add_argument('--initial', type=Path, default=data_path('quant-research/experiments/factor-research/initial-panel'))
    parser.add_argument('--economic', type=Path, default=data_path('quant-research/experiments/factor-research/economic-panel'))
    parser.add_argument('--legacy', type=Path, default=data_path('quant-research/experiments/factor-research/next-economic-collection'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.execute:
        plan = json.loads(args.plan.read_text()); validate_plan(plan)
        print(json.dumps(dict(status=plan['status'], planned_current_hypotheses=20,
            total_ledger_hypotheses=60, real_targets_read=False, by_q=None), ensure_ascii=False)); return
    plan, acceptance = load_frozen_plan(args.plan)
    prepared, parts, symbols = load_predictor_inputs(args.initial, args.economic, args.legacy, plan, acceptance)
    labels = read_mature_labels(args.initial, parts, symbols, plan)
    result = analyze(prepared, labels, plan)
    metadata = export_result(result, args.output, plan, acceptance, plan_path=args.plan)
    print(json.dumps(dict(executed_hypotheses=20, total_ledger_hypotheses=60,
        multiplicity_status=metadata['multiplicity_status'], computed_strategy_returns=False)))


if __name__ == '__main__':
    main()
