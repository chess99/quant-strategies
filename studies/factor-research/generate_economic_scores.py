"""扩大经济输入的同样本年度预测入口；默认不读数据，完整冻结后才读成熟Y。

先验、模型和交易映射由economic-net-plan约束。预测入口不计算账户收益，
也不依据外层表现改变共同截面、选择或主候选。
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from quant_research.factors.economic_combinations import EconomicCombinationEngine, validate_plan
from quant_research.factors.rolling import fold_schedule, mature_labels
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
KEYS = ['forecast_date', 'symbol']
MATCH = KEYS + ['feature_eligible', 'prediction_status']
CASES = ('baseline16', 'augmented20', 'drop-investment', 'drop-asset-profitability', 'drop-cashflow-quality')
REQUIRED_SOURCES = (
    'studies/factor-research/generate_economic_scores.py',
    'studies/factor-research/run_economic_accounts.py',
    'studies/factor-research/run_economic_matrix.py',
    'src/quant_research/factors/economic_combinations.py',
    'src/quant_research/factors/combinations.py', 'src/quant_research/factors/rolling.py',
    'src/quant_research/factors/portfolio.py', 'src/quant_research/factors/execution.py',
    'src/quant_research/factors/total_return.py', 'src/quant_research/share_credits.py',
    'studies/personal-active-quant/account.py', 'studies/personal-active-quant/h1_validate.py',
    'studies/personal-active-quant/h1_market.py', 'src/quant_research/backtest.py',
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [plain(v) for v in value]
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, pd.Timestamp): return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def repo_artifact(name, expected):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or sha(path) != expected:
        raise ValueError('frozen procedure artifact changed: ' + name)
    return path


def load_release(plan):
    """先核完整规则和源绑定；工程计划或部分输入不能打开真实目标。"""
    if (plan.get('experiment_id') != 'economic-matched16-vs20-net'
            or plan.get('status') != 'frozen-before-full-targets'
            or plan.get('execution_authorized') is not True
            or plan.get('evaluation', {}).get('outer_statistics_allowed') is not True
            or not plan.get('source_freeze') or not plan.get('accepted_full_input')):
        raise ValueError('full procedure/input freeze required before target reads')
    sources = plan['source_freeze']['algorithm_sources']
    if not set(REQUIRED_SOURCES).issubset(sources):
        raise ValueError('full model and account source freeze is incomplete')
    for name, fingerprint in sources.items(): repo_artifact(name, fingerprint)
    original = plan['inherited_execution']
    old = json.loads(repo_artifact(original['path'], original['sha256']).read_text())
    for key in ('risk', 'execution', 'cost', 'benchmarks'):
        if plan[key] != old[key]: raise ValueError('registered economic execution parameters changed')
    expected_portfolio = dict(old['portfolio'])
    expected_portfolio['qualification'] = expected_portfolio['qualification'].replace('complete16', 'complete20')
    if (plan['portfolio'] != expected_portfolio or plan['evaluation']['start'] != '2023-01-01'
            or plan['evaluation']['end'] != '2026-10-23'
            or plan['capital_is_discovery_filter'] is not False or plan['deployment'] is not False):
        raise ValueError('registered matched universe/evaluation changed')
    binding = plan['accepted_full_input']
    required = {'run_signature', 'summary_sha256', 'acceptance_path', 'acceptance_sha256'}
    if (set(binding) != {'initial', 'economic'} or any(not isinstance(v, dict)
            or not required.issubset(v) or any(not isinstance(v[k], str) or not v[k] for k in required)
            for v in binding.values())):
        raise ValueError('complete initial/economic acceptance binding required')
    if binding['initial']['run_signature'] != old['freeze_binding']['initial_panel_signature']:
        raise ValueError('matched initial input differs from inherited accepted model source')
    ref = plan['combination_procedure']
    combo = json.loads(repo_artifact(ref['path'], ref['sha256']).read_text())
    validate_plan(combo)
    return combo


def partition_path(directory, item):
    path = (Path(directory) / item['path']).resolve()
    if not path.is_relative_to(Path(directory).resolve()) or sha(path) != item['sha256']:
        raise ValueError('accepted partition path/fingerprint changed')
    return path


def load_predictors(initial, economic, binding, engine):
    """只读取已接受的完整X网格；标签文件留给下一步。"""
    directories = {'initial': Path(initial), 'economic': Path(economic)}
    summaries = {}
    for name, directory in directories.items():
        version = binding[name]
        if sha(directory / 'summary.json') != version['summary_sha256']:
            raise ValueError('accepted model input summary changed')
        summaries[name] = json.loads((directory / 'summary.json').read_text())
        if summaries[name]['run_signature'] != version['run_signature']:
            raise ValueError('accepted model input signature changed')
        accepted = json.loads(repo_artifact(version['acceptance_path'], version['acceptance_sha256']).read_text())
        if (accepted.get('passed') is not True or accepted['run_signature'] != version['run_signature']
                or accepted['summary_sha256'] != version['summary_sha256']):
            raise ValueError('input acceptance does not match released model version')
    old, new = summaries['initial'], summaries['economic']
    versions = new.get('versions', {})
    first = binding['initial']
    if (versions.get('initial_summary_sha256') != first['summary_sha256']
            or versions.get('initial_run_signature') != first['run_signature']
            or versions.get('initial_acceptance_sha256') != first['acceptance_sha256']):
        raise ValueError('economic panel was built from a different initial source')
    old_parts = {p['symbol']: p for p in old['partitions']}
    new_parts = {p['symbol']: p for p in new['partitions']}
    if (len(old_parts) != 1403 or len(new_parts) != 1403 or old_parts.keys() != new_parts.keys()
            or len(old['partitions']) != 1403 or len(new['partitions']) != 1403
            or old['requested_symbols'] != 1403 or new['requested_symbols'] != 1403
            or old['observations'] != new['observations'] or old['observation_grid'] != new['observation_grid']):
        raise ValueError('economic comparison requires identical complete1403 observation grid')
    features, contexts, labels = [], [], []
    for symbol, part in old_parts.items():
        a, b = part['artifacts'], new_parts[symbol]['artifacts']
        first = pd.read_parquet(partition_path(initial, a['features']))
        context = pd.read_parquet(partition_path(initial, a['context']))
        extra = pd.read_parquet(partition_path(economic, b['factors'])).rename(columns={'status': 'feature_status'})
        extra['feature_eligible'] = extra.feature_status.eq('ok')
        if any(not frame.symbol.eq(symbol).all() for frame in (first, extra, context)):
            raise ValueError('accepted partition contains a different security')
        for frame, count in ((first, 16), (extra, 4)):
            if (len(frame) != len(context) * count or frame.duplicated(KEYS + ['factor_id']).any()
                    or not frame.groupby(KEYS).size().eq(count).all()
                    or not pd.MultiIndex.from_frame(frame[KEYS]).isin(pd.MultiIndex.from_frame(context[KEYS])).all()):
                raise ValueError('economic comparison lost declared predictor cells')
        features.extend((first, extra)); contexts.append(context)
        labels.append(partition_path(initial, a['labels']))  # Hash bytes only; no target column consumed.
    ranked = engine.prepare(pd.concat(features, ignore_index=True), pd.concat(contexts, ignore_index=True))
    return ranked, labels


def read_past_labels(paths, cutoff):
    """元数据先读，只有严格早于最后年度拟合点的20日目标值进入程序。"""
    cutoff = pd.Timestamp(cutoff).tz_convert('Asia/Shanghai').as_unit('ns')
    if cutoff != pd.Timestamp('2026-01-01T00:00:00+08:00'):
        raise ValueError('registered last annual refit cutoff changed')
    filters = [('forecast_date', '>=', pd.Timestamp('2018-01-01')),
               ('forecast_date', '<', cutoff.tz_localize(None)), ('horizon', '=', 20)]
    metadata = KEYS + ['horizon', 'label_end', 'status', 'matured']
    result = []
    for path in paths:
        frame = pd.read_parquet(path, filters=filters, columns=metadata)
        label_type = pq.read_schema(path).field('label_end').type
        if not pa.types.is_timestamp(label_type) or label_type.tz is None:
            raise ValueError('accepted label timestamps require an explicit timezone')
        # Arrow compares timezone type names as well as instants; bind to the stored type.
        boundary = pa.scalar(cutoff, type=label_type)
        values = pd.read_parquet(path, filters=filters + [('label_end', '<', boundary)],
                                 columns=KEYS + ['gross_return'])
        frame = frame.merge(values, on=KEYS, how='left', validate='one_to_one')
        result.append(mature_labels(frame, cutoff))
    return pd.concat(result, ignore_index=True)


def check_prediction_keys(predictions):
    if set(predictions) != set(CASES): raise ValueError('registered economic case set changed')
    reference = None
    for name in CASES:
        rows = predictions[name]
        if rows.duplicated(KEYS).any(): raise ValueError('duplicate prediction cohort keys')
        keys = rows[MATCH].sort_values(KEYS).reset_index(drop=True)
        if reference is None: reference = keys
        elif not keys.equals(reference): raise ValueError('matched prediction cohort changed between cases')


def released_audit(value):
    fitted = value['fitted']; audit = dict(value['audit'])
    audit['fit_audit'] = dict(audit['fit_audit'], predictor_basis='raw-common20-average-percentile-ranks')
    counts = {}
    for name in fitted.representatives:
        family = fitted.factor_families[name]; counts[family] = counts.get(family, 0) + 1
    audit['simple_factor_weights'] = {name: fitted.signs[name] / (len(counts) * counts[fitted.factor_families[name]])
        for name in fitted.representatives}
    audit['simple_intercept'] = sum(-weight for weight in audit['simple_factor_weights'].values() if weight < 0)
    model = fitted.models.get(fitted.selected_model)
    audit['released_learning'] = dict(model_id=fitted.selected_model,
        representatives=list(fitted.representatives), refitted=fitted.audit['refitted'])
    if model is not None and hasattr(model, 'coef_'):
        audit['released_learning'].update(coefficients=dict(zip(fitted.representatives, model.coef_)),
                                           intercept=float(model.intercept_))
    return audit


def generate(initial, economic, output, plan, *, plan_path=None):
    load_release(plan)
    plan_path = Path(plan_path or HERE / 'economic-net-plan.json')
    if json.loads(plan_path.read_text()) != plan:
        raise ValueError('released in-memory procedure differs from recorded plan')
    engine = EconomicCombinationEngine(json.loads((HERE / 'catalog.json').read_text())['factors'])
    ranked, label_paths = load_predictors(initial, economic, plan['accepted_full_input'], engine)
    output = Path(output)
    if not output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
        raise ValueError('private experiment output required')
    output.mkdir(parents=True, exist_ok=True)
    ranked.eligibility.to_parquet(output / 'pre-y-eligibility.parquet', index=False)
    # Persist the fixed request/cohort before logically consuming any target values.
    write_json(output / 'pre-y.json', dict(target_values_read=False,
        eligibility_sha256=sha(output / 'pre-y-eligibility.parquet'),
        requested_rows=len(ranked.eligibility), common20_rows=len(ranked.values),
        accepted_input=plan['accepted_full_input']))
    labels = read_past_labels(label_paths, pd.Timestamp('2026-01-01T00:00:00+08:00'))
    predictions = {name: [] for name in CASES}; audits = []
    for fold in fold_schedule(plan['evaluation']['end']):
        fitted = engine.fit_fold(ranked, labels, fold, cases=CASES)
        for name, value in fitted['cases'].items():
            predictions[name].append(value['predictions']); audits.append(released_audit(value))
        print(json.dumps(dict(year=fold['year'], cases=len(CASES), outer_targets_scored=False)), flush=True)
    predictions = {name: pd.concat(rows, ignore_index=True) for name, rows in predictions.items()}
    check_prediction_keys(predictions)
    artifacts = {}
    for name, frame in predictions.items():
        path = output / (name + '.parquet'); frame.to_parquet(path, index=False)
        artifacts[name] = dict(path=path.name, sha256=sha(path), rows=len(frame))
    report = dict(status='complete-matched-outer-predictions-unscored', artifacts=artifacts, folds=audits,
        strategy_contract_sha256=sha(plan_path),
        input_signature=hashlib.sha256(json.dumps(plan['accepted_full_input'], sort_keys=True).encode()).hexdigest(),
        accepted_input=plan['accepted_full_input'], combination_procedure=plan['combination_procedure'],
        outer_targets_scored=False, account_returns_computed=False, source_freeze=plan['source_freeze'])
    write_json(output / 'summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--plan', type=Path, default=HERE / 'economic-net-plan.json')
    p.add_argument('--initial', type=Path, default=data_path('quant-research/experiments/factor-research/initial-panel'))
    p.add_argument('--economic', type=Path, default=data_path('quant-research/experiments/factor-research/economic-range-panel'))
    p.add_argument('--output', type=Path, default=data_path('quant-research/experiments/factor-research/economic-matched-scores'))
    a = p.parse_args(); plan = json.loads(a.plan.read_text())
    if not a.execute:
        print(json.dumps(dict(status=plan['status'], real_target_values_read=False,
            execution_authorized=plan['execution_authorized']))); return
    generate(a.initial, a.economic, a.output, plan, plan_path=a.plan)


if __name__ == '__main__': main()
