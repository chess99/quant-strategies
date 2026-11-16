"""同一common20中的旧16/增补20组合工程；只接收调用方已验收的数据。

旧组合算法在独立模块实例中复用，原模块及16因子入口不变。此处没有财务或
标签文件读取；真实执行还需完整来源验收及选择、消融、交易映射的新冻结。
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .economic_diagnostics import OLD_FACTORS
from . import rolling as native_rolling


NEW_PRIORS = {'asset_growth_yoy': 'negative', 'gross_profit_to_assets': 'positive',
              'cashflow_yield_ttm': 'positive', 'accruals_to_assets': 'negative'}
ALL_FACTORS = OLD_FACTORS + tuple(NEW_PRIORS)
FAMILIES = {
    **{n: 'trading-activity' for n in OLD_FACTORS[:4]}, 'amihud_20': 'liquidity-price-impact',
    **{n: 'past-return' for n in OLD_FACTORS[5:9]}, 'volatility_63': 'volatility-tail-risk',
    **{n: 'valuation' for n in OLD_FACTORS[10:13]},
    **{n: 'profitability' for n in OLD_FACTORS[13:]},
    'asset_growth_yoy': 'investment', 'gross_profit_to_assets': 'asset-profitability',
    'cashflow_yield_ttm': 'cashflow-quality', 'accruals_to_assets': 'cashflow-quality'}
NEW_FAMILIES = ('asset-profitability', 'cashflow-quality', 'investment')
CASE_EXCLUSIONS = {'baseline16': NEW_FAMILIES, 'augmented20': (),
    'drop-investment': ('investment',), 'drop-asset-profitability': ('asset-profitability',),
    'drop-cashflow-quality': ('cashflow-quality',)}
KEYS = ['forecast_date', 'symbol']
MATCH_COLUMNS = KEYS + ['feature_eligible', 'prediction_status']
CORE_PATH = Path(__file__).with_name('combinations.py')


def source_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(definitions):
    return [r.as_dict() if hasattr(r, 'as_dict') else dict(r) for r in definitions]


def effective_definitions(catalogue):
    rows = [r for r in _rows(catalogue) if r['id'] in ALL_FACTORS]
    if len(rows) != 20 or len({r['id'] for r in rows}) != 20:
        raise ValueError('economic combination requires the exact registered20 IDs')
    by_id = {r['id']: r for r in rows}; output = []
    for name in ALL_FACTORS:
        row = dict(by_id[name])
        if row.get('family') != FAMILIES[name] or row.get('version') != '1.0.0':
            raise ValueError('economic registered factor family/version changed')
        expected = NEW_PRIORS.get(name, 'unknown')
        allowed = {'unknown', expected} if name in NEW_PRIORS else {'unknown'}
        if row.get('expected_direction') not in allowed:
            raise ValueError('economic registered direction changed')
        row['expected_direction'] = expected; output.append(row)
    return tuple(output)


def _effective_guard(definitions):
    rows = _rows(definitions)
    if len(rows) != 20 or tuple(r['id'] for r in rows) != ALL_FACTORS:
        raise ValueError('economic private kernel requires exact ordered20 IDs')
    for row in rows:
        name = row['id']
        if (row.get('family') != FAMILIES[name] or row.get('version') != '1.0.0'
                or row.get('expected_direction') != NEW_PRIORS.get(name, 'unknown')):
            raise ValueError('economic private kernel definition differs from registered batch')
    return rows


def _isolated_kernel():
    fingerprint = source_sha256(CORE_PATH)
    name = 'quant_research.factors._economic20_kernel_' + fingerprint[:16]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CORE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        module._definitions = _effective_guard  # Only this private instance accepts the fixed20 batch.
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _key_signature(index):
    records = [(pd.Timestamp(day).isoformat(), str(symbol)) for day, symbol in index]
    return hashlib.sha256(json.dumps(records, ensure_ascii=False).encode()).hexdigest()


def validate_plan(plan, *, check_sources=True):
    if (plan['experiment_id'] != 'economic-matched16-vs20'
            or plan['status'] != 'engineering-only-awaiting-full-source-and-procedure-freeze'
            or tuple(plan['factor_ids']) != ALL_FACTORS
            or plan['new_simple_priors'] != NEW_PRIORS
            or {k: tuple(v) for k, v in plan['cases'].items()} != CASE_EXCLUSIONS
            or any(v is not False for v in plan['release'].values())):
        raise ValueError('economic combination scope/release changed')
    if (plan['models']['ridge_lambda'] != [.01, .1, 1.]
            or plan['models']['boost'] != dict(max_leaf_nodes=7, max_iter=100, learning_rate=.05,
                l2_regularization=1., random_state=20261116, early_stopping=False)
            or plan['windows'] != dict(train_months=36, validation_months=24, refit='annual', horizon_sessions=20)
            or plan['selection']['correlation_threshold'] != .85):
        raise ValueError('economic registered models/windows changed')
    if check_sources:
        root = Path(__file__).resolve().parents[3]
        required = {'src/quant_research/factors/economic_combinations.py',
                    'src/quant_research/factors/combinations.py', 'src/quant_research/factors/rolling.py',
                    'src/quant_research/factors/economic_diagnostics.py'}
        if set(plan['source_dependencies']) != required:
            raise ValueError('economic combination source dependencies are incomplete')
        if source_sha256(root/plan['catalogue']['path']) != plan['catalogue']['sha256']:
            raise ValueError('economic original catalogue changed')
        for name, fingerprint in plan['source_dependencies'].items():
            if source_sha256(root/name) != fingerprint:
                raise ValueError('economic combination source dependency changed')


class EconomicCombinationEngine:
    def __init__(self, catalogue):
        self.definitions = effective_definitions(catalogue)
        self._kernel = _isolated_kernel()

    def prepare(self, features, context):
        """在任何Y关联前形成固定common20；缺值不补、标签列直接拒绝。"""
        return self._kernel.prepare_features(features, context, self.definitions)

    def _check_features(self, features):
        if tuple(features.values.columns) != ALL_FACTORS:
            raise ValueError('matched predictor grid must retain all20 columns before ablation')
        allowed = features.eligibility.loc[features.eligibility.feature_eligible, KEYS]
        expected = pd.MultiIndex.from_frame(allowed)
        if not features.values.index.equals(expected) or not np.isfinite(features.values.to_numpy()).all():
            raise ValueError('matched predictor/eligibility grid changed')

    def _matched_samples(self, features, labels, fold):
        begin, valid, test = [pd.Timestamp(fold[k]) for k in ('train_start', 'validation_start', 'test_start')]
        dates = pd.DatetimeIndex(features.eligibility.forecast_date.unique()).sort_values()
        past = labels.loc[labels.forecast_date.ge(begin) & labels.forecast_date.lt(test) & labels.horizon.eq(20)]
        output = {}
        windows = [('train', dates[(dates >= begin) & (dates < valid)],
                    past.loc[past.forecast_date.lt(valid)], valid),
                   ('validation', dates[(dates >= valid) & (dates < test)],
                    past.loc[past.forecast_date.ge(valid)], test),
                   ('refit', dates[(dates >= begin) & (dates < test)], past, test)]
        for name, selected_dates, rows, cutoff in windows:
            targets = native_rolling.mature_labels(rows, cutoff)
            x, _, weights = self._kernel.training_sample(features.subset(selected_dates), targets,
                                                        allow_empty=name == 'validation')
            output[name+'_rows'] = len(x)
            output[name+'_sample_sha256'] = _key_signature(x.index)
            output[name+'_date_weight_totals'] = [float(v) for v in weights.groupby(level='forecast_date').sum()]
        return output

    def fit_fold(self, features, labels, fold, *, cases=('baseline16', 'augmented20')):
        """复用原36+24年度过程；只由过去训练/验证选择，外层只生成预测。"""
        self._check_features(features)
        if not cases or len(set(cases)) != len(cases) or set(cases).difference(CASE_EXCLUSIONS):
            raise ValueError('economic case outside preregistered comparison/ablations')
        # Validate the original calendar rule before any target ranks are computed.
        registered = {r['year']: r for r in native_rolling.fold_schedule()}
        if fold != registered.get(fold.get('year')):
            raise ValueError('registered rolling36+24 annual fold changed')
        begin, valid, test = [pd.Timestamp(fold[k]) for k in ('train_start', 'validation_start', 'test_start')]
        if valid != begin + pd.DateOffset(months=36) or test != valid + pd.DateOffset(months=24):
            raise ValueError('registered36+24 month windows changed')
        samples = self._matched_samples(features, labels, fold)
        outputs = {}; reference = None
        for case in cases:
            captured = {}
            def fit(*args, **kwargs):
                captured['training_fit'] = self._kernel.fit_combinations(*args, **kwargs)
                return captured['training_fit']
            def refit(*args, **kwargs):
                captured['fitted'] = self._kernel.outer_refit(*args, **kwargs)
                return captured['fitted']
            result = native_rolling.fit_predict_fold(features, labels, self.definitions, fold,
                excluded_families=CASE_EXCLUSIONS[case], fit_function=fit, refit_function=refit,
                predict_function=self._kernel.predict_combinations)
            result['training_fit'] = captured['training_fit']
            result['fitted'] = captured.get('fitted', captured['training_fit'])
            if result['training_fit'].audit['training_rows'] != samples['train_rows']:
                raise ValueError('matched comparison fitted a different target sample')
            match = result['predictions'][MATCH_COLUMNS]
            if reference is None: reference = match.copy()
            elif not match.equals(reference): raise ValueError('ablation enlarged the matched predictor cohort')
            # Preserve only the registered simple/selected predictions for later strategy mapping.
            result['predictions'] = result['predictions'][MATCH_COLUMNS + ['simple', 'selected', 'outer_year']]
            result['audit'].update(case_id=case, matched_samples=dict(samples),
                predictor_basis='same pre-Y common20 raw percentile ranks',
                simple_new_priors=dict(NEW_PRIORS), learning_coefficients_sign_constrained=False,
                account_returns_computed=False)
            outputs[case] = result
        eligible = features.eligibility.set_index(KEYS)
        return dict(cases=outputs, matched_samples=samples,
            pre_y_request_grid_sha256=_key_signature(eligible.index),
            pre_y_common20_sha256=_key_signature(features.values.index),
            outer_targets_scored=False, account_returns_computed=False)
