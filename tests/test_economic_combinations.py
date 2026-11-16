"""旧16/新20在同一可见截面比较；仅使用合成目标。"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.factors import combinations as original

ROOT = Path(__file__).resolve().parents[1]
DATES = pd.to_datetime(['2018-06-01', '2019-06-03', '2020-06-01',
                        '2021-06-01', '2022-06-01', '2023-06-01'])
FOLD = dict(year=2023, train_start='2018-01-01', validation_start='2021-01-01',
            test_start='2023-01-01', test_end='2023-12-31')


def module():
    from quant_research.factors import economic_combinations
    return economic_combinations


def definitions():
    return json.loads((ROOT / 'studies/factor-research/catalog.json').read_text())['factors']


def inputs(counts=(60, 60, 60, 60, 60, 60)):
    m = module(); rng = np.random.default_rng(6723); features, context, labels = [], [], []
    for day, n in zip(DATES, counts):
        values = rng.normal(size=(n, 20))
        for i in range(n):
            symbol = f'S{i:04d}'
            context.append(dict(symbol=symbol, forecast_date=day, cohort_eligible=True))
            for j, name in enumerate(m.ALL_FACTORS):
                features.append(dict(symbol=symbol, forecast_date=day, factor_id=name,
                    value=values[i, j], feature_status='ok', feature_eligible=True,
                    available_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(hours=16),
                    decision_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=1)))
            labels.append(dict(symbol=symbol, forecast_date=day, horizon=20, status='ok', matured=True,
                label_end=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=30),
                gross_return=values[i, 16] + .05*values[i, 0]))
    return pd.DataFrame(features), pd.DataFrame(context), pd.DataFrame(labels)


def prepared(counts=(60, 60, 60, 60, 60, 60)):
    m = module(); engine = m.EconomicCombinationEngine(definitions()); f, c, y = inputs(counts)
    return engine, engine.prepare(f, c), y


def test_isolated_kernel_does_not_change_original_sixteen_contract():
    m = module(); guard = original._definitions
    engine = m.EconomicCombinationEngine(definitions())
    assert engine._kernel is not original and original._definitions is guard
    with pytest.raises(ValueError, match='16'):
        original._definitions(engine.definitions)
    assert len(engine._kernel._definitions(engine.definitions)) == 20
    old = [r for r in definitions() if r['id'] in m.OLD_FACTORS]
    assert len(original._definitions(old)) == 16


def test_complete_common_twenty_is_formed_before_targets_and_baseline_cannot_expand_it():
    m = module(); engine = m.EconomicCombinationEngine(definitions()); f, c, y = inputs()
    mask = f.symbol.eq('S0000') & f.factor_id.eq('asset_growth_yoy')
    f.loc[mask, 'available_at'] += pd.Timedelta(days=2)
    ranked = engine.prepare(f, c)
    assert len(ranked.values) == 6*59 and len(ranked.eligibility) == 360
    assert ranked.values.groupby(level='forecast_date').min().eq(1/59).all().all()
    out = engine.fit_fold(ranked, y, FOLD)
    a, b = out['cases']['baseline16'], out['cases']['augmented20']
    pd.testing.assert_frame_equal(a['predictions'][m.MATCH_COLUMNS], b['predictions'][m.MATCH_COLUMNS])
    assert not a['predictions'].loc[a['predictions'].symbol.eq('S0000'), 'feature_eligible'].any()
    assert set(a['fitted'].representatives).issubset(m.OLD_FACTORS)


def test_fixed_new_priors_orient_simple_but_learning_can_fit_opposite_economic_prior():
    engine, x, y = prepared(); result = engine.fit_fold(x, y, FOLD)
    fitted = result['cases']['augmented20']['fitted']
    assert {n: fitted.signs[n] for n in module().NEW_PRIORS} == {'asset_growth_yoy': -1,
        'gross_profit_to_assets': 1, 'cashflow_yield_ttm': 1, 'accruals_to_assets': -1}
    # The synthetic target rewards high growth. Raw-rank ridge may learn this without changing the simple prior.
    models = result['cases']['augmented20']['training_fit'].models
    ridge = models['ridge:0.01']; at = result['cases']['augmented20']['training_fit'].representatives.index('asset_growth_yoy')
    assert ridge.coef_[at] > 0


def test_same_targets_and_date_weights_for_both_model_families_with_unequal_date_sizes():
    engine, x, y = prepared((50, 100, 60, 70, 80, 90)); result = engine.fit_fold(x, y, FOLD)
    shared = result['matched_samples']
    assert shared['train_rows'] == 210 and shared['validation_rows'] == 150
    for name in ('baseline16', 'augmented20'):
        fit = result['cases'][name]['training_fit']
        assert fit.audit['training_rows'] == shared['train_rows']
        assert fit.audit['row_weight_mean'] == pytest.approx(1)
        for value in (.01, .1, 1.):
            assert fit.models[f'ridge:{value:g}'].alpha == pytest.approx(value*210)
        p = fit.models['shallow-gradient-boosting'].get_params()
        assert (p['max_leaf_nodes'], p['max_iter'], p['random_state'], p['early_stopping']) == (7, 100, 20261116, False)


def test_registered_group_ablations_share_original_common_twenty_grid():
    engine, x, y = prepared(); before = x.values.copy(deep=True)
    out = engine.fit_fold(x, y, FOLD, cases=tuple(module().CASE_EXCLUSIONS))
    pd.testing.assert_frame_equal(before, x.values)
    reference = out['cases']['augmented20']['predictions'][module().MATCH_COLUMNS]
    for name, result in out['cases'].items():
        pd.testing.assert_frame_equal(result['predictions'][module().MATCH_COLUMNS], reference)
        excluded = module().CASE_EXCLUSIONS[name]
        assert not any(result['fitted'].factor_families[r] in excluded for r in result['fitted'].representatives)


def test_outer_or_unmatured_targets_do_not_change_training_or_refit_choices():
    engine, x, y = prepared(); first = engine.fit_fold(x, y, FOLD)
    changed = y.copy(); changed.loc[changed.forecast_date.ge('2023-01-01'), 'gross_return'] = 1e9
    second = engine.fit_fold(x, changed, FOLD)
    for name in first['cases']:
        pd.testing.assert_frame_equal(first['cases'][name]['predictions'], second['cases'][name]['predictions'])
    # Exact-cutoff labels must not enter the preceding fit or validation selection.
    y.loc[y.forecast_date.eq(DATES[2]), 'label_end'] = pd.Timestamp('2021-01-01T00:00:00+08:00')
    y.loc[y.forecast_date.eq(DATES[4]), 'label_end'] = pd.Timestamp('2023-01-01T00:00:00+08:00')
    third = engine.fit_fold(x, y, FOLD)
    assert third['matched_samples']['train_rows'] == 120
    assert third['matched_samples']['validation_rows'] == 60
    assert third['matched_samples']['refit_rows'] == 240


def test_undefined_validation_has_no_automatic_learning_champion():
    engine, x, y = prepared(); y.loc[y.forecast_date.between(DATES[3], DATES[4]), 'gross_return'] = 0.
    result = engine.fit_fold(x, y, FOLD)
    for case in result['cases'].values():
        assert case['audit']['selected_learning_model'] is None
        assert case['predictions'].selected.isna().all() and case['predictions'].simple.notna().all()


def test_missing_future_outcomes_never_rerank_or_enlarge_predictors():
    engine, x, y = prepared(); before = x.values.copy(deep=True)
    y.loc[y.symbol.eq('S0000'), 'gross_return'] = np.nan
    out = engine.fit_fold(x, y, FOLD)
    pd.testing.assert_frame_equal(before, x.values)
    assert out['matched_samples']['train_rows'] == 3*59
    for case in out['cases'].values():
        assert len(case['predictions']) == 60


def test_wrong_ids_priors_families_cases_and_calendar_windows_are_rejected():
    m = module(); source = definitions()
    for field, value in [('expected_direction', 'positive'), ('family', 'valuation'), ('version', 'invented')]:
        changed = deepcopy(source)
        next(r for r in changed if r['id'] == 'asset_growth_yoy')[field] = value
        with pytest.raises(ValueError): m.EconomicCombinationEngine(changed)
    engine, x, y = prepared()
    with pytest.raises(ValueError, match='case'): engine.fit_fold(x, y, FOLD, cases=('best-seed',))
    with pytest.raises(ValueError, match='36'):
        engine.fit_fold(x, y, dict(FOLD, train_start='2017-01-01'))
    with pytest.raises(ValueError, match='annual'):
        engine.fit_fold(x, y, dict(FOLD, train_start='2018-01-02',
                                  validation_start='2021-01-02', test_start='2023-01-02'))
    f, c, _ = inputs()
    with pytest.raises(ValueError, match='label'): engine.prepare(f.assign(gross_return=0.), c)


def test_engineering_plan_contains_no_real_data_release_or_new_model_search():
    p = json.loads((ROOT/'studies/factor-research/economic-combination-plan.json').read_text())
    module().validate_plan(p)
    assert p['status'] == 'engineering-only-awaiting-full-source-and-procedure-freeze'
    assert p['release']['real_target_reads'] is False and p['release']['outer_statistics'] is False
    assert p['models']['ridge_lambda'] == [.01, .1, 1.]
    p['source_dependencies'] = {}
    with pytest.raises(ValueError, match='incomplete'):
        module().validate_plan(p)
