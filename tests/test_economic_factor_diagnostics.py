"""固定经济前缀分轨；全部标签为合成数据，不读取真实新Y。"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def module():
    spec = importlib.util.spec_from_file_location('economic_factor_diagnostics_test',
        ROOT / 'studies/factor-research/evaluate_economic_factors.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def plan():
    return json.loads((ROOT / 'studies/factor-research/economic-development-plan.json').read_text())


def synthetic(n=90):
    m = module(); p = plan(); days = pd.DatetimeIndex(['2020-03-02', '2020-04-01'])
    rng = np.random.default_rng(273)
    old, new, context, labels = [], [], [], []
    for day in days:
        for i in range(n):
            symbol = 'SZ' + str(i).zfill(6)
            context.append(dict(symbol=symbol, forecast_date=day, cohort_eligible=True,
                                industry='I' + str(i % 3), total_market_cap=1e8 + i * 1e6,
                                is_st=False))
            for name in m.OLD_FACTORS + tuple(m.PRIORS):
                row = dict(symbol=symbol, forecast_date=day, factor_id=name,
                    value=float(rng.normal()), available_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(hours=16),
                    decision_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=1),
                    feature_status='ok', feature_eligible=True)
                (old if name in m.OLD_FACTORS else new).append(row)
            labels.append(dict(symbol=symbol, forecast_date=day, horizon=20, status='ok',
                matured=True, gross_return=float(rng.normal()),
                label_end=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=30), reason_codes=[]))
    return m, p, pd.DataFrame(old), pd.DataFrame(new), pd.DataFrame(context), pd.DataFrame(labels)


def conditional_frame(n=100):
    from quant_research.factors.economic_diagnostics import OLD_FACTORS
    rng = np.random.default_rng(832)
    frame = pd.DataFrame(dict(symbol=['S' + str(i) for i in range(n)],
        forecast_date=pd.Timestamp('2020-03-02'), value=rng.normal(size=n),
        gross_return=rng.normal(size=n), industry=['I' + str(i % 3) for i in range(n)],
        total_market_cap=np.exp(rng.normal(20, 1, n)), status='ok', matured=True,
        feature_status='ok', feature_eligible=True))
    for name in OLD_FACTORS:
        frame[name] = rng.normal(size=n)
    return frame


def test_plan_has_fixed_priors_twenty_cells_and_sixty_reserved_ledger_entries():
    m = module(); p = plan(); m.validate_plan(p)
    assert {r['id']: r['direction'] for r in p['factors']} == m.PRIORS
    ledger = m.trial_ledger(p)
    assert len(ledger) == 60 and len({r['trial_id'] for r in ledger}) == 60
    assert sum(r['stage'] == p['active_stage'] for r in ledger) == 20
    assert all(r['execution_status'] == 'not-run' and r['by_q'] is None for r in ledger)
    assert p['multiplicity']['status'] == 'pending-full-sixty-ledger'


def test_proposal_cannot_execute_or_touch_any_real_target(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m.pd, 'read_parquet', lambda *a, **k: pytest.fail('no real target read before freeze'))
    proposal = plan(); proposal['status'] = 'proposal-pending-source-freeze'
    path = tmp_path / 'proposal.json'; path.write_text(json.dumps(proposal))
    with pytest.raises(ValueError, match='frozen'):
        m.load_frozen_plan(path)


def test_common_twenty_is_fixed_before_y_and_own_retains_individual_missingness():
    m, p, old, new, context, labels = synthetic()
    row = new.index[0]
    new.loc[row, ['value', 'feature_status', 'feature_eligible']] = [np.nan, 'unrecoverable_disclosed_period', False]
    prepared = m.prepare_predictors(old, new, context, p)
    assert len(prepared['context']) == 180 and int(prepared['context'].common20.sum()) == 179
    before = prepared['wide'].copy(deep=True)
    result = m.analyze(prepared, labels.iloc[1:].copy(), p)
    pd.testing.assert_frame_equal(prepared['wide'], before)
    assert len(result['estimates']) == 40  # twenty hypotheses, two fixed blocks
    assert len(result['ledger']) == 60 and sum(x['execution_status'] != 'not-run' for x in result['ledger']) == 20
    assert all(x['by_q'] is None for x in result['ledger'])
    assert result['computed_models'] is False and result['computed_strategy_returns'] is False
    assert set(result['per_date'].trial_id) == {r['trial_id'] for r in result['ledger'] if r['stage'] == p['active_stage']}


def test_future_feature_and_label_cannot_repair_common_twenty_or_enter_statistics():
    m, p, old, new, context, labels = synthetic()
    new.loc[0, 'available_at'] = new.loc[0, 'decision_at'] + pd.Timedelta(seconds=1)
    prepared = m.prepare_predictors(old, new, context, p)
    assert int(prepared['context'].common20.sum()) == 179
    labels.loc[0, 'label_end'] = pd.Timestamp('2021-01-01T00:00:00+08:00')
    labels.loc[0, 'gross_return'] = 1e9
    accepted = m.mature_prefix_labels(labels, p)
    assert accepted.iloc[0].status == 'not_matured' and pd.isna(accepted.iloc[0].gross_return)
    changed = labels.copy(); changed.loc[0, 'gross_return'] = -1e9
    first, second = m.analyze(prepared, labels, p), m.analyze(prepared, changed, p)
    pd.testing.assert_frame_equal(first['per_date'], second['per_date'])


def test_nonok_or_unmatured_target_values_are_uniformly_masked():
    m, p, old, new, context, labels = synthetic(n=4)
    labels.loc[0, 'matured'] = False
    labels.loc[1, 'status'] = 'blocked'
    selected = m.mature_prefix_labels(labels, p)
    assert selected.loc[:1, 'gross_return'].isna().all()


def test_label_reader_filters_metadata_then_mature_values_without_consuming_later_years(tmp_path, monkeypatch):
    m = module(); p = plan()
    frame = pd.DataFrame(dict(symbol='SZ000651',
        forecast_date=pd.to_datetime(['2019-12-02', '2020-12-15', '2023-06-01']),
        horizon=20, label_end=pd.to_datetime(['2019-12-31T09:30:00+08:00',
            '2021-01-20T09:30:00+08:00', '2023-07-01T09:30:00+08:00']),
        status='ok', matured=True, reason_codes=[[], [], []], gross_return=[.05, 1e9, -1e9]))
    # Match the accepted native label schema, including its named timezone.
    frame['label_end'] = frame.label_end.dt.tz_convert('Asia/Shanghai').astype('datetime64[ns, Asia/Shanghai]')
    path = tmp_path / 'labels.parquet'; frame.to_parquet(path, index=False)
    parts = {'SZ000651': dict(artifacts=dict(labels=dict(path='labels.parquet', sha256=m.sha(path))))}
    original = m.pd.read_parquet; calls = []
    def checked(path, **kwargs):
        calls.append(kwargs)
        assert ('horizon', '=', 20) in kwargs['filters']
        assert ('forecast_date', '<=', pd.Timestamp('2020-12-31')) in kwargs['filters']
        if 'gross_return' in kwargs['columns']:
            assert ('label_end', '<', pd.Timestamp('2021-01-01T00:00:00+08:00')) in kwargs['filters']
        return original(path, **kwargs)
    monkeypatch.setattr(m.pd, 'read_parquet', checked)
    result = m.read_mature_labels(tmp_path, parts, ['SZ000651'], p)
    assert len(calls) == 2 and 'gross_return' not in calls[0]['columns']
    assert len(result) == 2 and result.iloc[0].gross_return == .05
    assert result.iloc[1].status == 'not_matured' and pd.isna(result.iloc[1].gross_return)


def test_synthetic_export_has_complete_ledger_phases_and_valid_manifest(tmp_path):
    from quant_research.result_export import validate_result_manifest
    m, p, old, new, context, labels = synthetic(n=60)
    result = m.analyze(m.prepare_predictors(old, new, context, p), labels, p)
    acceptance = json.loads((ROOT / p['acceptance']['path']).read_text())
    metadata = m.export_result(result, tmp_path, p, acceptance)
    assert validate_result_manifest(metadata, repo_root=ROOT, result_dir=tmp_path) == []
    assert (tmp_path / 'report.md').is_file() and (tmp_path / 'raw/calendar-phases.csv').is_file()
    ledger = json.loads((tmp_path / 'raw/trial-ledger.json').read_text())
    assert len(ledger) == 60 and all(r['by_q'] is None for r in ledger)


def test_predictor_preparation_rejects_labels_missing_grid_or_duplicate_factor_cells():
    m, p, old, new, context, labels = synthetic(n=4)
    with pytest.raises(ValueError, match='label'):
        m.prepare_predictors(old.assign(gross_return=0), new, context, p)
    with pytest.raises(ValueError, match='grid'):
        m.prepare_predictors(old, new.iloc[1:], context, p)
    with pytest.raises(ValueError, match='duplicate'):
        m.prepare_predictors(old, pd.concat([new, new.iloc[:1]]), context, p)


def test_empty_common_cross_section_keeps_requested_date_and_all_trial_cells():
    m, p, old, new, context, labels = synthetic(n=60)
    first = new.forecast_date.min()
    new.loc[new.forecast_date.eq(first), 'feature_status'] = 'missing_component'
    prepared = m.prepare_predictors(old, new, context, p)
    result = m.analyze(prepared, labels, p)
    assert len(result['per_date']) == 20 * 2
    common = result['per_date'].loc[result['per_date'].cohort.eq('common20') & result['per_date'].forecast_date.eq(first)]
    assert len(common) == 12 and common.n_pairs.eq(0).all() and common.ic.isna().all()


def test_conditional_ic_reports_effective_rank_without_claiming_full_identifiability():
    from quant_research.factors.economic_diagnostics import conditional_rank_ic, OLD_FACTORS
    frame = conditional_frame()
    for name in OLD_FACTORS[1:]:
        frame[name] = frame[OLD_FACTORS[0]]
    row = conditional_rank_ic(frame, 'synthetic').iloc[0]
    assert row.status == 'ok' and row.rank_deficient
    assert row.control_rank < row.control_columns and row.residual_df == len(frame) - row.control_rank
    assert np.isfinite(row.ic_conditional)


def test_signal_spanned_by_controls_cannot_get_float_residue_correlation():
    from quant_research.factors.economic_diagnostics import conditional_rank_ic, OLD_FACTORS
    frame = conditional_frame(); frame['value'] = frame[OLD_FACTORS[0]]
    row = conditional_rank_ic(frame, 'synthetic').iloc[0]
    assert row.status == 'signal_spanned_by_controls' and pd.isna(row.ic_conditional)


def test_conditional_minimum_pairs_and_effective_residual_degrees_are_both_enforced():
    from quant_research.factors.economic_diagnostics import conditional_rank_ic
    few = conditional_rank_ic(conditional_frame(49), 'synthetic').iloc[0]
    assert few.status == 'insufficient_pairs'
    frame = conditional_frame(50); frame['industry'] = ['I' + str(i // 2) for i in range(50)]
    row = conditional_rank_ic(frame, 'synthetic').iloc[0]
    assert row.status == 'insufficient_residual_df' and row.residual_df < 20


def test_conditional_missing_controls_have_paired_raw_comparison_and_no_imputation():
    from quant_research.factors.economic_diagnostics import conditional_rank_ic, OLD_FACTORS
    frame = conditional_frame(); frame.loc[:9, OLD_FACTORS[0]] = np.nan
    row = conditional_rank_ic(frame, 'synthetic').iloc[0]
    assert row.n_pairs == 90 and row.n_requested == 100 and np.isfinite(row.paired_raw_ic)


def test_plan_rejects_new_horizons_signs_models_and_changed_ledger_dimensions():
    m = module(); original = plan()
    for change in ['horizon', 'direction', 'ledger', 'models']:
        p = deepcopy(original)
        if change == 'horizon': p['timing']['horizon_sessions'] = 60
        if change == 'direction': p['factors'][0]['direction'] = 'positive'
        if change == 'ledger': p['multiplicity']['total_primary_hypotheses'] = 20
        if change == 'models': p['release']['select_model_champion'] = True
        with pytest.raises(ValueError): m.validate_plan(p)
