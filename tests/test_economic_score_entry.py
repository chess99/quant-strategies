"""新经济组合入口的信息释放门与成熟目标读取；不访问真实研究数据。"""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'studies/factor-research/generate_economic_scores.py'


def module():
    spec = importlib.util.spec_from_file_location('economic_score_entry_test', PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_unaccepted_procedure_rejects_before_opening_model_inputs(monkeypatch):
    m = module()
    plan = json.loads((ROOT / 'studies/factor-research/economic-net-plan.json').read_text())
    plan['execution_authorized'] = False
    monkeypatch.setattr(m.pd, 'read_parquet', lambda *a, **kw: pytest.fail('must reject before data read'))
    with pytest.raises(ValueError, match='freeze'):
        m.generate(Path('nonexistent-old'), Path('nonexistent-new'), Path('nonexistent-output'), plan)


def test_old_acceptance_cannot_certify_changed_summary_with_same_run_id(tmp_path, monkeypatch):
    m = module(); initial = tmp_path / 'initial'; initial.mkdir()
    summary = initial / 'summary.json'; summary.write_text(json.dumps(dict(run_signature='same-id')))
    acceptance = tmp_path / 'acceptance.json'
    acceptance.write_text(json.dumps(dict(passed=True, run_signature='same-id', summary_sha256='older-summary')))
    binding = {'initial': dict(run_signature='same-id', summary_sha256=m.sha(summary),
                              acceptance_path='synthetic-acceptance', acceptance_sha256=m.sha(acceptance))}
    monkeypatch.setattr(m, 'repo_artifact', lambda *args: acceptance)
    monkeypatch.setattr(m.pd, 'read_parquet', lambda *a, **kw: pytest.fail('must reject stale acceptance first'))
    with pytest.raises(ValueError, match='acceptance'):
        m.load_predictors(initial, tmp_path / 'not-opened', binding, None)


def released_fixture(m, tmp_path, monkeypatch):
    plan = json.loads((ROOT / 'studies/factor-research/economic-net-plan.json').read_text())
    sources = {}
    for name in m.REQUIRED_SOURCES:
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes() if (ROOT / name).exists() else b'synthetic-account-entry')
        sources[name] = m.sha(path)
    for field in ('inherited_execution', 'combination_procedure'):
        ref = plan[field]; path = tmp_path / ref['path']; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / ref['path']).read_bytes())
    original = json.loads((ROOT / plan['inherited_execution']['path']).read_text())
    plan.update(status='frozen-before-full-targets', execution_authorized=True,
                source_freeze=dict(algorithm_sources=sources))
    plan['evaluation']['outer_statistics_allowed'] = True
    plan['accepted_full_input'] = {
        'initial': dict(run_signature=original['freeze_binding']['initial_panel_signature'],
                        summary_sha256='1'*64, acceptance_path='synthetic-old-acceptance.json', acceptance_sha256='2'*64),
        'economic': dict(run_signature='3'*64, summary_sha256='4'*64,
                         acceptance_path='synthetic-new-acceptance.json', acceptance_sha256='5'*64)}
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    return plan


def test_complete_release_schema_accepts_bound_procedure_and_rejects_another_initial_version(tmp_path, monkeypatch):
    m = module(); plan = released_fixture(m, tmp_path, monkeypatch)
    assert m.load_release(plan)['experiment_id'] == 'economic-matched16-vs20'
    changed = deepcopy(plan); changed['accepted_full_input']['initial']['run_signature'] = '9'*64
    with pytest.raises(ValueError, match='initial'):
        m.load_release(changed)


@pytest.mark.parametrize('field', ['initial_summary_sha256', 'initial_run_signature', 'initial_acceptance_sha256'])
def test_independently_accepted_economic_panel_cannot_use_a_different_initial_source(tmp_path, monkeypatch, field):
    m = module(); initial = tmp_path / 'initial'; economic = tmp_path / 'economic'
    initial.mkdir(); economic.mkdir(); (initial / 'summary.json').write_text(json.dumps(dict(run_signature='old')))
    old_sha = m.sha(initial / 'summary.json')
    old_acceptance = tmp_path / 'old-acceptance.json'
    old_acceptance.write_text(json.dumps(dict(passed=True, run_signature='old', summary_sha256=old_sha)))
    versions = dict(initial_summary_sha256=old_sha, initial_run_signature='old',
                    initial_acceptance_sha256=m.sha(old_acceptance)); versions[field] = 'different-source'
    (economic / 'summary.json').write_text(json.dumps(dict(run_signature='new', versions=versions)))
    new_sha = m.sha(economic / 'summary.json'); new_acceptance = tmp_path / 'new-acceptance.json'
    new_acceptance.write_text(json.dumps(dict(passed=True, run_signature='new', summary_sha256=new_sha)))
    binding = {name: dict(run_signature=signature, summary_sha256=fingerprint,
                         acceptance_path=acceptance.name, acceptance_sha256=m.sha(acceptance))
        for name, signature, fingerprint, acceptance in [('initial', 'old', old_sha, old_acceptance),
                                                        ('economic', 'new', new_sha, new_acceptance)]}
    monkeypatch.setattr(m, 'repo_artifact', lambda name, expected: tmp_path / name)
    monkeypatch.setattr(m.pd, 'read_parquet', lambda *a, **kw: pytest.fail('source linkage must precede parquet reads'))
    with pytest.raises(ValueError, match='initial source'):
        m.load_predictors(initial, economic, binding, None)


def test_latest_refit_reads_only_prior_mature_values_and_retains_missing_outcomes(tmp_path, monkeypatch):
    m = module(); day = pd.Timestamp('2025-11-03'); calls = []
    frame = pd.DataFrame([
        dict(symbol='A', forecast_date=day, horizon=20, status='ok', matured=True,
             label_end=pd.Timestamp('2025-12-31T09:30:00+08:00'), gross_return=.1),
        dict(symbol='B', forecast_date=day, horizon=20, status='ok', matured=True,
             label_end=pd.Timestamp('2026-01-01T00:00:00+08:00'), gross_return=999.),
        dict(symbol='C', forecast_date=day, horizon=20, status='missing_price', matured=False,
             label_end=pd.NaT, gross_return=888.),
        dict(symbol='A', forecast_date=pd.Timestamp('2026-02-02'), horizon=20, status='ok', matured=True,
             label_end=pd.Timestamp('2026-03-03T09:30:00+08:00'), gross_return=777.),
    ])
    path = tmp_path / 'labels.parquet'; frame.to_parquet(path, index=False)
    original = m.pd.read_parquet
    def read(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(m.pd, 'read_parquet', read)
    out = m.read_past_labels([path], pd.Timestamp('2026-01-01T00:00:00+08:00'))
    assert len(out) == 3 and set(out.symbol) == {'A', 'B', 'C'}
    assert out.loc[out.symbol.eq('A'), 'gross_return'].item() == pytest.approx(.1)
    assert out.loc[out.symbol.isin(['B', 'C']), 'gross_return'].isna().all()
    assert calls[0]['columns'] and 'gross_return' not in calls[0]['columns']
    assert 'gross_return' in calls[1]['columns']
    assert any(f[0] == 'label_end' and f[1] == '<' for f in calls[1]['filters'])
    assert any(f[0] == 'forecast_date' and f[1] == '<' for f in calls[1]['filters'])


def test_prediction_export_requires_every_case_and_identical_complete_request_keys():
    m = module(); day = pd.Timestamp('2023-02-01')
    common = pd.DataFrame([dict(forecast_date=day, symbol='A', feature_eligible=True,
                               prediction_status='ok', simple=.4, selected=.6, outer_year=2023)])
    predictions = {name: common.copy() for name in m.CASES}
    m.check_prediction_keys(predictions)
    predictions['baseline16'] = common.iloc[:0].copy()
    with pytest.raises(ValueError, match='cohort'):
        m.check_prediction_keys(predictions)
    with pytest.raises(ValueError, match='case'):
        m.check_prediction_keys({'augmented20': common})


def test_real_fit_and_disk_export_are_invariant_to_unread_final_year_targets(tmp_path, monkeypatch):
    """只替换来源验收层，实际秩、滚动拟合、成熟过滤和磁盘导出均运行。"""
    m = module(); rng = np.random.default_rng(10231)
    from quant_research.factors.economic_combinations import ALL_FACTORS
    features, context, labels = [], [], []
    for year in range(2018, 2027):
        day = pd.Timestamp(year, 6, 1); values = rng.normal(size=(60, 20))
        for i in range(60):
            symbol = f'S{i:04d}'
            context.append(dict(forecast_date=day, symbol=symbol, cohort_eligible=True))
            labels.append(dict(forecast_date=day, symbol=symbol, horizon=20, status='ok', matured=True,
                label_end=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=30),
                gross_return=values[i, 16] + .1 * values[i, 0]))
            for j, factor in enumerate(ALL_FACTORS):
                features.append(dict(forecast_date=day, symbol=symbol, factor_id=factor,
                    value=values[i, j], feature_status='ok', feature_eligible=True,
                    available_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(hours=16),
                    decision_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=1)))
    f, c, y = pd.DataFrame(features), pd.DataFrame(context), pd.DataFrame(labels)
    path = tmp_path / 'synthetic-labels.parquet'; y.to_parquet(path, index=False)
    monkeypatch.setattr(m, 'load_release', lambda _: None)
    monkeypatch.setattr(m, 'load_predictors', lambda a, b, binding, engine: (engine.prepare(f, c), [path]))
    monkeypatch.setattr(m, 'data_path', lambda _: tmp_path)
    plan = json.loads((ROOT / 'studies/factor-research/economic-net-plan.json').read_text())
    plan_path = tmp_path / 'synthetic-plan.json'; plan_path.write_text(json.dumps(plan))
    first = m.generate(tmp_path, tmp_path, tmp_path / 'one', plan, plan_path=plan_path)
    y.loc[y.forecast_date.ge('2026-01-01'), 'gross_return'] = 1e12
    y.to_parquet(path, index=False)
    second = m.generate(tmp_path, tmp_path, tmp_path / 'two', plan, plan_path=plan_path)
    assert len(first['folds']) == 20 and first['outer_targets_scored'] is False
    assert first['folds'] == second['folds']
    for name in m.CASES:
        a = pd.read_parquet(tmp_path / 'one' / (name + '.parquet'))
        b = pd.read_parquet(tmp_path / 'two' / (name + '.parquet'))
        assert len(a) == 240 and set(a.outer_year) == {2023, 2024, 2025, 2026}
        pd.testing.assert_frame_equal(a, b)
