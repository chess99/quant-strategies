"""经济输入全网格；不读取标签、IC或策略收益。"""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def module():
    spec = importlib.util.spec_from_file_location(
        'economic_panel_materialization_test',
        ROOT / 'studies/factor-research/build_economic_panel.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def source_row(api, period, ann, value, **changes):
    row = dict(ts_code='000651.SZ', end_date=period, ann_date=ann, f_ann_date=ann,
               report_type='1', comp_type='1', update_flag='0')
    if api == 'balancesheet':
        row['total_assets'] = value
    else:
        row.update(n_cashflow_act=value, net_profit=None)
    row.update(changes)
    return row


def raw_rows(api):
    return [source_row(api, '20190331', '20190425', 800 if api == 'balancesheet' else -20),
            source_row(api, '20191231', '20200320', 1000 if api == 'balancesheet' else 80),
            source_row(api, '20200331', '20200425', 1200 if api == 'balancesheet' else 30)]


def context(symbol, days, *, ordinary=True):
    return pd.DataFrame(dict(symbol=symbol, forecast_date=days, ordinary_a_share=ordinary,
                             historical_member=True, cohort_eligible=ordinary,
                             instrument_scope='ordinary_a_share' if ordinary else 'cdr'))


def income(symbol, days, *, period='20200331'):
    frame = pd.DataFrame(dict(symbol=symbol, observation_date=days,
                              known_disclosed_period=pd.Timestamp(period)))
    for field, value in [('net_income_ttm', 100), ('gross_profit_ttm', 400),
                         ('total_market_cap', 2000)]:
        frame[field] = value
        frame[field + '__status'] = 'ok'
        frame[field + '__available_at'] = (days.tz_localize('Asia/Shanghai')
                                           + pd.Timedelta(hours=16))
    return frame


def write_collection(m, directory, *, failure=None):
    directory.mkdir()
    (directory / 'cache').mkdir()
    nodes = []
    for symbol in ['SZ000651', 'SH600519']:
        for api in m.FIELDS:
            for kind in ['1', '4', '5']:
                public = dict(api_name=api, params=dict(ts_code=m.ts_code(symbol),
                    start_date='20130101', end_date='20261023', report_type=kind),
                    fields=','.join(m.FIELDS[api]))
                key = m.request_id(public)
                node = dict(request_id=key, public=public, parent=None, root=key,
                            state='queued', children=[])
                if symbol == 'SZ000651':
                    rows = raw_rows(api) if kind == '1' else []
                    status = 'success' if rows else 'empty'
                    if failure and (api, kind) == failure:
                        status = 'http_error'
                        rows = []
                    response = dict(public, response_fields=list(m.FIELDS[api]),
                                    items=[[row.get(f) for f in m.FIELDS[api]] for row in rows],
                                    status=status)
                    path = directory / 'cache' / (key + '.json')
                    path.write_text(json.dumps(response))
                    node.update(state='failed' if status == 'http_error' else 'complete',
                                status=status, response_sha256=m.file_hash(path))
                nodes.append(node)
    (directory / 'request-windows.json').write_text(json.dumps(nodes))
    return nodes


def write_initial(m, directory):
    directory.mkdir()
    days = pd.DatetimeIndex(['2020-04-30', '2020-05-29'])
    partitions = []
    for symbol in ['SZ000651', 'SH600519']:
        base = directory / 'partitions' / ('symbol=' + symbol)
        base.mkdir(parents=True)
        artifacts = {}
        for name, frame in [('financial', income(symbol, days)), ('context', context(symbol, days))]:
            path = base / (name + '.parquet')
            frame.to_parquet(path, index=False)
            artifacts[name] = dict(path=str(path.relative_to(directory)), sha256=m.file_hash(path), rows=2)
        # Labels are deliberately invalid: this entry must never read outcomes.
        (base / 'labels.parquet').write_text('do not read outcomes')
        partitions.append(dict(symbol=symbol, artifacts=artifacts))
    summary = dict(run_signature='synthetic-accepted-inputs', requested_symbols=2,
                   observations=2, context_rows=4, partitions=partitions,
                   observation_grid=dict(first=days[0].isoformat(), last=days[-1].isoformat(),
                                         source_end='2026-10-23T00:00:00'))
    (directory / 'summary.json').write_text(json.dumps(summary))
    accepted = directory / 'acceptance.json'
    accepted.write_text(json.dumps(dict(passed=True, summary_sha256=m.file_hash(directory / 'summary.json'),
        run_signature=summary['run_signature'], scope=dict(requested_symbols=2, observations=2))))
    return accepted


def test_full_grid_keeps_uncollected_issuer_and_separates_request_absence_from_economic_failure(tmp_path):
    m = module()
    initial, collection, output = [tmp_path / x for x in ['initial', 'collection', 'output']]
    acceptance = write_initial(m, initial)
    write_collection(m, collection)
    result = m.materialize(initial, collection, output, acceptance=acceptance,
                           expected_run_signature='synthetic-accepted-inputs', correction_notices=[])
    assert result['requested_symbols'] == 2 and result['observations'] == 2
    assert result['input_rows'] == 4 and result['factor_rows'] == 16
    assert result['computed_ic'] is False and result['computed_strategy_returns'] is False
    assert result['request_coverage']['complete_six_request_symbols'] == 1
    assert result['request_coverage']['uncollected_symbols'] == 1
    assert result['request_coverage']['by_api_report_type']['cashflow:5']['empty'] == 1
    assert result['request_coverage']['by_api_report_type']['cashflow:5']['unattempted'] == 1
    good = pd.read_parquet(output / 'partitions/symbol=SZ000651/factors.parquet')
    bad = pd.read_parquet(output / 'partitions/symbol=SH600519/factors.parquet')
    assert good.status.eq('ok').all()
    expected = {'asset_growth_yoy': .5, 'gross_profit_to_assets': 1/3,
                'cashflow_yield_ttm': .065, 'accruals_to_assets': -.03}
    for factor, value in expected.items():
        assert np.allclose(good.loc[good.factor_id.eq(factor), 'value'], value)
    raw_cash = pd.read_parquet(output / 'partitions/symbol=SZ000651/raw-cashflow.parquet')
    assert raw_cash.net_profit.isna().all() and raw_cash.n_cashflow_act.tolist() == [-20, 80, 30]
    assert len(bad) == 8 and bad.value.isna().all()
    assert not bad.status.eq('ok').any()
    assert result['full_financial_history_certified'] is False
    assert result['statistics_released'] is False
    assert result['request_coverage']['legacy_cashflow_range_nonconforming_responses'] == 3


def test_projection_preserves_identical_duplicates_null_auxiliary_fields_and_real_conflicts():
    m = module()
    public = dict(api_name='balancesheet', params=dict(ts_code='000651.SZ', report_type='1',
        start_date='20130101', end_date='20261023'), fields=','.join(m.FIELDS['balancesheet']))
    rows = raw_rows('balancesheet')
    rows += [deepcopy(rows[-1]), dict(rows[-1], total_assets=1300)]
    response = dict(public, status='success', response_fields=list(m.FIELDS['balancesheet']),
                    items=[[r[f] for f in m.FIELDS['balancesheet']] for r in rows])
    projected = m.project_response(response, public, m.request_id(public))
    assert len(projected) == 5
    assert len({r['source_record_id'] for r in projected}) == 5
    assert projected[-2]['total_assets'] == 1200 and projected[-1]['total_assets'] == 1300
    panel = m.build_symbol('SZ000651', pd.DatetimeIndex(['2020-04-30']),
        {'balancesheet': projected, 'cashflow': raw_rows('cashflow')},
        income('SZ000651', pd.DatetimeIndex(['2020-04-30'])),
        context('SZ000651', pd.DatetimeIndex(['2020-04-30'])), [])
    values = panel['inputs']
    assert values.iloc[0]['total_assets__status'] == 'conflicting_versions'
    assert pd.isna(values.iloc[0]['total_assets'])
    assert len(panel['raw_balancesheet']) == 5


def test_known_income_disclosure_and_correction_prevent_stale_asset_fallback():
    m = module(); days = pd.DatetimeIndex(['2020-04-30'])
    rows = {'balancesheet': raw_rows('balancesheet')[:2], 'cashflow': raw_rows('cashflow')[:2]}
    panel = m.build_symbol('SZ000651', days, rows, income('SZ000651', days), context('SZ000651', days), [])
    row = panel['inputs'].iloc[0]
    assert row.known_disclosed_period == pd.Timestamp('2020-03-31')
    assert row.total_assets__status == 'unrecoverable_disclosed_period' and pd.isna(row.total_assets)
    correction = dict(statement='balancesheet', ts_code='000651.SZ', end_date='20200331',
        ann_date='20200428', fields=['total_assets'], source_ref='https://example.org/correction')
    rows['balancesheet'] = raw_rows('balancesheet')
    rows['cashflow'] = raw_rows('cashflow')
    panel = m.build_symbol('SZ000651', days, rows, income('SZ000651', days),
                           context('SZ000651', days), [correction])
    assert panel['inputs'].iloc[0].total_assets__status == 'unrecoverable_disclosed_period'


def test_financial_company_and_nonordinary_instrument_cannot_become_fittable():
    m = module(); days = pd.DatetimeIndex(['2020-04-30'])
    rows = {api: [dict(r, comp_type='2') for r in raw_rows(api)] for api in m.FIELDS}
    panel = m.build_symbol('SZ000651', days, rows, income('SZ000651', days), context('SZ000651', days), [])
    assert panel['factors'].status.eq('unsupported_company_type').all()
    ordinary_rows = {api: raw_rows(api) for api in m.FIELDS}
    panel = m.build_symbol('SZ000651', days, ordinary_rows, income('SZ000651', days),
                           context('SZ000651', days, ordinary=False), [])
    assert panel['factors'].status.eq('unsupported_instrument_units').all()
    assert panel['factors'].value.isna().all()


def test_collection_hash_tamper_and_response_identity_mismatch_fail_closed(tmp_path):
    m = module(); directory = tmp_path / 'collection'; nodes = write_collection(m, directory)
    key = nodes[0]['request_id']; path = directory / 'cache' / (key + '.json')
    saved = json.loads(path.read_text()); saved['items'][0][0] = '600519.SH'
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='hash'):
        m.load_collection(directory, ['SZ000651', 'SH600519'])
    with pytest.raises(ValueError, match='identity'):
        m.project_response(saved, nodes[0]['public'], key)


def test_failed_empty_and_unattempted_requests_remain_distinct(tmp_path):
    m = module(); directory = tmp_path / 'collection'; write_collection(m, directory, failure=('cashflow', '1'))
    source = m.load_collection(directory, ['SZ000651', 'SH600519'])
    group = source['coverage']['by_api_report_type']
    assert group['cashflow:1']['http_error'] == 1 and group['cashflow:1']['unattempted'] == 1
    assert group['cashflow:4']['empty'] == 1 and group['cashflow:4']['unattempted'] == 1
    assert not source['rows']['SZ000651']['cashflow']


def test_accepted_income_hash_and_exact_symbol_date_grid_are_mandatory(tmp_path):
    m = module(); initial = tmp_path / 'initial'; acceptance = write_initial(m, initial)
    with pytest.raises(ValueError, match='signature'):
        m.load_initial(initial, acceptance, expected_run_signature='different')
    accepted = m.load_initial(initial, acceptance, expected_run_signature='synthetic-accepted-inputs')
    path = initial / accepted['partitions'][0]['artifacts']['financial']['path']
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='hash'):
        m.read_initial_partition(initial, accepted['partitions'][0], None)
    days = pd.DatetimeIndex(['2020-04-30', '2020-05-29'])
    with pytest.raises(ValueError, match='grid'):
        m.build_symbol('SZ000651', days, {api: [] for api in m.FIELDS},
                       income('SZ000651', days[:1]), context('SZ000651', days), [])


def test_existing_output_is_not_silently_replaced_and_no_outcomes_are_required(tmp_path):
    m = module(); output = tmp_path / 'output'; output.mkdir(); (output / 'existing').write_text('keep')
    with pytest.raises(ValueError, match='existing'):
        m.materialize(tmp_path/'absent', tmp_path/'absent', output,
                      acceptance=tmp_path/'absent', expected_run_signature='none', correction_notices=[])
    assert (output / 'existing').read_text() == 'keep'
