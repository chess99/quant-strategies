import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / 'h2_data.py'


@pytest.fixture
def h2():
    spec = importlib.util.spec_from_file_location('personal_h2_data', PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload(rows, mode='raw', symbol='sh513100'):
    return {'code': 0, 'data': {symbol: {'day' if mode == 'raw' else 'qfqday': rows}}}


def review(symbol='SH513100'):
    return {symbol: {
        'listing_date': '2013-05-15', 'listing_verified': True,
        'listing_source_url': 'https://www.gtfund.com/listing.html',
        'coverage_start': '2022-01-12', 'coverage_end': '2022-01-14',
        'cash_actions_complete': True, 'share_actions_complete': True,
        'volume_unit_verified': True,
        'volume_source_url': 'https://www.sse.com.cn/units.html',
        'source_urls': ['https://www.gtfund.com/actions.html'], 'events': []}}


def frames(h2, closes=(10., 10.), qfq=(10., 10.)):
    dates = ['2022-01-12', '2022-01-14']
    raw_rows = [[d, str(c), str(c), str(c), str(c), '100'] for d, c in zip(dates, closes)]
    adj_rows = [[d, str(c), str(c), str(c), str(c), '100'] for d, c in zip(dates, qfq)]
    return (h2.parse_tencent(payload(raw_rows), 'SH513100', 'raw'),
            h2.parse_tencent(payload(adj_rows, 'qfq'), 'SH513100', 'qfq'))


def audit(h2, raw, signal, actions_review=None, calendar=None):
    return h2.audit_asset('SH513100', raw, signal, actions_review or review(),
                          start='2022-01-12', end='2022-01-14',
                          calendar=calendar or ['2022-01-12', '2022-01-14'])


def test_pool_is_frozen_and_bond_is_only_extra(h2):
    assert len(h2.H2_POOL) == 13
    assert set(h2.DATA_SYMBOLS) == set(h2.H2_POOL) | {'SH511010'}
    assert h2.H2_POOL[0] == 'SH518880'
    assert 'SZ159740' in h2.H2_POOL


def test_original_execution_prices_and_units_stay_separate_from_signal(h2):
    raw, signal = frames(h2, closes=(10., 10.), qfq=(2., 2.))
    assert list(raw.close) == [10., 10.]
    assert list(raw.volume) == [10000., 10000.]
    assert list(signal.signal_close) == [2., 2.]
    assert 'close' not in signal.columns
    assert 'signal_close' not in raw.columns
    assert 'amount' not in raw.columns


def test_raw_parser_never_falls_back_to_adjusted_payload(h2):
    with pytest.raises(h2.InputError, match='day'):
        h2.parse_tencent(payload([['2022-01-12', '2', '2', '2', '2', '100']], 'qfq'),
                          'SH513100', 'raw')


@pytest.mark.parametrize('rows', [[], [['2022-01-12', 'nan', '2', '2', '2', '100']],
                                  [['2022-01-12', '2', '2', '1', '2', '100']],
                                  [['2022-01-12', '2', '2', '2', '2', '-1']]])
def test_empty_or_invalid_quotes_raise_instead_of_becoming_empty_data(h2, rows):
    with pytest.raises(h2.InputError):
        h2.parse_tencent(payload(rows), 'SH513100', 'raw')


def test_conflicting_duplicate_prices_are_rejected(h2):
    rows = [['2022-01-12', '2', '2', '2', '2', '100'],
            ['2022-01-12', '3', '3', '3', '3', '100']]
    with pytest.raises(h2.InputError, match='conflict'):
        h2.parse_tencent(payload(rows), 'SH513100', 'raw')


def test_unreviewed_action_history_is_not_zero_dividends(h2):
    raw, signal = frames(h2)
    result = h2.audit_asset('SH513100', raw, signal, {}, start='2022-01-12',
                            end='2022-01-14', calendar=['2022-01-12', '2022-01-14'])
    assert not result['confirmation_ready']
    assert any('review' in problem for problem in result['blocking_reasons'])
    with pytest.raises(h2.InputError):
        h2.assert_confirmation_ready({'confirmation_ready': False})


def test_documented_one_to_five_split_is_explicit_not_price_inference(h2):
    raw, signal = frames(h2, closes=(10., 2.), qfq=(2., 2.))
    info = review()
    info['SH513100']['events'] = [{
        'action_type': 'split', 'record_date': '2022-01-12',
        'action_date': '2022-01-13', 'tradable_date': '2022-01-14',
        'share_multiplier': 5., 'source_url': 'https://www.gtfund.com/split.html',
        'verified': True}]
    result = audit(h2, raw, signal, info)
    assert result['confirmation_ready'], result
    actions = h2.reviewed_actions('SH513100', info)
    assert actions.iloc[0].share_multiplier == 5.
    assert str(actions.iloc[0].action_date.date()) == '2022-01-13'


def test_unexplained_split_jump_blocks_and_is_never_auto_repaired(h2):
    raw, signal = frames(h2, closes=(10., 2.), qfq=(2., 2.))
    result = audit(h2, raw, signal)
    assert not result['confirmation_ready']
    assert any('adjustment' in problem for problem in result['blocking_reasons'])
    assert raw.close.iloc[-1] == 2.


def test_cash_dividend_requires_actual_payment_date(h2):
    info = review()
    info['SH513100']['events'] = [{'action_type': 'cash_dividend',
                                  'action_date': '2022-01-14', 'cash_per_share': .1,
                                  'verified': True, 'source_url': 'https://www.gtfund.com/div.html'}]
    with pytest.raises(h2.InputError, match='pay_date'):
        h2.reviewed_actions('SH513100', info)


def test_missing_calendar_and_signal_day_mismatch_block_confirmation(h2):
    raw, signal = frames(h2)
    result = h2.audit_asset('SH513100', raw, signal, review(),
                            start='2022-01-12', end='2022-01-14', calendar=None)
    assert not result['confirmation_ready']
    result = audit(h2, raw, signal.iloc[:1])
    assert not result['confirmation_ready']


def test_missing_trade_date_is_not_silently_filled(h2):
    raw, signal = frames(h2)
    result = audit(h2, raw, signal, calendar=['2022-01-12', '2022-01-13', '2022-01-14'])
    assert not result['confirmation_ready']
    assert result['missing_calendar_dates'] == ['2022-01-13']


def test_official_halt_can_explain_split_day_without_synthetic_bar(h2):
    raw, signal = frames(h2, closes=(10., 2.), qfq=(2., 2.))
    info = review()
    info['SH513100']['events'] = [{'action_type': 'split', 'action_date': '2022-01-13',
                                  'share_multiplier': 5., 'verified': True,
                                  'source_url': 'https://www.gtfund.com/split.html'}]
    info['SH513100']['nontrading_dates'] = [
        {'date': '2022-01-13', 'verified': True, 'source_url': 'https://www.gtfund.com/halt.html'}]
    result = audit(h2, raw, signal, info, ['2022-01-12', '2022-01-13', '2022-01-14'])
    assert result['confirmation_ready'], result
    assert len(raw) == 2


def test_unknown_dividend_page_layout_is_error_not_no_dividend(h2):
    with pytest.raises(h2.InputError):
        h2.parse_action_candidates('<html>Access denied</html>', 'SH513100')


def test_recognized_no_dividend_is_only_unverified_candidate(h2):
    result = h2.parse_action_candidates('<html>暂无分红信息</html>', 'SH513100')
    assert result['candidate_events'] == []
    assert result['status'] == 'retrieved-unverified'
    assert not result['complete']


def test_download_failure_is_recorded_and_never_writes_zero_actions(h2, tmp_path, monkeypatch):
    monkeypatch.setattr(h2, 'DATA_SYMBOLS', ('SH513100',))

    def failed(url):
        raise OSError('provider unavailable')

    result = h2.collect_inputs(tmp_path, '2022-01-12', '2022-01-14', transport=failed)
    assert not result['confirmation_ready']
    assert result['assets'][0]['download_errors']
    assert not (tmp_path / 'SH513100' / 'actions.csv').exists()
    assert (tmp_path / 'audit.json').is_file()
    assert (tmp_path / 'effective-review.json').is_file()


def test_cache_is_reusable_without_network_and_bound_to_query(h2, tmp_path):
    calls = []

    def transport(url):
        calls.append(url)
        return json.dumps({'ok': True}).encode()

    first = h2.cached_get(tmp_path, 'https://example.test/?code=1', transport)
    second = h2.cached_get(tmp_path, 'https://example.test/?code=1',
                           lambda url: pytest.fail('cache should prevent network'))
    h2.cached_get(tmp_path, 'https://example.test/?code=2', transport)
    assert first == second
    assert len(calls) == 2


def test_raw_tencent_query_keeps_required_empty_adjustment_field(h2):
    assert h2.tencent_url('SH513100', '2022-01-01', '2022-12-31', 'raw').endswith('640,')
    assert h2.tencent_url('SH513100', '2022-01-01', '2022-12-31', 'qfq').endswith('640,qfq')


def test_sina_cumulative_actions_preserve_unknown_split_effective_date(h2):
    data = {'total': 3, 'data': [
        {'d': '2022-01-14', 'f': '1', 's': '5', 'u': '.1'},
        {'d': '2021-01-10', 'f': '1', 's': '1', 'u': '.1'},
        {'d': '1900-01-01', 'f': '1', 's': '1', 'u': '0'}]}
    result = h2.parse_sina_actions('var sh513100hfq=' + json.dumps(data) + '\n/* comment */', 'SH513100')
    assert result['cash_events'][0]['cash_per_share'] == .1
    assert result['share_change_candidates'][0]['share_multiplier'] == 5.
    assert result['share_change_candidates'][0]['first_adjusted_trade_date'] == '2022-01-14'
    assert 'action_date' not in result['share_change_candidates'][0]


def test_sina_bad_or_incomplete_response_is_not_no_actions(h2):
    for text in ['Access denied', 'var x={"total":2,"data":[]}']:
        with pytest.raises(h2.InputError):
            h2.parse_sina_actions(text, 'SH513100')


def test_two_source_cash_crosscheck_accepts_matching_b_grade_without_pdf_per_event(h2):
    first = {'candidate_events': [{'action_type': 'cash_dividend', 'action_date': '2022-01-14',
                                  'cash_per_share': .1, 'pay_date': '2022-01-17'}]}
    second = {'cash_events': [{'action_date': '2022-01-14', 'cash_per_share': .1}],
              'share_change_candidates': []}
    result = h2.crosscheck_actions('SH513100', first, second)
    assert result['cash_actions_complete']
    assert result['events'][0]['crosschecked']
    assert h2.reviewed_actions('SH513100', {'SH513100': result}).cash_per_share.iloc[0] == .1
    second['cash_events'][0]['cash_per_share'] = .2
    assert not h2.crosscheck_actions('SH513100', first, second)['cash_actions_complete']


def test_total_return_signal_is_rebuilt_from_documented_actions_not_qfq(h2):
    raw, _ = frames(h2, closes=(10., 9.9), qfq=(3., 4.))
    info = review()
    info['SH513100']['events'] = [{'action_type': 'cash_dividend',
                                  'action_date': '2022-01-14', 'pay_date': '2022-01-17',
                                  'cash_per_share': .1, 'verified': True,
                                  'source_url': 'https://www.gtfund.com/div.html'}]
    actions = h2.reviewed_actions('SH513100', info)
    signal = h2.total_return_signal(raw, actions)
    assert signal.signal_close.tolist() == pytest.approx([10., 10.])
    assert raw.close.tolist() == [10., 9.9]


def test_truncated_calendar_and_prices_cannot_hide_missing_early_period(h2):
    raw, signal = frames(h2)
    result = audit(h2, raw.iloc[1:], signal.iloc[1:], calendar=['2022-01-14'])
    assert not result['confirmation_ready']
    assert any('calendar' in problem for problem in result['blocking_reasons'])


def test_identity_qfq_response_requires_explicit_opt_in_and_no_actions(h2):
    data = payload([['2022-01-12', '10', '10', '10', '10', '100'],
                    ['2022-01-14', '10', '10', '10', '10', '100']])
    with pytest.raises(h2.InputError):
        h2.parse_tencent(data, 'SH513100', 'qfq')
    signal = h2.parse_tencent(data, 'SH513100', 'qfq', allow_identity=True)
    raw = h2.parse_tencent(data, 'SH513100', 'raw')
    assert audit(h2, raw, signal)['confirmation_ready']
    info = review()
    info['SH513100']['events'] = [{'action_type': 'cash_dividend',
                                  'action_date': '2022-01-14', 'pay_date': '2022-01-17',
                                  'cash_per_share': .001, 'verified': True,
                                  'source_url': 'https://www.gtfund.com/div.html'}]
    assert not audit(h2, raw, signal, info)['confirmation_ready']


def test_additive_qfq_is_not_required_to_equal_total_return_daily_changes(h2):
    raw, signal = frames(h2, closes=(10., 12.), qfq=(8., 10.))
    info = review()
    info['SH513100']['events'] = [{'action_type': 'cash_dividend',
                                  'action_date': '2022-02-14', 'pay_date': '2022-02-17',
                                  'cash_per_share': 2., 'verified': True,
                                  'source_url': 'https://www.gtfund.com/div.html'}]
    result = audit(h2, raw, signal, info)
    assert result['confirmation_ready'], result


def test_sina_normalization_keeps_original_shares_and_amount(h2):
    frame = h2.normalize_sina_history([{'date': '2026-11-12T00:00:00.000Z', 'open': 2.,
        'high': 2.1, 'low': 1.9, 'close': 2., 'volume': 1234567, 'amount': 2469134}], 'SH513100')
    assert frame.volume.iloc[0] == 1234567
    assert frame.amount.iloc[0] == 2469134
    assert frame.trade_date.iloc[0] == pd.Timestamp('2026-11-12')


def test_sina_decoder_rejects_unreviewed_code(h2):
    with pytest.raises(h2.InputError, match='decoder'):
        h2.decode_sina_history(b'var x="example";', 'SH513100', 'function d(x){return []}')


def test_raw_qfq_comparison_can_explicitly_exclude_single_source_warmup(h2):
    raw, signal = frames(h2)
    result = h2.audit_asset('SH513100', raw, signal.iloc[1:], review(),
                            start='2022-01-12', end='2022-01-14',
                            calendar=['2022-01-12', '2022-01-14'],
                            crosscheck_start='2022-01-14')
    assert result['confirmation_ready'], result
    assert result['independent_price_crosscheck_start'] == '2022-01-14'


def test_eastmoney_raw_warmup_keeps_raw_prices_shares_and_real_amount(h2):
    frame = h2.parse_eastmoney({'rc': 0, 'data': {'code': '513100',
        'klines': ['2013-05-15,0.990,0.997,0.999,0.989,877116,87379278.000,1,0,0,0']}}, 'SH513100')
    assert frame.close.iloc[0] == .997
    assert frame.volume.iloc[0] == 87711600
    assert frame.amount.iloc[0] == 87379278


def test_eastmoney_error_response_cannot_be_no_quote_evidence(h2):
    for data in [{'rc': 1, 'data': None}, {'rc': 0, 'data': None}]:
        with pytest.raises(h2.InputError):
            h2.parse_eastmoney(data, 'SH513100')


def test_review_overlay_preserves_cash_crosscheck_and_provider_no_quote_evidence(h2):
    base = {'events': [{'action_type': 'cash_dividend', 'action_date': '2022-01-14'}],
            'nontrading_dates': [{'date': '2021-05-28', 'evidence_grade': 'C'},
                                 {'date': '2013-12-23', 'evidence_grade': 'C'}]}
    extra = {'events': [{'action_type': 'split', 'action_date': '2021-05-28'}],
             'nontrading_dates': [{'date': '2021-05-28', 'evidence_grade': 'A'}]}
    result = h2.merge_review(base, extra)
    assert len(result['events']) == 2
    assert len(result['nontrading_dates']) == 2
    assert result['nontrading_dates'][0]['evidence_grade'] == 'A'
