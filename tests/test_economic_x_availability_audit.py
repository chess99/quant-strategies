import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SPEC = importlib.util.spec_from_file_location('x_availability_audit',
    Path(__file__).parents[1]/'studies/factor-research/audit_economic_x_availability.py')
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_report_type_tokens_are_exact_and_unknowns_remain_explicit():
    assert AUDIT.report_tokens('1+5') == {'1','5'}
    assert AUDIT.report_tokens('4') == {'4'}
    assert AUDIT.report_tokens(None) == set()
    assert AUDIT.report_tokens('timing-only') == set()
    assert AUDIT.report_tokens('15') == set()
    assert AUDIT.report_tokens('1+15') == set()


def trace(component='current', kind='1', status='ok', statement='income'):
    return dict(component=component,selected_report_type=kind,status=status,statement=statement,
        evidence_kind='recovered-income-version',field_statuses=json.dumps({
            'parent_profit_ttm':'ok','net_income_ttm':'ok','revenue_ttm':'ok','cogs_ttm':'ok',
            'operating_profit_ttm':'ok'}))


def financial(period='2020-12-31'):
    return {'known_disclosed_period':pd.Timestamp(period), **{
        name+'__status':'ok' for name in ['parent_profit_ttm','net_income_ttm','revenue_ttm',
            'cogs_ttm','gross_profit_ttm','operating_profit_ttm','total_market_cap']}}


def test_recovered_income_kind_does_not_imply_type5_and_annual_uses_current_only():
    rows = [trace('current','1'),trace('prior_annual','5'),trace('prior_same_quarter','4')]
    deps = AUDIT.income_dependencies(['parent_profit_ttm'], financial(), rows)
    assert len(deps) == 1 and deps[0]['component'] == 'current'
    assert AUDIT.dependency_flags(deps)['any_type5'] is False
    assert AUDIT.dependency_flags(deps)['any_type1'] is True


def test_interim_uses_three_actual_components_mixed_type5_and_reuses_fields_once():
    rows = [trace('current','1+5'),trace('prior_annual','4'),trace('prior_same_quarter','1')]
    deps = AUDIT.income_dependencies(['gross_profit_ttm','revenue_ttm'], financial('2020-09-30'),rows)
    assert len(deps) == 3
    assert all(d['fields'] == 'cogs_ttm+revenue_ttm' for d in deps)
    flags = AUDIT.dependency_flags(deps)
    assert flags['any_type5'] and flags['mixed_selected_type']


def test_timing_only_selected_type1_is_not_a_usable_amount_dependency():
    rows=[dict(trace(),evidence_kind='timing-only-disclosure')]
    deps=AUDIT.income_dependencies(['parent_profit_ttm'],financial(),rows)
    flags=AUDIT.dependency_flags(deps)
    assert flags['unresolved_dependency'] and not flags['any_type1']


def test_income_blocked_or_period_mismatch_is_not_synthesized_as_a_selected_version():
    f=financial();f['gross_profit_ttm__status']='unsupported_company_type'
    deps=AUDIT.income_dependencies(['gross_profit_ttm'],f,[trace()])
    assert len(deps)==1 and deps[0]['status']=='unsupported_company_type'
    assert deps[0]['selected_report_type']=='unknown'
    deps=AUDIT.income_dependencies(['net_income_ttm'],financial(),[trace()],
        required_period=pd.Timestamp('2021-03-31'))
    assert deps[0]['status']=='inconsistent_report_periods'
    assert AUDIT.dependency_flags(deps)['unresolved_dependency']


def test_nonfinancial_ag_and_cfo_have_only_actual_formula_dependencies():
    assert AUDIT.FACTOR_FIELDS['asset_growth_yoy']==('total_assets','total_assets_lag4q')
    assert AUDIT.FACTOR_FIELDS['cashflow_yield_ttm']==('operating_cashflow_ttm','total_market_cap')
    for name in ['amount_level_20','return_63']:
        assert name not in AUDIT.FACTOR_FIELDS
    bs=[trace('current','1',statement='balancesheet'),trace('lag4q','5',statement='balancesheet')]
    cf=[trace('current','4',statement='cashflow')]
    parts={'financial':financial(),'income_lineage':[trace()],
        'economic_period':pd.Timestamp('2020-12-31'),'economic_lineage':bs+cf}
    assert {d['statement'] for d in AUDIT.factor_dependencies('asset_growth_yoy',parts)}=={'balancesheet'}
    assert {d['statement'] for d in AUDIT.factor_dependencies('cashflow_yield_ttm',parts)}=={'cashflow'}
    assert AUDIT.factor_dependencies('return_63',parts)==[]


def test_missing_patterns_are_mutually_exclusive_and_keep_all_requested_sets():
    states={'a':pd.Series(['ok','blocked','blocked'],index=['S1','S2','S3']),
            'b':pd.Series(['ok','ok','missing'],index=['S1','S2','S3'])}
    eligible=pd.DataFrame({'a':[True,False,False],'b':[True,True,False]},index=['S1','S2','S3'])
    old=pd.Series([True,True,True],index=eligible.index)
    patterns=AUDIT.loss_patterns(old,eligible,states)
    assert sum(patterns.values())==3
    assert patterns['[]']==1
    assert patterns['[["a","blocked"]]']==1
    assert patterns['[["a","blocked"],["b","missing"]]']==1


def test_ineligible_status_ok_has_an_explicit_nonfinite_or_time_reason():
    f=pd.DataFrame(dict(value=[1,np.nan,2],status='ok',
        available_at=[pd.Timestamp('2020-01-02',tz='Asia/Shanghai')]*2+
                      [pd.Timestamp('2020-01-04',tz='Asia/Shanghai')],
        decision_at=pd.Timestamp('2020-01-03',tz='Asia/Shanghai')))
    flags,reasons=AUDIT.eligibility(f,'status')
    assert flags.tolist()==[True,False,False]
    assert reasons.tolist()==['ok','nonfinite_value','not_available']


def test_default_entry_does_not_read_any_inputs(monkeypatch,capsys):
    def fail(*args,**kwargs):raise AssertionError('default entry opened an input')
    monkeypatch.setattr(AUDIT,'run',fail)
    AUDIT.main([])
    assert json.loads(capsys.readouterr().out)['status']=='interface-only-no-input-read'


def test_x_reader_refuses_labels_before_opening_path(tmp_path):
    with pytest.raises(ValueError,match='X allowlist'):
        AUDIT.read_x(tmp_path,{'path':'labels.parquet','sha256':'x','rows':1},'labels')


def test_proof_cross_source_mismatch_rejected_before_partition_reads():
    initial={'run_signature':'i','requested_symbols':1403,'observations':107}
    acceptance={'passed':True,'run_signature':'i','summary_sha256':'ih','verifier_sha256':'iv'}
    economic={'run_signature':'e','requested_symbols':1403,'observations':107,
        'versions':{'initial_summary_sha256':'wrong','initial_acceptance_sha256':'ia','initial_run_signature':'i'}}
    proof={'passed':True,'status':'passed-input-arithmetic-time-and-grid','run_signature':'e',
        'summary_sha256':'eh','input_binding_sha256':'ib','verifier_sha256':'ev',
        'source_summaries':{'initial_summary_sha256':'ih','initial_acceptance_sha256':'ia'}}
    hashes=dict(initial_summary='ih',initial_acceptance='ia',initial_verifier='iv',economic_summary='eh',
        economic_binding='ib',economic_verifier='ev')
    with pytest.raises(ValueError,match='initial source binding'):
        AUDIT.check_proofs(initial,acceptance,economic,proof,hashes,expected_initial='i',expected_economic='e')


@pytest.mark.parametrize('target',['initial','economic','proof','initial/child','.'])
def test_output_input_or_proof_overlap_is_rejected_before_any_input_read(tmp_path,target,monkeypatch):
    def fail(*args,**kwargs):raise AssertionError('input read before rejecting output')
    monkeypatch.setattr(AUDIT,'sha',fail)
    with pytest.raises(ValueError,match='overlaps protected'):
        AUDIT.run(tmp_path/'initial',tmp_path/'economic',tmp_path/'proof/acceptance.json',tmp_path/target)


def test_initial_acceptance_run_identity_must_match_summary():
    initial={'run_signature':'i'};economic={'run_signature':'e'}
    accepted={'passed':True,'run_signature':'another','summary_sha256':'ih','verifier_sha256':'iv'}
    with pytest.raises(ValueError,match='initial independent acceptance'):
        AUDIT.check_proofs(initial,accepted,economic,{},dict(initial_summary='ih',initial_verifier='iv'),
            expected_initial='i',expected_economic='e')


def proof_fixture(timing=False):
    initial=dict(run_signature='i',requested_symbols=1403,observations=107)
    accepted=dict(passed=True,run_signature='i',summary_sha256='ih',verifier_sha256='iv')
    economic=dict(run_signature='e',requested_symbols=1403,observations=107,versions=dict(
        initial_summary_sha256='ih',initial_acceptance_sha256='ia',initial_run_signature='i'))
    proof=dict(passed=True,status='passed-input-arithmetic-time-and-grid',run_signature='e',
        summary_sha256='eh',input_binding_sha256='ib',verifier_sha256='ev',
        source_summaries=dict(initial_summary_sha256='ih',initial_acceptance_sha256='ia'),
        read_label_tables=False,computed_strategy_returns=False)
    hashes=dict(initial_summary='ih',initial_acceptance='ia',initial_verifier='iv',economic_summary='eh',
        economic_binding='ib',economic_verifier='ev')
    evidence=None
    if timing:
        evidence=dict(schema_version=1,scope='terminal-cap-positive-timing-only',
            baseline_source_fingerprints={'source':'frozen'},entries=[dict(used_for_timing=True),dict(used_for_timing=False)])
        digest=AUDIT.identity(evidence['entries'])
        artifact=dict(path='cap-timing-evidence.json',sha256='cap-sha',entries_sha256=digest,schema_version=1)
        economic['cap_timing_evidence']=artifact.copy()
        economic['versions']['complement']=dict(evidence['baseline_source_fingerprints'],terminal_cap_timing=dict(
            schema_version=1,entries_sha256=digest,entry_count=2,builder_sha256='builder-sha'))
        proof.update(verifier_kind='terminal-cap-timing-extension',verifier_sha256='wrapper-sha',base_verifier_sha256='ev',
            cap_timing_evidence=artifact.copy(),cap_timing_entries=2,used_cap_timing_entries=1,
            terminal_source_fingerprints_sha256=AUDIT.identity(evidence['baseline_source_fingerprints']),
            source_coverage_unchanged=True,cap_amounts_read_as_inputs=False,
            cap_source_consistency_checked=True,cap_qualified_common_domain_checks=0)
        hashes.update(economic_verifier='wrapper-sha',economic_base_verifier='ev',
            economic_timing_builder='builder-sha',cap_timing_evidence='cap-sha')
    return initial,accepted,economic,proof,hashes,evidence


def check_fixture(f):
    initial,accepted,economic,proof,hashes,evidence=f
    return AUDIT.check_proofs(initial,accepted,economic,proof,hashes,
        expected_initial='i',expected_economic='e',cap_timing_evidence=evidence)


def test_valid_legacy_and_explicit_timing_extension_have_distinct_verifiers():
    check_fixture(proof_fixture())
    check_fixture(proof_fixture(True))


@pytest.mark.parametrize('mutation',['unknown-kind','explicit-null-kind','wrong-wrapper','wrong-base','wrong-builder',
    'summary-evidence','proof-evidence','actual-file-sha','actual-entries','proof-count','tag-count','artifact-schema-bool',
    'used-count','entry-used-not-bool','scope-changed','amounts-used','baseline-mismatch','noncanonical-path',
    'consistency-flag-missing','consistency-flag-false','consistency-flag-nonbool',
    'consistency-count-missing','consistency-count-negative','consistency-count-false',
    'consistency-count-true','consistency-count-float'])
def test_timing_proof_binding_contradictions_fail_before_x_reads(monkeypatch,mutation):
    f=proof_fixture(True);_,_,economic,proof,hashes,evidence=f
    def fail(*args,**kwargs):raise AssertionError('opened X partition before rejection')
    monkeypatch.setattr(AUDIT,'read_x',fail)
    if mutation=='unknown-kind':proof['verifier_kind']='other-verifier'
    elif mutation=='explicit-null-kind':proof['verifier_kind']=None
    elif mutation=='wrong-wrapper':proof['verifier_sha256']='ev'
    elif mutation=='wrong-base':proof['base_verifier_sha256']='wrong'
    elif mutation=='wrong-builder':hashes['economic_timing_builder']='wrong'
    elif mutation=='summary-evidence':economic['cap_timing_evidence']['entries_sha256']='wrong'
    elif mutation=='proof-evidence':proof['cap_timing_evidence']['sha256']='wrong'
    elif mutation=='actual-file-sha':hashes['cap_timing_evidence']='wrong'
    elif mutation=='actual-entries':evidence['entries'].append(dict(used_for_timing=True))
    elif mutation=='proof-count':proof['cap_timing_entries']=1
    elif mutation=='tag-count':economic['versions']['complement']['terminal_cap_timing']['entry_count']=1
    elif mutation=='artifact-schema-bool':
        economic['cap_timing_evidence']['schema_version']=True;proof['cap_timing_evidence']['schema_version']=True
    elif mutation=='used-count':proof['used_cap_timing_entries']=2
    elif mutation=='entry-used-not-bool':evidence['entries'][0]['used_for_timing']=1
    elif mutation=='scope-changed':proof['source_coverage_unchanged']=False
    elif mutation=='amounts-used':proof['cap_amounts_read_as_inputs']=True
    elif mutation=='consistency-flag-missing':proof.pop('cap_source_consistency_checked')
    elif mutation=='consistency-flag-false':proof['cap_source_consistency_checked']=False
    elif mutation=='consistency-flag-nonbool':proof['cap_source_consistency_checked']=1
    elif mutation=='consistency-count-missing':proof.pop('cap_qualified_common_domain_checks')
    elif mutation=='consistency-count-negative':proof['cap_qualified_common_domain_checks']=-1
    elif mutation=='consistency-count-false':proof['cap_qualified_common_domain_checks']=False
    elif mutation=='consistency-count-true':proof['cap_qualified_common_domain_checks']=True
    elif mutation=='consistency-count-float':proof['cap_qualified_common_domain_checks']=0.0
    elif mutation=='baseline-mismatch':evidence['baseline_source_fingerprints']['source']='changed'
    elif mutation=='noncanonical-path':
        economic['cap_timing_evidence']['path']='elsewhere.json';proof['cap_timing_evidence']['path']='elsewhere.json'
    with pytest.raises(ValueError):check_fixture(f)


def test_timing_evidence_cannot_be_downgraded_to_legacy_proof():
    f=proof_fixture(True);f[3].pop('verifier_kind');f[3]['verifier_sha256']='ev';f[4]['economic_verifier']='ev'
    with pytest.raises(ValueError,match='legacy'):
        check_fixture(f)


def test_unknown_kind_run_rejects_before_hashing_sources_or_opening_x(tmp_path,monkeypatch):
    proof=tmp_path/'proof/acceptance.json'
    def read(path):
        assert Path(path)==proof
        return dict(verifier_kind='unregistered')
    def fail(*args,**kwargs):raise AssertionError('source opened before kind rejection')
    monkeypatch.setattr(AUDIT,'read_json',read);monkeypatch.setattr(AUDIT,'sha',fail);monkeypatch.setattr(AUDIT,'read_x',fail)
    with pytest.raises(ValueError,match='verifier kind'):
        AUDIT.run(tmp_path/'initial',tmp_path/'economic',proof,tmp_path/'output')


def test_only_timing_kind_binds_wrapper_base_and_canonical_evidence(tmp_path):
    legacy=AUDIT.economic_proof_paths(tmp_path,{})
    assert legacy==dict(economic_verifier=AUDIT.HERE/'verify_economic_inputs.py')
    timing=AUDIT.economic_proof_paths(tmp_path,dict(verifier_kind='terminal-cap-timing-extension'))
    assert timing['economic_verifier']==AUDIT.HERE/'verify_economic_terminal_timing.py'
    assert timing['economic_base_verifier']==AUDIT.HERE/'verify_economic_inputs.py'
    assert timing['economic_timing_builder']==AUDIT.HERE/'build_economic_terminal_timing_panel.py'
    assert timing['cap_timing_evidence']==tmp_path/'cap-timing-evidence.json'


def test_canonical_timing_evidence_cannot_resolve_to_another_file(tmp_path):
    other=tmp_path/'another.json';other.write_text('{}')
    (tmp_path/'cap-timing-evidence.json').symlink_to(other)
    with pytest.raises(ValueError,match='canonical'):
        AUDIT.economic_proof_paths(tmp_path,dict(verifier_kind='terminal-cap-timing-extension'))
