"""完整原生账户接线用合成行情验证；不读取真实外层绩效。"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.data.store import sha256_file


def module():
    p=Path(__file__).resolve().parents[1]/'studies/factor-research/run_strategy_accounts.py'
    spec=importlib.util.spec_from_file_location('factor_strategy_account_test',p)
    out=importlib.util.module_from_spec(spec);spec.loader.exec_module(out);return out


def fixture(tmp_path):
    m=module();root=Path(__file__).resolve().parents[1]
    contract=json.loads((root/'studies/factor-research/strategy-contract.json').read_text())
    dates=pd.bdate_range('2022-09-01',periods=100);observed=pd.Timestamp('2023-01-06')
    contract['evaluation'].update(start='2023-01-01',end=dates[-1].date().isoformat())
    trading,scores,benchmark=[tmp_path/name for name in ('trading','scores','benchmark')]
    for p in (trading,scores,benchmark):p.mkdir()
    artifacts={}
    def save(key,name,value):
        p=trading/name
        if isinstance(value,pd.DataFrame):value.to_parquet(p)
        else:p.write_text(json.dumps(value))
        artifacts[key]=dict(path=name,sha256=sha256_file(p))
    bars=pd.concat([pd.DataFrame(dict(symbol=s,trade_date=dates,open=10.,close=10.,volume=100000.,
        paused=False,buy_blocked=False,sell_blocked=False,is_st=False)) for s in ('A','B')])
    save('native_bars','bars.parquet',bars)
    save('risk_returns','risk.parquet',pd.DataFrame(0.,index=dates,columns=['A','B']))
    save('context','context.parquet',pd.DataFrame(dict(symbol=['A','B'],forecast_date=observed,
        industry=['x','y'],buy_allowed=True,is_st=False)))
    for key in ('actions','unresolved_actions','lifecycle','documented_exchanges'):save(key,key+'.json',[])
    (trading/'summary.json').write_text(json.dumps(dict(model_input_signature='synthetic',run_signature='synthetic-execution',artifacts=artifacts)))
    p=scores/'all.parquet';pd.DataFrame(dict(symbol=['A','B'],forecast_date=observed,
        simple=[.2,.8],selected=[.3,.7],feature_eligible=True,prediction_status='ok')).to_parquet(p)
    contract['freeze_binding']={'trading_summary_sha256':sha256_file(trading/'summary.json')}
    cp=tmp_path/'contract.json';cp.write_text(json.dumps(contract))
    (scores/'summary.json').write_text(json.dumps(dict(input_signature='synthetic',strategy_contract_sha256=sha256_file(cp),
        artifacts={'all':dict(path=p.name,sha256=sha256_file(p))})))
    return m,contract,dict(trading_dir=trading,scores_dir=scores,benchmark_dir=benchmark,
        contract_path=cp,output=tmp_path/'result')


def test_score_to_native_to_independent_ledger_full_synthetic_chain(tmp_path,monkeypatch):
    m,contract,kwargs=fixture(tmp_path)
    monkeypatch.setattr(m,'load_frozen_contract',lambda *a,**k:contract)
    result=m.run_case('validation-selected-learning',**kwargs)
    assert result['status']=='passed-independent-account'
    assert result['adoption'] is False
    assert result['input_versions']['trading_run_signature']=='synthetic-execution'
    assert result['input_versions']['trading_summary_sha256']==sha256_file(kwargs['trading_dir']/'summary.json')
    checked=json.loads((kwargs['output']/'validation.json').read_text())
    assert checked['all_passed']
    trades=pd.read_csv(kwargs['output']/'raw/trades.csv.gz')
    assert set(trades.symbol)=={'A','B'} and trades.filled_shares.mod(100).eq(0).all()
    equity=pd.read_csv(kwargs['output']/'raw/equity.csv.gz')
    assert equity.cash.ge(0).all() and equity.cash_ratio.min()>.95


def test_changed_or_unregistered_capital_cannot_silently_form_a_new_test(tmp_path,monkeypatch):
    m,contract,kwargs=fixture(tmp_path);monkeypatch.setattr(m,'load_frozen_contract',lambda *a,**k:contract)
    with pytest.raises(ValueError,match='capital'):m.run_case('validation-selected-learning',capital=123456,**kwargs)
    p=kwargs['scores_dir']/'all.parquet';p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):m.run_case('validation-selected-learning',**kwargs)


def test_summary_version_and_model_score_identity_are_checked(tmp_path,monkeypatch):
    m,contract,kwargs=fixture(tmp_path);monkeypatch.setattr(m,'load_frozen_contract',lambda *a,**k:contract)
    p=kwargs['trading_dir']/'summary.json';original=p.read_text();p.write_text(original+'\n')
    with pytest.raises(ValueError,match='trading input'):m.run_case('validation-selected-learning',**kwargs)
    p.write_text(original)
    p=kwargs['scores_dir']/'summary.json';s=json.loads(p.read_text());s['input_signature']='other';p.write_text(json.dumps(s))
    with pytest.raises(ValueError,match='model input'):m.run_case('validation-selected-learning',**kwargs)


def test_failed_independent_ledger_does_not_publish_wealth_statistics(tmp_path,monkeypatch):
    m,contract,kwargs=fixture(tmp_path);monkeypatch.setattr(m,'load_frozen_contract',lambda *a,**k:contract)
    original=m.module
    def modules(name):
        value=original(name)
        if name=='h1_validate':
            value.validate_account=lambda *a,**k:dict(all_passed=False,scope='full-ledger',
                checks={'cash':False},issues=[{'code':'cash-mismatch'}],metrics_recomputed={'sharpe':987.})
        return value
    monkeypatch.setattr(m,'module',modules)
    result=m.run_case('validation-selected-learning',**kwargs)
    assert result['reason']=='independent-ledger-failed'
    text=(kwargs['output']/'failure.json').read_text()
    assert 'metrics_recomputed' not in text and 'sharpe' not in text and '987' not in text
    assert not (kwargs['output']/'raw').exists() and not (kwargs['output']/'manifest.json').exists()


def test_etf_rounding_mapping_only_uses_declared_bound_source():
    m=module();frame=pd.DataFrame(dict(symbol=['E'],share_rounding_policy=['ceil'],source_ref=['official']))
    mapped=m.etf_actions(frame)
    assert mapped.unit_rounding_policy.iloc[0]=='ceil' and mapped.unit_rounding_source_ref.iloc[0]=='official'
    frame.share_rounding_policy='best-return'
    with pytest.raises(ValueError,match='rounding'):m.etf_actions(frame)


@pytest.mark.parametrize('name',['market-etf','three-asset-monthly-reference'])
def test_etf_accounts_complete_the_actual_native_and_independent_chain(tmp_path,monkeypatch,name):
    m,contract,kwargs=fixture(tmp_path)
    folder=kwargs['benchmark_dir'];dates=pd.bdate_range('2022-09-01',periods=100)
    symbols=['SH510300','SH510500','SH511010','SH518880']
    bars=pd.concat([pd.DataFrame(dict(symbol=s,trade_date=dates,open=10.,close=10.,volume=1000000.,
        paused=False,buy_blocked=False,sell_blocked=False)) for s in symbols])
    items={'bars':bars,'calendar':pd.DataFrame({'trade_date':dates}),
           'actions':pd.DataFrame(columns=['symbol','ex_date','cash_per_share','share_multiplier'])}
    artifacts={}
    for key,frame in items.items():
        p=folder/(key+'.parquet');frame.to_parquet(p);artifacts[key]=dict(path=p.name,sha256=sha256_file(p))
    p=folder/'summary.json';p.write_text(json.dumps(dict(confirmation_ready=True,artifacts=artifacts)))
    contract['freeze_binding']['benchmark_summary_sha256']=sha256_file(p)
    kwargs['contract_path'].write_text(json.dumps(contract))
    p=kwargs['scores_dir']/'summary.json';s=json.loads(p.read_text())
    s['strategy_contract_sha256']=sha256_file(kwargs['contract_path']);p.write_text(json.dumps(s))
    monkeypatch.setattr(m,'load_frozen_contract',lambda *a,**k:contract)
    result=m.run_case(name,**kwargs)
    assert result['status']=='passed-independent-account'
    assert result['input_versions']['benchmark_summary_sha256']==sha256_file(folder/'summary.json')
    assert json.loads((kwargs['output']/'validation.json').read_text())['all_passed']
    trades=pd.read_csv(kwargs['output']/'raw/trades.csv.gz')
    assert len(trades)>0
    if name=='market-etf':
        assert trades.trade_date.min()=='2023-01-09'
