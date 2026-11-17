"""旧H1校准必须经过真实完整混合装配接口，不能绕回纯ETF输入。"""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def test_core_calibration_uses_full_prepared_mixed_input_and_matches_all_old_tables(tmp_path,monkeypatch):
    here=Path(__file__).resolve().parents[1]
    m=load("mixed_core_calibration_test",here/"verify_satellite_core.py")
    sample=load("mixed_core_fixture",here/"tests/test_satellite_controller.py")
    full,bars=sample.sample(43);dates=full[21:]
    legacy=bars[bars.symbol.isin(m.CONTROLLER.CORE_WEIGHTS)].drop(columns="paused")
    actions=pd.DataFrame(columns=["symbol","ex_date","cash_per_share","share_multiplier"])
    expected=m.CONTROLLER.run_joint_account(legacy,dates,full_calendar=full,actions=actions,mode="core")
    golden=tmp_path/"golden";(golden/"raw").mkdir(parents=True)
    benchmark=tmp_path/"benchmark";benchmark.mkdir()
    (benchmark/"summary.json").write_text(json.dumps(dict(confirmation_ready=True)))
    parameters=dict(initial_cash=1000000.,asset_type="etf",commission=.0003,min_commission=5.,
        slippage=.001,max_adv=.01,cash_rate=0.,cash_dividend_tax=0.,stock_bonus_tax=0.,retry_days=2)
    (golden/"manifest.json").write_text(json.dumps(dict(parameters=parameters,metrics=expected["metrics"],
        benchmark_summary_sha256=hashlib.sha256((benchmark/"summary.json").read_bytes()).hexdigest(),
        period=dict(start=str(dates[0].date()),end=str(dates[-1].date())))))
    for name,frame in expected.items():
        if isinstance(frame,pd.DataFrame) and name not in m.CONTROLLER.AUDIT_COLUMNS and not name.startswith("sleeve_") and name!="capital_transfers":
            with gzip.open(golden/"raw"/(name+".csv.gz"),"wb") as f:f.write(frame.to_csv(index=False).encode())
    stock=bars[bars.symbol.eq("SZ000001")].copy();stock["paused"]=pd.NA
    legacy=m.INPUTS.legacy_etf_execution_state(legacy)
    extra=legacy[legacy.symbol.eq("SH510300")].copy();extra["symbol"]="SH512100";extra["paused"]=True
    mixed=pd.concat([legacy,stock,extra],ignore_index=True)
    calls=[]
    def prepare(*args,**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(bars=mixed,actions=actions,full_calendar=full,binding={"synthetic":True},
            stock=SimpleNamespace(market=SimpleNamespace(symbols=["SZ000001"]),bars=stock,
                lifecycle_events=pd.DataFrame(),unresolved_actions=[]))
    monkeypatch.setattr(m.INPUTS,"prepare",prepare)
    monkeypatch.setattr(m,"REFERENCE",golden)
    original=m.CONTROLLER.run_joint_account
    def through_mixed(source,*args,**kwargs):
        assert "SH512100" in set(source.symbol) and "SZ000001" in set(source.symbol)
        return original(source,*args,**kwargs)
    monkeypatch.setattr(m.CONTROLLER,"run_joint_account",through_mixed)
    proof=m.run(benchmark,tmp_path/"output",tmp_path/"proof.json")
    assert calls==[{"benchmark":benchmark,"include_smallcap":True}]
    assert proof["status"]=="passed" and proof["full_mixed_input_used"] is True
    assert proof["metrics_exact_equal"] and proof["compared_csv_tables"]>0
    assert proof["production_publish_reread_verified"] and proof["production_full_intent_capital_audit_passed"]
    audit=json.loads((tmp_path/"output/production-capital-validation.json").read_text())
    assert audit["all_passed"] and audit["published_bundle"]==proof["production_bundle_binding"]
    assert proof["production_audits_bind_same_published_bundle"]
    manifest=json.loads((tmp_path/"output/production/manifest.json").read_text())
    assert manifest["audit_artifact_sha256"]==proof["production_success_audit_sha256"]
