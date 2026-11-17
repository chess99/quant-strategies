"""资本汇总只用合成数据；全组、来源和固定资金门不可被通过子集替代。"""

import importlib.util
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parents[1]


@pytest.fixture
def summary():
    spec=importlib.util.spec_from_file_location("satellite_summary_tests",HERE/"summarize_satellite.py")
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m


def full_metrics(summary):
    p=json.loads((HERE/"satellite-capital-protocol.json").read_text())
    rows=[]
    for case in p["cases"]:
        row=dict(case_id=case["id"],group=case["group"],mode=case["mode"],phase=case.get("phase"),
            slippage_bps=case.get("stock_slippage_bps"),period="full",annualized_return=.10,
            maximum_drawdown=.15,sharpe=.9,average_cash_ratio=.15)
        if case["mode"]=="core":row.update(annualized_return=.05,maximum_drawdown=.12,sharpe=.7)
        elif case["mode"]=="market":row.update(annualized_return=.06,maximum_drawdown=.14,sharpe=.8)
        rows.append(row)
    return p,pd.DataFrame(rows)


def synthetic_bundle(summary,tmp_path):
    p=json.loads((HERE/"satellite-capital-protocol.json").read_text())
    p["frozen_source_sha256"]={"synthetic-source":"fixed"};p["frozen_inputs"]={"synthetic-input":"fixed"}
    p["source_correction"]={"preserved_standalone_accounts":{},"preserved_original_execution_source_windows":{},"preserved_control_accounts":{}}
    root=tmp_path/"cases";reference=tmp_path/"reference";reference.mkdir();pins={}
    for case in p["cases"]:
        folder=root/case["id"] if case["run_required"] else reference
        raw=folder/"raw";raw.mkdir(parents=True)
        # 这里只构造已接受包的元数据；不得触发净值解释。
        names=set(summary.BASE_TABLES)|(set(summary.JOINT_TABLES) if case["group"]!="standalone-stock" else set())
        if case["mode"]!="core":names.add("lifecycle")
        if case["mode"]=="low_touch":names.update(("share_credit_inputs","share_credits"))
        if case["group"]!="standalone-stock" and case["mode"]!="core":names.add("instrument_rules")
        for name in names:
            with gzip.open(raw/(name+".csv.gz"),"wb") as stream:stream.write(b"synthetic-metadata-only")
        if case["group"]!="standalone-stock":
            with gzip.open(raw/"native-events.jsonl.gz","wb") as stream:stream.write(b"synthetic-events-do-not-read")
        parameters=summary.expected_parameters(case)
        if case["group"]=="standalone-stock":
            doc=dict(status="passed-private-account",variant="low_touch",phase=case["phase"],execution_delay_sessions=0,
                parameters=parameters,source=dict(kind="local-reference",files=["synthetic-source"]),
                execution_source_sha256={"old-stock-source":"original"},execution_input_audit={"synthetic":"input"})
            audits={"validation.json":dict(all_passed=True,scope="full-ledger"),
                    "execution-audit.json":dict(blocking_action_events=[],executed_quote_issues=0)}
        else:
            doc=dict(status="passed-independent-joint-account",case=case,parameters=parameters,
                source=dict(kind="local-reference",files=["synthetic-source"]),
                execution_source_sha256={"old-control-source":"original"} if case["group"]=="joint-controls" else p["frozen_source_sha256"],
                inputs=[dict(dataset="frozen-capital-study-inputs",version=summary.digest(p["frozen_inputs"]))])
            audits={"physical-validation.json":dict(all_passed=True,scope="full-ledger"),
                    "capital-validation.json":dict(all_passed=True,scope="ownership-ledger",checks={"upstream-intent-validation":True})}
        if case["group"]!="standalone-stock":
            payload={}
            for f in raw.iterdir():
                with gzip.open(f,"rb") as stream:payload[f.name]=hashlib.sha256(stream.read()).hexdigest()
            binding=dict(schema_version=1,encoding="uncompressed-utf8",uncompressed_content_sha256=payload,bundle_sha256=summary.digest(payload))
            doc["published_bundle"]=binding
            for audit in audits.values():audit["published_bundle"]=binding
        for name,value in audits.items():(folder/name).write_text(json.dumps(value))
        if case["group"]!="standalone-stock":doc["audit_artifact_sha256"]={name:summary.sha(folder/name) for name in audits}
        (folder/"manifest.json").write_text(json.dumps(doc))
        raw_hashes={f.name:summary.sha(f) for f in raw.iterdir()}
        record=dict(manifest_sha256=summary.sha(folder/"manifest.json"),validation_sha256=summary.sha(folder/"validation.json")
            if case["group"]=="standalone-stock" else None,execution_audit_sha256=summary.sha(folder/"execution-audit.json")
            if case["group"]=="standalone-stock" else None,
            execution_source_window_sha256=summary.digest(doc["execution_source_sha256"]),
            execution_input_audit_sha256=summary.digest(doc.get("execution_input_audit",{})),raw_artifact_sha256=raw_hashes)
        if case["run_required"] and case["group"]=="standalone-stock":p["source_correction"]["preserved_standalone_accounts"][case["id"]]=record
        elif case["group"]=="joint-controls":
            record.update(physical_validation_sha256=summary.sha(folder/"physical-validation.json"),
                capital_validation_sha256=summary.sha(folder/"capital-validation.json"),published_bundle=doc["published_bundle"],
                frozen_input_version=summary.digest(p["frozen_inputs"]))
            p["source_correction"]["preserved_control_accounts"][case["id"]]=record
        elif not case["run_required"]:pins=record
    return p,root,reference,pins


def test_missing_last_case_stops_before_any_wealth_csv_read(summary,tmp_path,monkeypatch):
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref)
    monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    (root/p["cases"][-1]["id"]/"manifest.json").unlink()
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("incomplete42 must not read wealth"))
    with pytest.raises(ValueError,match="complete42"):
        summary.preflight(p,root)


@pytest.mark.parametrize("damage",["preserved-manifest","preserved-raw","source","input","cost","capital-audit","current-raw"])
def test_identity_or_audit_damage_is_not_a_publishable_subset(summary,tmp_path,monkeypatch,damage):
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref);monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    if damage.startswith("preserved"):
        case=next(c for c in p["cases"] if c["group"]=="standalone-stock" and c["run_required"])
        path=root/case["id"]/("manifest.json" if damage.endswith("manifest") else "raw/equity.csv.gz")
        path.write_bytes(path.read_bytes()+b"changed")
    else:
        case=next(c for c in p["cases"] if c["group"]=="joint-original-period")
        folder=root/case["id"];path=folder/("capital-validation.json" if damage=="capital-audit" else "manifest.json")
        value=json.loads(path.read_text())
        if damage=="source":value["execution_source_sha256"]={"unrelated":"source"}
        elif damage=="input":value["inputs"][0]["version"]="different-input"
        elif damage=="cost":value["parameters"]["slippage"]=.0099
        elif damage=="capital-audit":value["all_passed"]=False
        elif damage=="current-raw":
            with gzip.open(folder/"raw/cash.csv.gz","wb") as stream:stream.write(b"cash-changed-after-original-audit")
        if damage!="current-raw":path.write_text(json.dumps(value))
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("identity gate must precede wealth"))
    with pytest.raises(ValueError):summary.preflight(p,root)


def test_all42_metadata_keeps_honest_old_reference_and17_source_windows(summary,tmp_path,monkeypatch):
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref);monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    result=summary.preflight(p,root)
    assert len(result)==42 and sum(r["source_role"]=="existing-reference" for r in result)==1
    assert sum(r["source_role"]=="preserved-original-stock" for r in result)==17
    assert sum(r["source_role"]=="preserved-original-control" for r in result)==2
    assert sum(r["source_role"]=="current-frozen-joint" for r in result)==22


def legacy_creditless_bundle(summary,tmp_path,monkeypatch):
    """模拟已独立核过原持仓/默认None路径的精确旧10表；不读取财富内容。"""
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    for name in ("share_credit_inputs","share_credits"):
        (ref/"raw"/(name+".csv.gz")).unlink()
    with gzip.open(ref/"raw/signals.csv.gz","wb") as stream:stream.write(b"synthetic-original-signals")
    hashes={path.name:summary.sha(path) for path in (ref/"raw").iterdir()}
    doc=json.loads((ref/"manifest.json").read_text())
    doc.update(accounting_input_scenario=None,inputs=[],archived_raw_sha256={"raw/"+k:v for k,v in hashes.items()})
    (ref/"manifest.json").write_text(json.dumps(doc))
    pins.update(manifest_sha256=summary.sha(ref/"manifest.json"),raw_artifact_sha256=hashes)
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref)
    monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    monkeypatch.setattr(summary,"LEGACY_REFERENCE_RAW_SHA256",hashes)
    return p,root,ref


def test_exact_pinned_legacy_creditless10_is_metadata_compatible(summary,tmp_path,monkeypatch):
    p,root,ref=legacy_creditless_bundle(summary,tmp_path,monkeypatch)
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("legacy compatibility cannot read wealth"))
    records=summary.preflight(p,root)
    legacy=next(row for row in records if row["source_role"]=="existing-reference")
    assert len(records)==42 and len(legacy["raw_hashes"])==10
    assert not (ref/"raw/share_credits.csv.gz").exists()


@pytest.mark.parametrize("group",["standalone-stock","joint-original-period"])
def test_new_stock_and_joint_still_require_both_credit_tables(summary,tmp_path,monkeypatch,group):
    p,root,_=legacy_creditless_bundle(summary,tmp_path,monkeypatch)
    case=next(c for c in p["cases"] if c["run_required"] and c["group"]==group and c["mode"]=="low_touch")
    (root/case["id"]/"raw/share_credits.csv.gz").unlink()
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("missing new credit ledger precedes wealth"))
    with pytest.raises(ValueError,match="complete published account tables"):
        summary.preflight(p,root)


@pytest.mark.parametrize("damage",["raw","manifest","audit-pin"])
def test_legacy_creditless_exception_requires_unchanged_raw_and_three_pins(summary,tmp_path,monkeypatch,damage):
    p,root,ref=legacy_creditless_bundle(summary,tmp_path,monkeypatch)
    if damage=="raw":
        path=ref/"raw/cash.csv.gz";path.write_bytes(path.read_bytes()+b"changed")
    elif damage=="manifest":
        path=ref/"manifest.json";path.write_text(path.read_text()+"\n")
    else:summary.REFERENCE_PIN["validation_sha256"]="0"*64
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("legacy exact pins precede wealth"))
    with pytest.raises(ValueError,match="original"):
        summary.preflight(p,root)


def test_capital_gates_use_frozen_thresholds_all_phases_and_style_counterevidence(summary):
    p,frame=full_metrics(summary)
    gate=summary.capital_decision(frame,p)
    assert gate["historical_utility_gates_passed"] and not gate["capital_approved"]
    damaged=frame.copy()
    mask=damaged.group.eq("joint-original-period")&damaged.slippage_bps.eq(30)&damaged.phase.isin([5,10,15])
    damaged.loc[mask,"annualized_return"]=.01
    assert not summary.capital_decision(damaged,p)["historical_utility_gates_passed"]
    style=frame.copy();mask=style.case_id.eq("common-smallcap-etf-20-core-80")
    style.loc[mask,["annualized_return","maximum_drawdown","sharpe"]]=[.11,.14,1.]
    gate=summary.capital_decision(style,p)
    assert gate["smallcap_etf_dominates_active"] and not gate["historical_utility_gates_passed"]


@pytest.mark.parametrize("case",["common-smallcap-etf-20-core-80","common-low-touch-20-core-80"])
@pytest.mark.parametrize("field",["annualized_return","maximum_drawdown","sharpe"])
def test_undefined_smallcap_metric_cannot_be_declared_not_dominated_or_passed(summary,case,field):
    p,frame=full_metrics(summary)
    mask=frame.case_id.eq("common-smallcap-etf-20-core-80")
    frame.loc[mask,["annualized_return","maximum_drawdown","sharpe"]]=[.11,.14,np.nan]
    frame.loc[mask,"sharpe"]=1.
    frame.loc[frame.case_id.eq(case),field]=np.nan
    gate=summary.capital_decision(frame,p)
    assert gate["status"]=="incomplete" and gate["historical_utility_gates_passed"] is None
    assert gate["smallcap_etf_dominates_active"] is None
    assert gate["checks"]["not_dominated_by_smallcap_etf"] is None
    assert not gate["capital_approved"]


def test_inclusive_frozen_thresholds_are_not_flipped_by_binary_subtraction(summary):
    p,frame=full_metrics(summary)
    frame.loc[frame.case_id.eq("h1-core-100__capital-1000000"),"annualized_return"]=.07
    frame.loc[frame.case_id.eq("joint-market-20-core-80__capital-1000000"),"annualized_return"]=.075
    primary=p["investment_contract"]["registered_scope_proposal"]["primary_case"]
    frame.loc[frame.case_id.eq(primary),"annualized_return"]=.08
    assert summary.capital_decision(frame,p)["historical_utility_gates_passed"]
    frame.loc[frame.case_id.eq(primary),"annualized_return"]-=1e-6
    assert not summary.capital_decision(frame,p)["historical_utility_gates_passed"]


def test_zero_stress_increment_and_exact_drawdown_allowance_are_inclusive(summary):
    p,frame=full_metrics(summary)
    adverse=frame.case_id.eq("joint-low-touch-20-core-80__phase-00__slip-50bp__capital-1000000")
    frame.loc[adverse,["annualized_return","maximum_drawdown"]]=[.05,.17]
    assert summary.capital_decision(frame,p)["historical_utility_gates_passed"]
    frame.loc[adverse,"annualized_return"]-=1e-12
    assert not summary.capital_decision(frame,p)["historical_utility_gates_passed"]


def test_preserved_control_source_cannot_be_relabelled_as_current(summary,tmp_path,monkeypatch):
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref);monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    case=next(c for c in p["cases"] if c["group"]=="joint-controls")
    path=root/case["id"]/"manifest.json";doc=json.loads(path.read_text())
    doc["execution_source_sha256"]=p["frozen_source_sha256"];path.write_text(json.dumps(doc))
    monkeypatch.setattr(summary.pd,"read_csv",lambda *a,**kw:pytest.fail("control pin must precede wealth"))
    with pytest.raises(ValueError,match="preserved control"):summary.preflight(p,root)


def test_independent_wealth_recompute_includes_initial_loss_and_rejects_forged_daily_returns(summary):
    equity=pd.DataFrame(dict(trade_date=pd.to_datetime(["2015-01-05","2015-01-06"]),
        total_value=[90.,99.],daily_return=[-.1,.1],cash=[9.,9.9],cash_ratio=[.1,.1],positions_value=[81.,89.1]))
    trades=pd.DataFrame(dict(trade_date=pd.to_datetime(["2015-01-05"]),gross_value=[80.]))
    metrics=summary.wealth_metrics(equity,trades,100.)
    assert metrics["maximum_drawdown"]==pytest.approx(.1)
    assert metrics["total_return"]==pytest.approx(-.01)
    equity.loc[0,"daily_return"]=0.
    with pytest.raises(ValueError,match="daily return"):summary.wealth_metrics(equity,trades,100.)


def test_shared_month_blocks_keep_linear_contrasts_and_fixed_draw_count(summary):
    months=pd.DataFrame({"A":np.sin(np.arange(24))*.01,"B":np.sin(np.arange(24))*.02})
    result=summary.CONTROLS.synchronous_block_intervals(months)
    assert result.draws.eq(5000).all() and result.block_months.eq(12).all()
    assert result.loc[1,"lower_95"]==pytest.approx(2*result.loc[0,"lower_95"])
    assert result.loc[1,"upper_95"]==pytest.approx(2*result.loc[0,"upper_95"])


def test_sleeve_drift_and_stale_haircuts_are_measured_without_fabricating_cash(summary):
    day=pd.Timestamp("2023-01-03")
    eq=pd.DataFrame([dict(trade_date=day,total_value=100.,daily_return=0.,cash=20.,cash_ratio=.2,positions_value=80.)])
    holdings=pd.DataFrame([dict(trade_date=day,symbol="SZ000001",shares=10,close=8.,market_value=80.,stale_quote=True)])
    sleeves=pd.DataFrame([dict(trade_date=day,sleeve="satellite",cash=5.,positions_value=25.,receivables=0.,total_value=30.),
        dict(trade_date=day,sleeve="core",cash=15.,positions_value=55.,receivables=0.,total_value=70.)])
    daily,aggregate=summary.sleeve_drift("synthetic",eq,sleeves)
    assert daily.iloc[0].satellite_nav_weight==pytest.approx(.3)
    assert aggregate["satellite_nav_weight_max"]==pytest.approx(.3)
    before=eq.copy(deep=True)
    _,_,_,pressure=summary.RISK.diagnose_case("synthetic",eq,holdings)
    assert pressure.loc[pressure.haircut.eq(.5),"nav_loss_cny"].eq(40.).all()
    pd.testing.assert_frame_equal(before,eq)


def complete_wealth_bundle(summary,tmp_path,monkeypatch):
    """独立账户包只用于汇总QA，不是投资实验；不访问真实行情或Y。"""
    p,root,ref,pins=synthetic_bundle(summary,tmp_path)
    full=pd.date_range("2015-01-01","2026-10-01",freq="BMS")
    full=full.union(pd.to_datetime(["2015-01-05","2017-01-03","2026-10-23"]))
    full=full[full>=pd.Timestamp("2015-01-05")]
    for c in p["cases"]:
        folder=root/c["id"] if c["run_required"] else ref;raw=folder/"raw"
        dates=full[(full>=c["period"]["start"])&(full<=c["period"]["end"])]
        capital=float(c["initial_cash"]);gross=.8*capital;commission=.0003*gross
        symbol="SZ000001" if c["group"]=="standalone-stock" else "SH510300"
        transfer=.00002*gross if symbol.startswith("SZ") else 0.
        fee=commission+transfer;cash=.2*capital-fee;nav=capital-fee
        eq=pd.DataFrame(dict(trade_date=dates,total_value=nav,cash=cash,positions_value=gross,
            receivables=0.,cash_ratio=cash/nav,daily_return=np.r_[nav/capital-1.,np.zeros(len(dates)-1)]))
        tx=pd.DataFrame([dict(trade_date=dates[0],symbol=symbol,side="buy",filled_shares=100,
            price=gross/100,gross_value=gross,commission=commission,stamp_tax=0.,transfer_fee=transfer,total_fee=fee)])
        held=pd.DataFrame(dict(trade_date=dates,symbol=symbol,shares=100,close=gross/100,market_value=gross,stale_quote=False))
        for name,frame in (("equity",eq),("trades",tx),("holdings",held)):
            frame.to_csv(raw/(name+".csv.gz"),index=False)
        if c["group"]!="standalone-stock":
            weights={"core":1.,"satellite":0.} if c["mode"]=="core" else {"core":.8,"satellite":.2}
            sleeves=[];ownership=[];flows=[]
            for owner,w in weights.items():
                for i,day in enumerate(dates):
                    sleeves.append(dict(trade_date=day,sleeve=owner,cash=w*cash,positions_value=w*gross,
                        receivables=0.,total_value=w*nav,target_nav=w*(capital if i==0 else nav)))
                    if w:ownership.append(dict(trade_date=day,sleeve=owner,symbol=symbol,shares=int(w*100),
                        close=gross/100,market_value=w*gross))
                if w:
                    flows.extend([dict(trade_date=dates[0],sleeve=owner,event="initial-cash",amount=w*capital),
                                  dict(trade_date=dates[0],sleeve=owner,event="buy",amount=-w*(gross+fee))])
            for name,frame in (("sleeve_equity",pd.DataFrame(sleeves)),("sleeve_holdings",pd.DataFrame(ownership)),
                ("sleeve_cash",pd.DataFrame(flows)),("capital_transfers",pd.DataFrame(columns=["trade_date","amount","requested_amount","unfunded_gap"]))):
                frame.to_csv(raw/(name+".csv.gz"),index=False)
        doc=json.loads((folder/"manifest.json").read_text())
        metrics=summary.performance_metrics(eq,tx,trading_days=250);doc["metrics"]=metrics
        names=("validation.json","execution-audit.json") if c["group"]=="standalone-stock" else ("physical-validation.json","capital-validation.json")
        audits={name:json.loads((folder/name).read_text()) for name in names}
        audits[names[0]]["metrics_recomputed"]={key:metrics[key] for key in summary.CORE_METRICS}
        if c["group"]!="standalone-stock":
            payload={}
            for f in raw.iterdir():
                with gzip.open(f,"rb") as stream:payload[f.name]=hashlib.sha256(stream.read()).hexdigest()
            binding=dict(schema_version=1,encoding="uncompressed-utf8",uncompressed_content_sha256=payload,bundle_sha256=summary.digest(payload))
            doc["published_bundle"]=binding
            for audit in audits.values():audit["published_bundle"]=binding
        for name,value in audits.items():(folder/name).write_text(json.dumps(value))
        if c["group"]!="standalone-stock":doc["audit_artifact_sha256"]={name:summary.sha(folder/name) for name in names}
        (folder/"manifest.json").write_text(json.dumps(doc))
        record=dict(manifest_sha256=summary.sha(folder/"manifest.json"),validation_sha256=summary.sha(folder/names[0]),
            execution_audit_sha256=summary.sha(folder/names[-1]),execution_source_window_sha256=summary.digest(doc["execution_source_sha256"]),
            execution_input_audit_sha256=summary.digest(doc.get("execution_input_audit",{})),
            raw_artifact_sha256={f.name:summary.sha(f) for f in raw.iterdir()})
        if c["group"]=="standalone-stock":
            if c["run_required"]:p["source_correction"]["preserved_standalone_accounts"][c["id"]]=record
            else:pins=record
        elif c["group"]=="joint-controls":
            record.update(physical_validation_sha256=summary.sha(folder/"physical-validation.json"),
                capital_validation_sha256=summary.sha(folder/"capital-validation.json"),published_bundle=doc["published_bundle"],
                frozen_input_version=summary.digest(p["frozen_inputs"]))
            p["source_correction"]["preserved_control_accounts"][c["id"]]=record
    protocol=tmp_path/"protocol.json";protocol.write_text(json.dumps(p))
    monkeypatch.setattr(summary,"reference_folder",lambda case:ref);monkeypatch.setattr(summary,"REFERENCE_PIN",pins)
    monkeypatch.setattr(summary.RUNNER,"read_protocol",lambda path:p)
    return p,root,ref,protocol


def test_complete_synthetic_archive_has41_copies_one_reference_all_metrics_and_both_periods(summary,tmp_path,monkeypatch):
    p,root,ref,protocol=complete_wealth_bundle(summary,tmp_path,monkeypatch)
    output=tmp_path/"archive"
    decision=summary.archive(root,output,protocol)
    assert decision["status"]=="failed" and not decision["capital_approved"]
    fact=pd.read_csv(output/"account-summary.csv")
    assert len(fact[fact.period.eq("full")])==42
    assert len(list(output.glob("*/manifest.json")))==41
    old=next(c for c in p["cases"] if not c["run_required"])
    assert not (output/old["id"]).exists() and (ref/"manifest.json").exists()
    assert len(pd.read_csv(output/"phase-distributions.csv"))==6
    block=pd.read_csv(output/"block-intervals.csv")
    assert set(block.period_group)=={"main","common"} and block.draws.eq(5000).all()
    assert json.loads((output/"manifest.json").read_text())["source"]["kind"]=="local-reference"
    assert json.loads((output/"validation.json").read_text())["registered_entries"]==42


@pytest.mark.parametrize("damaged_name",["manifest.json","physical-validation.json"])
def test_destination_metadata_is_checked_against_preflight_sha(summary,tmp_path,monkeypatch,damaged_name):
    _,root,_,protocol=complete_wealth_bundle(summary,tmp_path,monkeypatch)
    copy=summary.shutil.copyfile
    def corrupt_copy(source,destination,*args,**kwargs):
        result=copy(source,destination,*args,**kwargs)
        if Path(destination).name==damaged_name:Path(destination).write_bytes(Path(destination).read_bytes()+b" ")
        return result
    monkeypatch.setattr(summary.shutil,"copyfile",corrupt_copy)
    output=tmp_path/"bad-archive"
    with pytest.raises(ValueError,match="manifest or audit copy differs"):
        summary.archive(root,output,protocol)
    assert not (output/"manifest.json").exists()


def test_owned_dirty_destination_raw_is_replaced_with_exact_source_inventory(summary,tmp_path,monkeypatch):
    p,root,_,protocol=complete_wealth_bundle(summary,tmp_path,monkeypatch)
    output=tmp_path/"dirty-archive"
    case=next(c for c in p["cases"] if c["group"]=="joint-original-period")
    dirty=output/case["id"]/"raw";dirty.mkdir(parents=True)
    (dirty/"cash.csv").write_text("stale extra table")
    summary.archive(root,output,protocol)
    assert {f.name for f in dirty.iterdir()}=={f.name for f in (root/case["id"]/"raw").iterdir()}
    assert not (dirty/"cash.csv").exists()
    assert len(summary.preflight(p,output))==42
