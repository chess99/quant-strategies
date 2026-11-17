"""完整42项资本实验的纯汇总/归档；默认只验全组，不读取收益。

例：python summarize_satellite.py --input .../cases --archive --output .../result
17个股票及2个控制原包按修正登记接受；既有1项只引用；22项核当前冻结源。
本入口不运行投资账户、不修改协议、不对相位、费用或资本权重作选择。
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
from decimal import Decimal
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"src"))
from quant_research.backtest import performance_metrics
from quant_research.result_export import public_metadata,write_local_result_manifest


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


RUNNER=load("satellite_summary_registry",HERE/"run_satellite_matrix.py")
CONTROLS=load("satellite_summary_controls",HERE/"summarize_controls.py")
RISK=load("satellite_summary_risk",HERE/"risk_diagnostics.py")
MATRIX=load("satellite_summary_matrix",HERE/"summarize_matrix.py")
BASE_TABLES=("equity","trades","cash","holdings","actions","receivables","orders","plans")
CORE_METRICS=("total_return","annualized_return","maximum_drawdown","sharpe","annualized_volatility",
              "turnover","longest_underwater_trading_days","yearly_returns")
JOINT_TABLES=("sleeve_equity","sleeve_holdings","sleeve_cash","sleeve_orders","sleeve_claims","capital_transfers",
              "target_intents","stock_signal_targets","capital_plans","funding_plans","execution_gates","signal_priming")
REFERENCE_PIN=dict(manifest_sha256="9d2d16af5911fb9b0a82a3f33338f37c24508b7b718e952695837d1319656018",
    validation_sha256="dd1ee541669d7128845d07d5e36f698cfb314d28a6e50f0186e64b0ce33140db",
    execution_audit_sha256="33193b9a233502b64c3e5da89a123ad1c956f00a3ac334708fef62ffaa714f64")
LEGACY_REFERENCE_RAW_SHA256={
    "actions.csv.gz":"cee5f22ed1cd2e2efa2b1142cfdd52635c2ee1f4c3f43d2ff3a34c0756c2959f",
    "cash.csv.gz":"e2cc9c44ca8273c431a2bbf30b594a92efb6a4e057ea018076de78d941f2d24b",
    "equity.csv.gz":"16153b151d78f705d051c8b36420608894aa68b9e3b15e5422bc606fc6ee6d6f",
    "holdings.csv.gz":"6f2350dc07d24a4f8a8910fddd15e7780ae3fcd664f1b4272e6c6e423c748083",
    "lifecycle.csv.gz":"9c809b47038d57d2ad3551d4323f415b2e6678ef7cefa245625820dce1f29f03",
    "orders.csv.gz":"608fc7c0297ce30834d3a85623b76d2c57516196d073c7f194d2ac3cd7802d0a",
    "plans.csv.gz":"582bcdd067504f62e045126e009238285c4255b7907820c53a72faf61c361afa",
    "receivables.csv.gz":"f5c26a51de4340019028da7a5350fab068fa3fa1f48c9d588c0b4575472c9a0c",
    "signals.csv.gz":"c0fbe883978d02bfa3e6618a1fcbac14c96e19a8ead9ac6fa07c9d33013c2d3d",
    "trades.csv.gz":"5dcdd199b1f415a7b27a21d33576e7b85ada08d63b643fafd8086bae54466796"}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):return RUNNER.INPUTS.canonical_digest(value)


def read_json(path):return json.loads(Path(path).read_text())


def write_json(path,value):
    Path(path).write_text(json.dumps(public_metadata(RUNNER.safe_json(value),repo_root=ROOT),
        ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def reference_folder(case):return (HERE/case["existing_reference"]).parent


def expected_parameters(case):
    core=case["mode"]=="core"
    result=dict(initial_cash=float(case["initial_cash"]),commission=.0003,min_commission=5.,
        slippage=.001 if core else case.get("stock_slippage_bps",30)/10000.,max_adv=.01,cash_rate=0.,
        asset_type="etf" if core else "stock",cash_dividend_tax=0. if core else .2,stock_bonus_tax=0. if core else .2)
    if case["group"]!="standalone-stock":result["retry_days"]=2
    return result


def _pin_files(folder,pin):
    for name,key in (("manifest.json","manifest_sha256"),("validation.json","validation_sha256"),
                     ("execution-audit.json","execution_audit_sha256")):
        if not (folder/name).is_file() or sha(folder/name)!=pin.get(key):
            raise ValueError("original account identity changed: "+str(folder.name)+"/"+name)


def legacy_creditless_reference(case,doc,pin):
    """仅接受既有默认None原包；其固定持仓已独立核实从未取得SH600785权益。

    原执行器仅在实际传入credit事件时生成两表；三原件PIN和原10表字节共同
    承载旧路径证据，不能按缺metadata给其他账户豁免。后续仍核实际raw清单/SHA。
    """
    return (case.get("id")=="standalone-low-touch__phase-00__slip-15bp__capital-200000"
        and case.get("group")=="standalone-stock" and case.get("mode")=="low_touch"
        and case.get("run_required") is False and case.get("phase")==0
        and case.get("stock_slippage_bps")==15 and case.get("initial_cash")==200000
        and case.get("period")==dict(start="2015-01-05",end="2026-10-23") and pin is REFERENCE_PIN
        and "accounting_input_scenario" in doc and doc["accounting_input_scenario"] is None
        and "compensation_share_credit" not in doc.get("execution_input_audit",{})
        and isinstance(doc.get("inputs"),list)
        and not any("share_credit" in str(item.get("dataset","")).lower() for item in doc["inputs"])
        and doc.get("archived_raw_sha256")=={"raw/"+name:value for name,value in LEGACY_REFERENCE_RAW_SHA256.items()})


def preflight(protocol,root):
    """先完整状态，再源/输入/审计/文件指纹；此函数不读取任何财富CSV。"""
    cases=protocol["cases"]
    if (len(cases)!=42 or len({c["id"] for c in cases})!=42
            or sum(c["run_required"] for c in cases)!=41):raise ValueError("complete42 registry required")
    records=[];missing=[]
    for case in cases:
        folder=Path(root)/case["id"] if case["run_required"] else reference_folder(case)
        path=folder/"manifest.json"
        expected="passed-private-account" if case["group"]=="standalone-stock" else "passed-independent-joint-account"
        if not path.is_file():missing.append(case["id"]);continue
        doc=read_json(path)
        if doc.get("status")!=expected:missing.append(case["id"]);continue
        records.append(dict(case=case,folder=folder,document=doc))
    if missing:raise ValueError("complete42 status gate: "+",".join(missing))
    preserved=protocol.get("source_correction",{}).get("preserved_standalone_accounts",{})
    controls=protocol.get("source_correction",{}).get("preserved_control_accounts",{})
    expected_preserved={c["id"] for c in cases if c["run_required"] and c["group"]=="standalone-stock"}
    if set(preserved)!=expected_preserved:raise ValueError("exact17 preserved original account bindings required")
    if set(controls)!={c["id"] for c in cases if c["group"]=="joint-controls"}:
        raise ValueError("exact2 preserved control account bindings required")
    for row in records:
        case,folder,doc=row["case"],row["folder"],row["document"]
        if doc.get("parameters")!=expected_parameters(case):raise ValueError("registered cost/capital parameters differ: "+case["id"])
        if doc.get("source",{}).get("kind")!="local-reference":raise ValueError("local-reference provenance required")
        pin=None
        if case["group"]=="standalone-stock":
            if doc.get("variant")!="low_touch" or doc.get("phase")!=case["phase"] or doc.get("execution_delay_sessions",0)!=0:
                raise ValueError("registered original stock identity differs")
            pin=preserved[case["id"]] if case["run_required"] else REFERENCE_PIN
            _pin_files(folder,pin)
            if case["run_required"]:
                if (digest(doc.get("execution_source_sha256",{}))!=pin.get("execution_source_window_sha256")
                        or digest(doc.get("execution_input_audit",{}))!=pin.get("execution_input_audit_sha256")):
                    raise ValueError("preserved original source/input window differs")
            manifests=protocol["frozen_inputs"].get("stock_input_manifest_sha256")
            if manifests is not None and doc.get("execution_input_audit",{}).get("input_manifest_sha256")!=manifests:
                raise ValueError("original stock input versions differ")
            audits={name:read_json(folder/name) for name in ("validation.json","execution-audit.json")}
            physical=audits["validation.json"];execution=audits["execution-audit.json"]
            if (physical.get("all_passed") is not True or physical.get("scope")!="full-ledger"
                    or execution.get("blocking_action_events")!=[] or execution.get("executed_quote_issues")!=0):
                raise ValueError("original stock independent ledger/path audit required")
            row["source_role"]="preserved-original-stock" if case["run_required"] else "existing-reference"
        else:
            if digest(doc.get("case",{}))!=digest(case):raise ValueError("registered joint identity differs")
            if case["id"] in controls:
                pin=controls[case["id"]]
                for name,key in (("manifest.json","manifest_sha256"),("physical-validation.json","physical_validation_sha256"),
                                 ("capital-validation.json","capital_validation_sha256")):
                    if not (folder/name).is_file() or sha(folder/name)!=pin.get(key):raise ValueError("preserved control artifact differs")
                if (digest(doc.get("execution_source_sha256",{}))!=pin.get("execution_source_window_sha256")
                        or doc.get("published_bundle")!=pin.get("published_bundle")
                        or pin.get("frozen_input_version")!=digest(protocol["frozen_inputs"])):
                    raise ValueError("preserved control source/input/bundle differs")
                row["source_role"]="preserved-original-control"
            else:
                if doc.get("execution_source_sha256")!=protocol["frozen_source_sha256"]:
                    raise ValueError("current frozen joint source differs")
                row["source_role"]="current-frozen-joint"
            versions=[x.get("version") for x in doc.get("inputs",[]) if x.get("dataset")=="frozen-capital-study-inputs"]
            if versions!=[digest(protocol["frozen_inputs"])]:raise ValueError("current frozen joint input differs")
            audits={name:read_json(folder/name) for name in ("physical-validation.json","capital-validation.json")}
            physical=audits["physical-validation.json"];capital=audits["capital-validation.json"]
            if (physical.get("all_passed") is not True or physical.get("scope")!="full-ledger" or physical.get("issues",[])
                    or capital.get("all_passed") is not True or capital.get("scope")!="ownership-ledger"
                    or capital.get("issues",[])
                    or capital.get("checks",{}).get("upstream-intent-validation") is not True):
                raise ValueError("both full physical and full-intent capital audits required")
        raw=folder/"raw"
        required=set(BASE_TABLES)|(set(JOINT_TABLES) if case["group"]!="standalone-stock" else set())
        if case["mode"]!="core":required.add("lifecycle")
        if case["mode"]=="low_touch" and not legacy_creditless_reference(case,doc,pin):
            required.update(("share_credit_inputs","share_credits"))
        if case["group"]!="standalone-stock" and case["mode"]!="core":required.add("instrument_rules")
        if not raw.is_dir() or any(not (raw/(name+".csv.gz")).is_file() for name in required):
            raise ValueError("complete published account tables required: "+case["id"])
        if case["group"]!="standalone-stock" and not (raw/"native-events.jsonl.gz").is_file():
            raise ValueError("published native event stream required")
        files=list(raw.iterdir())
        if any(not f.is_file() for f in files):raise ValueError("unexpected raw directory")
        hashes={f.name:sha(f) for f in sorted(files)}
        if pin is not None:
            wanted=pin.get("raw_artifact_sha256")
            if wanted is None:wanted={k.removeprefix("raw/"):v for k,v in doc.get("archived_raw_sha256",{}).items()}
            if hashes!=wanted:raise ValueError("original raw artifact identity differs: "+case["id"])
        if case["group"]!="standalone-stock":
            binding=doc.get("published_bundle",{})
            expected=binding.get("uncompressed_content_sha256",{})
            if (binding.get("schema_version")!=1 or binding.get("encoding")!="uncompressed-utf8"
                    or set(expected)!=set(hashes) or binding.get("bundle_sha256")!=digest(expected)):
                raise ValueError("original audited joint bundle identity required")
            for filename,value in expected.items():
                with gzip.open(raw/filename,"rb") as stream:observed=hashlib.sha256(stream.read()).hexdigest()
                if observed!=value:raise ValueError("original audited joint content changed: "+filename)
            wanted_audits=doc.get("audit_artifact_sha256",{})
            if set(wanted_audits)!=set(audits):raise ValueError("original audit file bindings required")
            for name,audit in audits.items():
                if audit.get("published_bundle")!=binding or sha(folder/name)!=wanted_audits[name]:
                    raise ValueError("audit file does not cover original published bundle")
        row.update(audits=audits,raw_hashes=hashes,manifest_sha256=sha(folder/"manifest.json"),
                   audit_hashes={name:sha(folder/name) for name in audits})
    return records


def read_frame(folder,name):
    frame=pd.read_csv(Path(folder)/"raw"/(name+".csv.gz"),float_precision="round_trip")
    if "trade_date" in frame:frame["trade_date"]=pd.to_datetime(frame.trade_date)
    for field in ("total_value","cash","cash_ratio","daily_return","positions_value","receivables","market_value",
                  "shares","close","gross_value","commission","stamp_tax","transfer_fee","total_fee","amount"):
        if field in frame:frame[field]=pd.to_numeric(frame[field],errors="raise")
    return frame


def wealth_metrics(equity,trades,initial):
    if (equity.empty or equity.trade_date.duplicated().any() or not equity.trade_date.is_monotonic_increasing
            or not np.isfinite(equity.total_value).all() or equity.total_value.le(0).any()):
        raise ValueError("invalid actual wealth calendar/values")
    daily=equity.total_value.to_numpy()/np.r_[float(initial),equity.total_value.to_numpy()[:-1]]-1.
    if not np.allclose(daily,equity.daily_return,rtol=1e-10,atol=1e-12):raise ValueError("reported daily return differs from actual NAV")
    if not np.allclose(equity.cash/equity.total_value,equity.cash_ratio,rtol=1e-10,atol=1e-12):raise ValueError("reported cash ratio differs")
    return performance_metrics(equity.assign(daily_return=daily),trades,trading_days=250)


def _check_metrics(actual,reported,fields=None):
    for field in fields or actual:
        value=actual[field]
        if field not in reported:raise ValueError("published wealth metric missing: "+field)
        expected=reported.get(field)
        if isinstance(value,dict):
            if not isinstance(expected,dict) or set(value)!=set(expected) or any(not np.isclose(v,expected[k],rtol=1e-9,atol=1e-11) for k,v in value.items()):
                raise ValueError("published yearly metrics differ")
        elif not ((not np.isfinite(value) and expected is None) or expected is not None
                  and np.isclose(value,expected,rtol=1e-9,atol=1e-11,equal_nan=True)):
            raise ValueError("published wealth metric differs: "+field)


def sleeve_drift(case_id,equity,sleeves,*,satellite_target=.2):
    if sleeves.duplicated(["trade_date","sleeve"]).any():raise ValueError("duplicate sleeve day")
    totals=sleeves.groupby("trade_date")[["cash","positions_value","receivables","total_value"]].sum()
    master=equity.set_index("trade_date")
    if not totals.index.equals(master.index):raise ValueError("sleeve calendar differs")
    for key in ("cash","positions_value","total_value"):
        if not np.allclose(totals[key],master[key],rtol=1e-10,atol=1e-6):raise ValueError("sleeve/master value differs")
    wide=sleeves.pivot(index="trade_date",columns="sleeve",values="total_value")
    if set(wide)!={"core","satellite"}:raise ValueError("both sleeve records required")
    daily=equity[["trade_date","total_value","cash_ratio"]].copy()
    daily.insert(0,"case_id",case_id)
    for owner in ("satellite","core"):
        daily[owner+"_nav_weight"]=daily.trade_date.map(wide[owner])/daily.total_value
    daily["satellite_target_fraction"]=satellite_target
    daily["satellite_deviation_from_month_start_target"]=daily.satellite_nav_weight-satellite_target
    if "target_nav" in sleeves:
        targets=sleeves[sleeves.sleeve.eq("satellite")].set_index("trade_date").target_nav
        daily["satellite_frozen_month_target_nav"]=daily.trade_date.map(targets)
    aggregate=dict(case_id=case_id)
    for field in ("satellite_nav_weight","core_nav_weight","cash_ratio"):
        for label,value in (("min",daily[field].min()),("median",daily[field].median()),("p95",daily[field].quantile(.95)),("max",daily[field].max())):
            aggregate[field+"_"+label]=float(value)
    runs=RISK._runs(daily.satellite_deviation_from_month_start_target.abs().gt(1e-10),daily.trade_date)
    aggregate["longest_deviation_sessions"]=max([r["sessions"] for r in runs] or [0])
    return daily,aggregate


def security_weights(equity,holdings,sleeve_holdings):
    """经济归属加总回主账；证券权重与含cash/应收的袖套NAV权重分别报告。"""
    keys=["trade_date","symbol"]
    if sleeve_holdings.duplicated(keys+["sleeve"]).any():raise ValueError("duplicate sleeve security ownership")
    totals=sleeve_holdings.groupby(keys)[["shares","market_value"]].sum()
    physical=holdings.set_index(keys)[["shares","market_value"]]
    if set(totals.index)!=set(physical.index):raise ValueError("sleeve securities differ from master holdings")
    totals=totals.reindex(physical.index)
    if not np.array_equal(totals.shares,physical.shares) or not np.allclose(totals.market_value,physical.market_value,rtol=1e-10,atol=1e-6):
        raise ValueError("sleeve/master security conservation differs")
    dates=pd.DatetimeIndex(equity.trade_date);nav=equity.set_index("trade_date").total_value
    output=pd.DataFrame(index=dates)
    for owner in ("satellite","core"):
        values=sleeve_holdings[sleeve_holdings.sleeve.eq(owner)].groupby("trade_date").market_value.sum()
        output[owner+"_security_nav_weight"]=values.reindex(dates,fill_value=0.)/nav
    stocks=holdings[~holdings.symbol.isin(RUNNER.CONTROLLER.KNOWN_ETFS)].groupby("trade_date").market_value.sum()
    output["stock_security_nav_weight"]=stocks.reindex(dates,fill_value=0.)/nav
    return output.reset_index(names="trade_date")


def inclusive_increment(value,reference,bound,*,minimum):
    """按未四舍五入的指标十进制表示作硬边界比较；0允许，不添加经验容差。"""
    if not all(np.isfinite(x) for x in (value,reference,bound)):return False
    difference=Decimal(str(value))-Decimal(str(reference));limit=Decimal(str(bound))
    return difference>=limit if minimum else difference<=limit


def capital_decision(frame,protocol):
    full=frame[frame.period.eq("full")].set_index("case_id")
    contract=protocol["investment_contract"];g=contract["acceptance_gates"]
    candidate=full.loc[contract["registered_scope_proposal"]["primary_case"]]
    h1=full.loc["h1-core-100__capital-1000000"];market=full.loc["joint-market-20-core-80__capital-1000000"]
    primary=g["primary_phase0_30bp"];stress=g["phase0_50bp_stress"]
    checks=dict(cagr_vs_h1=inclusive_increment(candidate.annualized_return,h1.annualized_return,primary["cagr_increment_vs_h1_min"],minimum=True),
        cagr_vs_market=inclusive_increment(candidate.annualized_return,market.annualized_return,primary["cagr_increment_vs_market20_core80_min"],minimum=True),
        sharpe_vs_both=all(np.isfinite(x.sharpe) for x in (candidate,h1,market)) and candidate.sharpe>=max(h1.sharpe,market.sharpe),
        drawdown_vs_h1=inclusive_increment(candidate.maximum_drawdown,h1.maximum_drawdown,primary["maximum_drawdown_extra_vs_h1_max"],minimum=False))
    phases=full[full.group.eq("joint-original-period")&full.slippage_bps.eq(30)]
    if len(phases)!=6 or sorted(phases.phase)!=[0,5,10,15,20,25]:raise ValueError("all six30bp phases required")
    exact_increments=sorted(Decimal(str(x))-Decimal(str(market.annualized_return)) for x in phases.annualized_return)
    median_increment=(exact_increments[2]+exact_increments[3])/2
    positive_count=sum(x>0 for x in exact_increments)
    distribution=g["phase_distribution_30bp"]
    checks.update(positive_phases=positive_count>=distribution["positive_cagr_increment_vs_market_control_at_least"],
        median_phase_increment=median_increment>0)
    adverse=full.loc["joint-low-touch-20-core-80__phase-00__slip-50bp__capital-1000000"]
    checks.update(stress_cagr=inclusive_increment(adverse.annualized_return,h1.annualized_return,stress["cagr_increment_vs_h1_min"],minimum=True),
        stress_drawdown=inclusive_increment(adverse.maximum_drawdown,h1.maximum_drawdown,stress["maximum_drawdown_extra_vs_h1_max"],minimum=False))
    a=full.loc["common-low-touch-20-core-80"];b=full.loc["common-smallcap-etf-20-core-80"]
    finite=all(np.isfinite(r[k]) for r in (a,b) for k in ("annualized_return","sharpe","maximum_drawdown"))
    dominates=finite and b.annualized_return>=a.annualized_return and b.sharpe>=a.sharpe and b.maximum_drawdown<=a.maximum_drawdown and (
        b.annualized_return>a.annualized_return or b.sharpe>a.sharpe or b.maximum_drawdown<a.maximum_drawdown)
    numeric_pass=all(checks.values())
    checks["not_dominated_by_smallcap_etf"]=not dominates if finite else None
    passed=all(checks.values()) if finite else None
    return dict(status="incomplete" if not finite else "passed" if passed else "failed",
        historical_utility_gates_passed=passed,known_numeric_thresholds_passed=numeric_pass,
        checks={k:bool(v) if v is not None else None for k,v in checks.items()},
        smallcap_etf_dominates_active=bool(dominates) if finite else None,positive_30bp_phase_count=positive_count,
        smallcap_style_comparison_defined=finite,
        median_30bp_cagr_increment_vs_market=float(median_increment),
        frozen_thresholds=g,capital_approved=False,deployment=False,
        interpretation="固定历史资金效用门；相位并非独立历史，完成比较不构成新的未见历史或前向实绩。")


def analyze(records,protocol):
    summaries=[];years=[];equities={};risks=[];pressures=[];drifts=[];drift_summary=[];transfers=[];fees=[];stale=[];cash_sources=[]
    main_calendar=None;common_calendar=None
    for item in records:
        c,folder,doc=item["case"],item["folder"],item["document"]
        eq,tx,held=(read_frame(folder,name) for name in ("equity","trades","holdings"))
        metrics=wealth_metrics(eq,tx,c["initial_cash"]);_check_metrics(metrics,doc["metrics"])
        physical=item["audits"].get("physical-validation.json",item["audits"].get("validation.json"))
        _check_metrics(metrics,physical["metrics_recomputed"],CORE_METRICS)
        if str(eq.trade_date.iloc[0].date())!=c["period"]["start"] or str(eq.trade_date.iloc[-1].date())!=c["period"]["end"]:
            raise ValueError("actual wealth period differs from frozen case")
        calendar=pd.DatetimeIndex(eq.trade_date)
        if c["group"]=="common-listed-period":
            if common_calendar is None:common_calendar=calendar
            elif not calendar.equals(common_calendar):raise ValueError("common four calendars differ")
        else:
            if main_calendar is None:main_calendar=calendar
            elif not calendar.equals(main_calendar):raise ValueError("main account calendars differ")
        values=held.groupby("trade_date").market_value.sum().reindex(calendar,fill_value=0.)
        if not np.allclose(values,eq.positions_value,rtol=1e-9,atol=1e-6):raise ValueError("actual holdings and NAV positions differ")
        equities[c["id"]]=eq
        for period,start,end in CONTROLS.STAGES:
            sample=eq[eq.trade_date.between(start,end)]
            if sample.empty:continue
            selected=tx[tx.trade_date.between(start,end)]
            m=performance_metrics(sample,selected,trading_days=250);m.pop("yearly_returns");m.pop("turnover")
            m["annualized_two_sided_turnover"]=float(selected.gross_value.sum()/sample.total_value.mean()/(len(sample)/250.))
            if period=="full":
                days=(eq.trade_date.iloc[-1]-eq.trade_date.iloc[0]).days
                m["calendar_cagr_first_to_last_record"]=(eq.total_value.iloc[-1]/c["initial_cash"])**(365.25/days)-1 if days else np.nan
            summaries.append(dict(case_id=c["id"],group=c["group"],mode=c["mode"],phase=c.get("phase"),
                slippage_bps=c.get("stock_slippage_bps"),period=period,actual_start=str(sample.trade_date.iloc[0].date()),
                actual_end=str(sample.trade_date.iloc[-1].date()),**m))
        years.extend(dict(case_id=c["id"],year=int(y),net_return=r) for y,r in metrics["yearly_returns"].items())
        daily,risk,_,pressure=RISK.diagnose_case(c["id"],eq,held)
        daily["security_nav_weight"]=eq.positions_value.to_numpy()/eq.total_value.to_numpy()
        daily["net_receivable_nav_weight"]=(eq.total_value-eq.cash-eq.positions_value).to_numpy()/eq.total_value.to_numpy()
        risk.update(average_security_nav_weight=float(daily.security_nav_weight.mean()),
                    average_net_receivable_nav_weight=float(daily.net_receivable_nav_weight.mean()))
        risks.append(risk);pressures.append(pressure);stale.append(daily)
        slippage=0.
        for t in tx.itertuples():
            rate=.001 if t.symbol in RUNNER.CONTROLLER.KNOWN_ETFS else c.get("stock_slippage_bps",30)/10000.
            raw_open=t.price/(1+rate if t.side=="buy" else 1-rate)
            slippage+=t.filled_shares*abs(t.price-raw_open)
        fees.append(dict(case_id=c["id"],model_slippage_cny=float(slippage),
            **{key:float(tx[key].sum()) for key in ("commission","stamp_tax","transfer_fee","total_fee")}))
        if c["group"]!="standalone-stock":
            sleeves=read_frame(folder,"sleeve_equity")
            daily,aggregate=sleeve_drift(c["id"],eq,sleeves,satellite_target=0. if c["mode"]=="core" else .2)
            daily=daily.merge(security_weights(eq,held,read_frame(folder,"sleeve_holdings")),on="trade_date",validate="one_to_one")
            for owner in ("satellite","core"):
                part=sleeves[sleeves.sleeve.eq(owner)].set_index("trade_date")
                for field in ("cash","receivables"):
                    daily[owner+"_"+field+"_nav_weight"]=daily.trade_date.map(part[field])/daily.total_value
            for field in ("stock_security_nav_weight","satellite_security_nav_weight","core_security_nav_weight"):
                aggregate.update({field+"_"+label:float(value) for label,value in
                    (("min",daily[field].min()),("median",daily[field].median()),("p95",daily[field].quantile(.95)),("max",daily[field].max()))})
            drifts.append(daily);drift_summary.append(aggregate)
            transfer=read_frame(folder,"capital_transfers");transfer.insert(0,"case_id",c["id"]);transfers.append(transfer)
            flows=read_frame(folder,"sleeve_cash").groupby(["sleeve","event"],dropna=False).amount.agg(["count","sum"]).reset_index()
            flows.insert(0,"case_id",c["id"]);cash_sources.append(flows)
    if not common_calendar.equals(main_calendar[main_calendar>=common_calendar[0]]):raise ValueError("2017 common dates must be the same source calendar")
    frame=pd.DataFrame(summaries);full=frame[frame.period.eq("full")]
    phases=full[full.group.isin(["standalone-stock","joint-original-period"])].assign(variant=lambda f:f.group)
    phase_stats=MATRIX.phase_distribution(phases)
    contrasts=[];monthly_tables=[];intervals=[];increments=[]
    for group in ("main","common"):
        cases=[r["case"] for r in records if (r["case"]["group"]=="common-listed-period")== (group=="common")]
        months=pd.DataFrame({c["id"]:CONTROLS.monthly_returns(equities[c["id"]]) for c in cases})
        if months.isna().any().any():raise ValueError("synchronous monthly account coverage differs")
        diffs={}
        active=[c for c in cases if c["group"]=="joint-original-period" or c["id"]=="common-low-touch-20-core-80"]
        controls=(["h1-core-100__capital-1000000","joint-market-20-core-80__capital-1000000"] if group=="main" else
                  ["common-h1-core-100","common-market-20-core-80","common-smallcap-etf-20-core-80"])
        indexed=full.set_index("case_id")
        for c in active:
            for control in controls:
                label=c["id"]+"__minus__"+control;diffs[label]=months[c["id"]]-months[control]
                increments.append(dict(case_id=c["id"],control=control,period_group=group,
                    **{key+"_increment":float(indexed.loc[c["id"],key]-indexed.loc[control,key])
                       for key in ("annualized_return","maximum_drawdown","sharpe","annualized_volatility","longest_underwater_trading_days")}))
        paired=pd.DataFrame(diffs);ci=CONTROLS.synchronous_block_intervals(paired);ci.insert(0,"period_group",group)
        intervals.append(ci);paired.insert(0,"period_group",group);paired.index.name="month";contrasts.append(paired)
        months.insert(0,"period_group",group);months.index.name="month";monthly_tables.append(months)
    return dict(tables={"account-summary.csv":frame,"yearly-returns.csv":pd.DataFrame(years),
        "phase-distributions.csv":phase_stats,"paired-account-increments.csv":pd.DataFrame(increments),
        "block-intervals.csv":pd.concat(intervals,ignore_index=True),"fees.csv":pd.DataFrame(fees),
        "stale-quote-and-cash-diagnostics.csv":pd.DataFrame(risks),"stale-snapshot-pressure.csv":pd.concat(pressures,ignore_index=True),
        "stale-exposure-daily.csv.gz":pd.concat(stale,ignore_index=True),"sleeve-drift-daily.csv.gz":pd.concat(drifts,ignore_index=True),
        "sleeve-drift-summary.csv":pd.DataFrame(drift_summary),"capital-transfers.csv.gz":pd.concat(transfers,ignore_index=True),
        "sleeve-cash-flow-sources.csv":pd.concat(cash_sources,ignore_index=True)},
        monthly=monthly_tables,differences=contrasts,decision=capital_decision(frame,protocol))


def _unchanged(records):
    for r in records:
        folder=r["folder"]
        if sha(folder/"manifest.json")!=r["manifest_sha256"]:raise ValueError("account manifest changed during summary")
        if any(sha(folder/name)!=value for name,value in r["audit_hashes"].items()):raise ValueError("independent audit changed during summary")
        if {f.name:sha(f) for f in (folder/"raw").iterdir()}!=r["raw_hashes"]:raise ValueError("raw changed during summary")


def archive(root,output,protocol_path):
    protocol=RUNNER.read_protocol(protocol_path);protocol_sha=sha(protocol_path)
    records=preflight(protocol,root)  # 全42通过前，连analyze都不能进入。
    result=analyze(records,protocol);_unchanged(records)
    if sha(protocol_path)!=protocol_sha:raise ValueError("capital protocol changed during summary")
    output=Path(output).resolve()
    if any(output==r["folder"].resolve() or output in r["folder"].resolve().parents
           or r["folder"].resolve() in output.parents for r in records):raise ValueError("archive overlaps original account")
    if any((r["folder"]/"raw"/name).stat().st_size>25*1024*1024 for r in records for name in r["raw_hashes"]):
        raise ValueError("compressed raw artifact exceeds25MB; retain privately and resolve export before archive")
    output.mkdir(parents=True,exist_ok=True);provenance=[]
    for r in records:
        case=r["case"];row=dict(case=case,source_role=r["source_role"],manifest_sha256=r["manifest_sha256"],
            original_execution_source_sha256=r["document"]["execution_source_sha256"],raw_sha256=r["raw_hashes"],audit_sha256=r["audit_hashes"])
        if case["run_required"]:
            target=output/case["id"]
            if (target/"raw").exists():shutil.rmtree(target/"raw")
            (target/"raw").mkdir(parents=True)
            for name in r["raw_hashes"]:shutil.copyfile(r["folder"]/"raw"/name,target/"raw"/name)
            for name in ("manifest.json",*r["audits"]):shutil.copyfile(r["folder"]/name,target/name)
            if {f.name:sha(f) for f in (target/"raw").iterdir()}!=r["raw_hashes"]:raise ValueError("archive raw copy or inventory differs")
            if sha(target/"manifest.json")!=r["manifest_sha256"] or any(sha(target/name)!=value for name,value in r["audit_hashes"].items()):
                raise ValueError("archive manifest or audit copy differs from original preflight identity")
        else:row["existing_reference"]=(HERE/case["existing_reference"]).relative_to(ROOT).as_posix()
        provenance.append(row)
    for name,frame in result["tables"].items():frame.to_csv(output/name,index=False)
    for group,months,diffs in zip(("main","common"),result["monthly"],result["differences"]):
        months.to_csv(output/(group+"-monthly-account-returns.csv"));diffs.to_csv(output/(group+"-monthly-paired-differences.csv"))
    write_json(output/"capital-decision.json",result["decision"]);write_json(output/"execution-provenance.json",provenance)
    write_json(output/"validation.json",dict(all_passed=True,registered_entries=42,new_entries=41,existing_references=1,
        preserved_original_stock_accounts=17,preserved_original_control_accounts=2,current_frozen_source_accounts=22,all_registered_groups_complete=True,
        wealth_metrics_recomputed=True,raw_price_reaudit_at_summary=False,all_archived_raw_copied_exactly=True,
        snapshot_haircuts_are_not_exits=True,source_window_override_or_relabel=False))
    decision=result["decision"]
    outcome=("未完成：2017小盘反证含未定义的必需指标，保留事实，暂不能作资金采用判断。" if decision["status"]=="incomplete" else
             "通过" if decision["historical_utility_gates_passed"] else "未通过；结束本轮固定资本规格，不据此调整权重、相位或调拨频率。")
    lines=["# 固定20%卫星资本实验", "", "全部42项均通过登记、来源及原独立审计门后发布。41项实际新账户按原来源归档，既有20万元phase0/15bp只引用；没有缩放或拼接独立净值。", "",
        "联合账户初始100万元，月首目标20%卫星、80%既有H1核心；独立股票账户初始20万元。phase0/30bp为唯一主规格，其余相位与费用完整报告。股票每边15/30/50bp、ETF每边10bp，佣金每边3bp且最低5元，历史股票印花与过户费沿原合同；股票现金及送股税按20%固定预留压力入账，未复刻个人FIFO扣款时点，ETF投资人税为0。费用与滑点已进入各自净值，不重复扣减；容量为此前20条实际成交份额中位数的1%，现金利率0。", "",
        "## 历史资金效用门", "",outcome, "",
        "|固定条件|结果|", "|---|---|"]
    lines.extend("|"+key+"|"+("未定义" if value is None else "通过" if value else "未通过")+"|" for key,value in decision["checks"].items())
    lines.extend(["", "## 全部账户", "", "|账户|250日年化|最大回撤|Sharpe|双边年换手|最长水下交易日|平均现金|",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for r in result["tables"]["account-summary.csv"].query("period == 'full'").itertuples():
        lines.append(f"|{r.case_id}|{r.annualized_return:.2%}|{r.maximum_drawdown:.2%}|{r.sharpe:.3f}|{r.annualized_two_sided_turnover:.2f}|{r.longest_underwater_trading_days}|{r.average_cash_ratio:.2%}|")
    lines.extend(["", "## 证据范围", "", "年化和Sharpe按250交易日、无风险利率0；2026年为截至10月23日的部分年份。阶段表保留各账户实际覆盖日期，2017共同期不冒充2015起完整历史。", "",
        "[相位分布](phase-distributions.csv)、[逐年](yearly-returns.csv)、[全部阶段](account-summary.csv)、[配对增量与2017反证](paired-account-increments.csv)及[费用](fees.csv)完整保留。12月循环块5000次区间在每个固定共同区间内共用重抽月份，见[同步月差区间](block-intervals.csv)；相位不视为独立历史，区间跨零不单独决定资金采用。", "",
        "20%为月首资本目标。袖套实际权重、现金、应收、调拨不足和偏离期均保留；旧价30%/50%折价仅为单时点NAV损失，不生成清算现金、不与历史最大回撤相加。", "",
        "本次重新计算实际财富指标，并保留原物理与资本审计；未重新载入全量行情核源。历史输入仍是公共历史重建，停牌旧价计量及开盘代理的局限保留。", "",
        "17项股票与2项控制保留自身原运行源码窗口；其余22项使用本轮冻结源。已见历史不恢复未见身份。资金效用门通过只支持固定候选，下一步仍须冻结规则后的新证据；本报告不部署或自动批准真实资金。"])
    (output/"report.md").write_text("\n".join(lines)+"\n")
    write_local_result_manifest(output,dict(study_id="amihud-low-touch-satellite-capital",platform="local-python",
        status="complete-registered-capital-comparison",capital_decision_status=decision["status"],
        period=protocol["investment_contract"]["period"],registered_entries=42,
        new_accounts=41,existing_references=1,protocol_sha256=protocol_sha,contract_sha256=protocol["contract_sha256"],
        frozen_input_version=digest(protocol["frozen_inputs"]),capital_approved=False,deployment=False,
        metrics="account-summary.csv",report="report.md",capital_decision="capital-decision.json",provenance="execution-provenance.json"),
        source_paths=[Path(__file__),HERE/"summarize_controls.py",HERE/"summarize_matrix.py",HERE/"risk_diagnostics.py",HERE/"run_satellite_matrix.py"]+
            ([Path(protocol_path)] if Path(protocol_path).resolve().is_relative_to(ROOT) else []),repo_root=ROOT)
    return result["decision"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/cases")
    parser.add_argument("--protocol",type=Path,default=HERE/"satellite-capital-protocol.json")
    parser.add_argument("--archive",action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/amihud-satellite/summary")
    args=parser.parse_args()
    if args.archive:
        decision=archive(args.input,args.output,args.protocol)
        print(json.dumps(dict(status="complete42-archived",historical_utility_gates_passed=decision["historical_utility_gates_passed"],deployment=False)))
    else:
        rows=preflight(RUNNER.read_protocol(args.protocol),args.input)
        print(json.dumps(dict(status="complete42-metadata-verified-no-wealth-read",registered_entries=len(rows),wealth_read=False)))


if __name__=="__main__":main()
