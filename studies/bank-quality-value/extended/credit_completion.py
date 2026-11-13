"""同报告期关注贷款与信用缓冲的匹配检验。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.result_export import input_summary,local_code_source,prepare_result_directory,write_result_manifest
from run_extended import BASE,HERE,ROOT,ResearchMarket,base,guarded_financials,simulate


CREDIT_COLUMNS=["symbol","credit_report_date","credit_notice_date","credit_npl_ratio",
    "credit_provision_ratio","credit_provision_source","credit_attention_ratio","credit_buffer","attention_url",
    "attention_scope","attention_confidence","attention_npl_difference","attention_loan_total_error"]
FACTORS=["reported_credit_proxy","complete_credit_half","complete_credit",
         "complete_credit_positive","complete_credit_buffer"]


def load_attention(path,use_supplements=True):
    path=Path(path)
    frame=pd.read_csv(path) if path.suffix==".csv" else pd.read_parquet(path)
    if not use_supplements:
        for name in ["report_date","notice_date"]:
            frame[name]=pd.to_datetime(frame[name])
        return frame
    folder=ROOT/"data/quant-research/experiments/bank-credit-completion"
    reviews=folder/"source-probes/attention-review.json"
    replacements=[]
    if reviews.exists() and "id" in frame:
        for row in json.loads(reviews.read_text()).get("records",[]):
            mask=(frame.symbol.eq(row["symbol"])&frame.id.astype(str).eq(str(row["id"]))
                &pd.to_numeric(frame.attention_ratio,errors="coerce").sub(row["inspected_attention_ratio"]).abs().lt(1e-8)
                &frame.method.eq(row["inspected_method"]))
            frame.loc[mask,"review_verified"]=bool(row.get("verified",False))
            frame.loc[mask,"review_rejected"]=not bool(row.get("verified",False))
            if row.get("verified") and row.get("observed_scope")=="group":
                frame.loc[mask,"scope"]="group"
            if row.get("replacement") and mask.any():
                record=frame.loc[mask].iloc[0].to_dict()
                record.update(row["replacement"],review_rejected=False,review_verified=True)
                replacements.append(record)
    files=[folder/"source-probes/attention-supplements.json",folder/"beijing-review.json",
           folder/"source-probes/bocom-supplement.json",folder/"zheshang-supplement.json",
           folder/"source-probes/citic-supplement.json",folder/"minsheng-supplement.json"]
    for source in files:
        if not source.exists():
            continue
        body=json.loads(source.read_text())
        rows=body.get("records",body.get("data",[])) if isinstance(body,dict) else body
        for row in rows:
            if "attention_ratio" in row and "notice_date" in row and "report_date" in row:
                replacements.append(row)
    if replacements:
        frame=pd.concat([frame,pd.DataFrame(replacements)],ignore_index=True)
    for name in ["report_date","notice_date"]:
        frame[name]=pd.to_datetime(frame[name])
    provision=folder/"provision-validated.parquet"
    if provision.exists():
        p=pd.read_parquet(provision)
        p["report_date"]=pd.to_datetime(p.report_date)
        p["id"]=p.id.astype(str)
        frame["id"]=frame.id.astype(str)
        fields=[c for c in p if c.startswith("reported_provision_") or c.startswith("reported_loan_provision_")]
        p=p[["symbol","id","report_date"]+fields].drop_duplicates(["symbol","id","report_date"],keep="last")
        frame=frame.merge(p,on=["symbol","id","report_date"],how="left",suffixes=("","_supplement"))
        for col in fields:
            if col+"_supplement" in frame:
                frame[col]=frame[col].combine_first(frame[col+"_supplement"])
                frame=frame.drop(columns=col+"_supplement")
    return frame


def coherent_credit_snapshot(attention,bank_extra,observation_date,max_age_days=550,scope_tolerance=.01,prefer_reported=True,return_evidence=False):
    if attention.empty or bank_extra.empty:
        return pd.DataFrame(columns=CREDIT_COLUMNS)
    date=pd.Timestamp(observation_date).normalize()
    att=attention.copy()
    for name in ["report_date","notice_date"]:
        att[name]=pd.to_datetime(att[name])
    att["update_date"]=att.notice_date
    att=guarded_financials(att)
    att=att[att.notice_date.le(date)&att.report_date.le(date)
            &att.report_date.ge(date-pd.Timedelta(days=max_age_days))].copy()
    att["attention_ratio"]=pd.to_numeric(att.attention_ratio,errors="coerce")
    att=att[att.attention_ratio.between(0,30)].copy()
    rejected=att.get("review_rejected",pd.Series(False,index=att.index)).eq(True)
    att=att[~rejected].copy()
    confidence=att.get("confidence",pd.Series("",index=att.index))
    agreement=pd.to_numeric(att.get("ratio_amount_difference",pd.Series(np.nan,index=att.index)),errors="coerce")
    classification=pd.to_numeric(att.get("classification_sum",pd.Series(np.nan,index=att.index)),errors="coerce")
    manual=(att.get("manual_verified",pd.Series(False,index=att.index)).eq(True)
            |att.get("review_verified",pd.Series(False,index=att.index)).eq(True))
    verified=confidence.eq("high")|agreement.le(.08)|(classification-100).abs().le(.15)|manual
    att=att[verified].copy()
    if att.empty:
        return pd.DataFrame(columns=CREDIT_COLUMNS)
    extra=bank_extra.copy()
    for col in ["report_date","notice_date","update_date"]:
        extra[col]=pd.to_datetime(extra[col])
    extra=guarded_financials(extra)
    extra=extra[extra.notice_date.le(date)&extra.report_date.le(date)]
    extra=extra.sort_values(["symbol","report_date","notice_date","update_date"]).drop_duplicates(["symbol","report_date"],keep="last")
    att=att.rename(columns={"notice_date":"attention_notice_date"})
    extra_columns=["symbol","report_date","notice_date","npl_ratio","provision_coverage","loan_provision_ratio"]
    if "source_gross_loans" in extra:
        extra_columns.append("source_gross_loans")
    joined=att.merge(extra[extra_columns],
                     on=["symbol","report_date"],how="inner")
    if joined.empty:
        return pd.DataFrame(columns=CREDIT_COLUMNS)
    reserve=joined.loan_provision_ratio.fillna(joined.npl_ratio*joined.provision_coverage/100)
    reserve_source=pd.Series("api",index=joined.index)
    if prefer_reported:
        loan=pd.to_numeric(joined.get("reported_loan_provision_ratio",pd.Series(np.nan,index=joined.index)),errors="coerce")
        loan=loan.where(joined.get("reported_loan_provision_ratio_scope",pd.Series("",index=joined.index)).eq("group"))
        cov=pd.to_numeric(joined.get("reported_provision_coverage",pd.Series(np.nan,index=joined.index)),errors="coerce")
        cov=cov.where(joined.get("reported_provision_coverage_scope",pd.Series("",index=joined.index)).eq("group"))
        conflict=loan.notna()&cov.notna()&(loan-cov*joined.npl_ratio/100).abs().gt(.08)
        original=loan.where(~conflict).fillna(cov.where(~conflict)*joined.npl_ratio/100)
        original=original.where(original.between(0,30))
        reserve_source.loc[original.notna()]="original-group-report"
        reserve=original.fillna(reserve)
    joined=joined.assign(credit_provision_ratio=reserve,credit_provision_source=reserve_source,
        credit_buffer=reserve-joined.npl_ratio)
    reported=pd.to_numeric(joined.get("npl_ratio_reported",pd.Series(np.nan,index=joined.index)),errors="coerce")
    check=pd.to_numeric(joined.get("npl_ratio_crosscheck",pd.Series(np.nan,index=joined.index)),errors="coerce")
    reported=reported.fillna(check)
    joined["attention_npl_difference"]=(reported-joined.npl_ratio).abs()
    joined=joined[joined.credit_buffer.notna()&joined.npl_ratio.notna()
        &(joined.attention_npl_difference.isna()|joined.attention_npl_difference.le(.1))]
    loan_total=pd.to_numeric(joined.get("loan_total",pd.Series(np.nan,index=joined.index)),errors="coerce")
    gross=pd.to_numeric(joined.get("source_gross_loans",pd.Series(np.nan,index=joined.index)),errors="coerce")
    errors=pd.concat([(loan_total*scale/gross-1).abs() for scale in [1,1e3,1e4,1e6,1e8,1e9]],axis=1)
    joined["attention_loan_total_error"]=errors.min(axis=1)
    reviewed_scope=joined.get("review_scope_equivalent",pd.Series(False,index=joined.index)).eq(True)
    group=joined.get("scope",pd.Series("",index=joined.index)).eq("group")
    amounts_present=loan_total.gt(0)&gross.gt(0)
    scope_ok=(group|reviewed_scope)&~amounts_present
    scope_ok|=joined.attention_loan_total_error.le(scope_tolerance)
    joined=joined[scope_ok]
    if joined.empty:
        return pd.DataFrame(columns=CREDIT_COLUMNS)
    joined["priority"]=joined.get("scope",pd.Series("",index=joined.index)).map({"group":3,"bank":2,"unspecified":1}).fillna(0)
    joined["priority"]+=joined.get("confidence",pd.Series("",index=joined.index)).eq("high").astype(int)
    joined["credit_notice_date"]=joined[["attention_notice_date","notice_date"]].max(axis=1)
    joined=joined.sort_values(["symbol","report_date","priority","credit_notice_date"])
    joined=joined.groupby("symbol",as_index=False).tail(1)
    joined=joined.rename(columns={"report_date":"credit_report_date","npl_ratio":"credit_npl_ratio",
        "attention_ratio":"credit_attention_ratio","url":"attention_url","scope":"attention_scope",
        "confidence":"attention_confidence"})
    for name in CREDIT_COLUMNS:
        if name not in joined:
            joined[name]=np.nan
    if return_evidence:
        joined=joined.assign(report_date=joined.credit_report_date,notice_date=joined.original_notice_date,
            attention_ratio=joined.credit_attention_ratio,url=joined.attention_url,
            scope=joined.attention_scope,confidence=joined.attention_confidence)
        keep=["symbol","id","title","report_date","notice_date","attention_ratio","attention_amount",
              "loan_total","method","scope","confidence","ratio_amount_difference","classification_sum",
              "npl_ratio_reported","npl_ratio_derived","npl_ratio_crosscheck","npl_ratio_method","url","pdf_url",
              "physical_page","review_verified","review_scope_equivalent","review_rejected"]
        keep += [c for c in joined if (c.startswith("reported_provision_") or c.startswith("reported_loan_provision_"))
                 and not c.endswith("_evidence")]
        result=joined[[c for c in keep if c in joined]].copy()
        if "evidence" in result:
            result["evidence"]=result.evidence.astype(str).str.slice(0,250)
        return result.reset_index(drop=True)
    return joined[CREDIT_COLUMNS].reset_index(drop=True)


class CompleteMarket(ResearchMarket):
    def __init__(self,attention,scope_tolerance=.01,prefer_reported=True,include_changes=False):
        super().__init__()
        self.attention=attention
        self.coverage=[]
        self.complete_snapshots={}
        self.scope_tolerance=scope_tolerance
        self.prefer_reported=prefer_reported
        self.include_changes=include_changes
        self.change_evidence=[]
        loans=[]
        folder=ROOT/"data/quant-research/experiments/bank-quality-value/bank-special-2026-11-12"
        for symbol in self.inputs.master.symbol:
            rows=json.loads((folder/(symbol+".json")).read_text())["rows"]
            for row in rows:
                loans.append(dict(symbol=symbol,report_date=pd.Timestamp(row["REPORT_DATE"]),
                    original_notice_date=pd.Timestamp(row["NOTICE_DATE"]),
                    source_gross_loans=pd.to_numeric(row.get("GROSSLOANS"),errors="coerce")))
        loan_frame=pd.DataFrame(loans).drop_duplicates(["symbol","report_date","original_notice_date"],keep="last")
        self.extra=self.extra.merge(loan_frame,on=["symbol","report_date","original_notice_date"],how="left")

    def candidates(self,obs):
        if obs in self.complete_snapshots:
            return self.complete_snapshots[obs].copy()
        frame=super().candidates(obs)
        credit=coherent_credit_snapshot(self.attention,self.extra,obs,scope_tolerance=self.scope_tolerance,
                                        prefer_reported=self.prefer_reported)
        result=frame.merge(credit,on="symbol",how="left")
        if self.include_changes:
            changes=[]
            for report_date in credit.credit_report_date.dropna().unique():
                current=credit[credit.credit_report_date.eq(report_date)]
                previous_date=pd.Timestamp(report_date)-pd.DateOffset(years=1)
                old=self.attention[pd.to_datetime(self.attention.report_date).eq(previous_date)]
                previous=coherent_credit_snapshot(old,self.extra,obs,max_age_days=1100,
                    scope_tolerance=self.scope_tolerance,prefer_reported=self.prefer_reported)
                if len(previous):
                    evidence=coherent_credit_snapshot(old,self.extra,obs,max_age_days=1100,
                        scope_tolerance=self.scope_tolerance,prefer_reported=self.prefer_reported,return_evidence=True)
                    self.change_evidence.append(evidence)
                    previous=previous[["symbol","credit_attention_ratio","credit_buffer","credit_notice_date"]].rename(
                        columns={"credit_attention_ratio":"previous_attention_ratio","credit_buffer":"previous_buffer",
                                 "credit_notice_date":"previous_credit_notice_date"})
                    part=current[["symbol","credit_attention_ratio","credit_buffer"]].merge(previous,on="symbol")
                    part["credit_attention_delta_yoy"]=part.credit_attention_ratio-part.previous_attention_ratio
                    part["credit_buffer_delta_yoy"]=(part.credit_buffer-part.credit_attention_ratio)-(
                        part.previous_buffer-part.previous_attention_ratio)
                    changes.append(part[["symbol","credit_attention_delta_yoy","credit_buffer_delta_yoy","previous_credit_notice_date"]])
            delta=pd.concat(changes,ignore_index=True) if changes else pd.DataFrame(
                columns=["symbol","credit_attention_delta_yoy","credit_buffer_delta_yoy","previous_credit_notice_date"])
            result=result.merge(delta,on="symbol",how="left")
            result["previous_credit_notice_date"]=pd.to_datetime(result.previous_credit_notice_date)
            if result.previous_credit_notice_date.gt(obs).any():
                raise ValueError("future prior-period attention")
        for col in ["credit_report_date","credit_notice_date"]:
            result[col]=pd.to_datetime(result[col])
            if result[col].gt(obs).any():
                raise ValueError("future complete-credit field")
        self.coverage.append({"observation_date":obs,"bank_candidates":len(frame),
            "verified_attention":int(result.credit_attention_ratio.notna().sum())})
        self.complete_snapshots[obs]=result.copy()
        return result


def scenarios():
    cases=[dict(id=s+"__"+t,selector=s,timing=t) for s in FACTORS+["credit_dividend"]
           for t in ["none","contrarian120"]]
    cases += [dict(id=s+"__"+t,etf=s,timing=t) for s in ["SH512800","SH512890"]
              for t in ["none","contrarian120"]]
    return cases


def paired(curve_a,curve_b,seed=20261113):
    frame=curve_a[["trade_date","daily_return"]].merge(
        curve_b[["trade_date","daily_return"]],on="trade_date",suffixes=("_a","_b"))
    frame=frame[frame.trade_date.ge("2022-01-01")]
    values=frame[["daily_return_a","daily_return_b"]].to_numpy()
    n=len(values)
    block=63
    rng=np.random.default_rng(seed)
    draws=[]
    years=(frame.trade_date.iloc[-1]-frame.trade_date.iloc[0]).days/365.25
    for _ in range(2000):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        ids=np.concatenate([(s+np.arange(block))%n for s in starts])[:n]
        returns=np.expm1(np.log1p(values[ids]).sum(axis=0)/years)
        draws.append(returns[0]-returns[1])
    observed=np.expm1(np.log1p(values).sum(axis=0)/years)
    return dict(period=[str(frame.trade_date.iloc[0].date()),str(frame.trade_date.iloc[-1].date())],
        cagr_difference=float(observed[0]-observed[1]),interval_95=np.quantile(draws,[.025,.975]).tolist(),
        block=block,resamples=2000,interpretation="配对回溯诊断，不是未来胜率或独立前瞻样本")


def run(attention_path,output,public_input=False):
    attention=load_attention(attention_path,use_supplements=not public_input)
    market=CompleteMarket(attention)
    output=prepare_result_directory(output,experiment="bank-credit-completion-factor",repo_root=ROOT)
    results={}
    for scenario in scenarios():
        print("credit completion",scenario["id"],flush=True)
        results[scenario["id"]]=simulate(market,scenario,output/scenario["id"])
        d=results[scenario["id"]]
        print(f"{scenario['id']}: {d['annualized_return']:.2%}/{d['maximum_drawdown']:.2%}",flush=True)
    strict=CompleteMarket(attention,scope_tolerance=.001)
    for selector in ["reported_credit_proxy","complete_credit"]:
        scenario=dict(id=selector+"__strict_scope",selector=selector,timing="none",scope_tolerance=.001)
        print("credit scope sensitivity",scenario["id"],flush=True)
        results[scenario["id"]]=simulate(strict,scenario,output/scenario["id"])
    api_only=CompleteMarket(attention,prefer_reported=False)
    for selector in ["reported_credit_proxy","complete_credit"]:
        scenario=dict(id=selector+"__api_reserve",selector=selector,timing="none",reserve_policy="api")
        print("credit reserve source sensitivity",scenario["id"],flush=True)
        results[scenario["id"]]=simulate(api_only,scenario,output/scenario["id"])
    changes=CompleteMarket(attention,include_changes=True)
    for selector in ["credit_delta_matched","attention_change","credit_buffer_change"]:
        for timing in ["none","contrarian120"]:
            scenario=dict(id=selector+"__"+timing,selector=selector,timing=timing,exploratory_changes=True)
            print("attention changes",scenario["id"],flush=True)
            results[scenario["id"]]=simulate(changes,scenario,output/scenario["id"])
    pd.DataFrame(strict.coverage).drop_duplicates("observation_date").to_csv(output/"strict-coverage.csv",index=False)
    coverage=pd.DataFrame(market.coverage).drop_duplicates("observation_date").sort_values("observation_date")
    coverage.to_csv(output/"coverage.csv",index=False)
    evidence=[]
    for obs in pd.to_datetime(coverage.observation_date):
        for tolerance in [.01,.001]:
            rows=coherent_credit_snapshot(attention,market.extra,obs,scope_tolerance=tolerance,return_evidence=True)
            if len(rows):
                evidence.append(rows)
    evidence+=changes.change_evidence
    pd.concat(evidence,ignore_index=True).drop_duplicates().to_parquet(output/"attention-source.parquet",index=False)
    base.write_json(output/"metrics.json",results)
    attention.to_parquet(output/"resolved-attention.parquet",index=False)
    comparisons={}
    for a,b in [("complete_credit__none","reported_credit_proxy__none"),
                ("complete_credit__none","SH512890__none"),
                ("complete_credit__contrarian120","SH512890__contrarian120")]:
        comparisons[a+"_minus_"+b]=paired(pd.read_parquet(output/a/"equity.parquet"),
                                          pd.read_parquet(output/b/"equity.parquet"))
    base.write_json(output/"paired-comparisons.json",comparisons)
    protocol=json.loads((HERE/"credit_completion_protocol.json").read_text())
    source=[HERE/"credit_completion.py",HERE/"credit_reports.py",HERE/"run_extended.py",
            HERE/"features.py",HERE/"pit_valuation.py",BASE/"account.py",BASE/"run_study.py"]
    metadata=dict(schema_version=1,study_id="bank-quality-value",experiment="bank-credit-completion-factor",
        platform="local-cn",period={"start":"2019-02-22","end":"2026-10-23"},
        source=local_code_source(source,repo_root=ROOT),inputs=[input_summary("attention-loan-reports",dict(
            provider="银行公开定期报告",symbol_count=attention.symbol.nunique(),row_count=len(attention),
            quality_grade="逐报告提取与可得日校验",source_url="https://vip.stock.finance.sina.com.cn"))],
        protocol=protocol,metrics=results,scenario_count=len(results))
    write_result_manifest(output,base.clean(metadata),repo_root=ROOT)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--attention",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"data/quant-research/experiments/bank-credit-completion/factor")
    parser.add_argument("--coverage-only",action="store_true")
    parser.add_argument("--public-input",action="store_true")
    args=parser.parse_args()
    if args.coverage_only:
        market=CompleteMarket(load_attention(args.attention,use_supplements=not args.public_input))
        dates=market.calendar[market.calendar>=pd.Timestamp("2019-02-22")]
        first=pd.Series(dates,index=dates.to_period("M")).groupby(level=0).first()
        for day in first:
            obs=market.calendar[market.calendar.get_loc(day)-1]
            frame=market.candidates(obs)
            missing=frame[frame.credit_attention_ratio.isna()].symbol.tolist()
            market.coverage[-1]["missing_symbols"]=",".join(missing)
        args.output.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(market.coverage).to_csv(args.output/"coverage-preview.csv",index=False)
        print(pd.DataFrame(market.coverage)[["bank_candidates","verified_attention"]].describe())
    else:
        run(args.attention,args.output,args.public_input)


if __name__=="__main__":
    main()
