import importlib.util
import sys
from pathlib import Path

import pandas as pd


def module():
    path=Path(__file__).parents[1]/"credit_completion.py"
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location("credit_completion",path)
    result=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=result
    spec.loader.exec_module(result)
    return result


def attention_rows():
    return pd.DataFrame({"symbol":["a","a"],"report_date":pd.to_datetime(["2020-12-31","2021-06-30"]),
        "notice_date":pd.to_datetime(["2021-03-20","2021-08-20"]),"attention_ratio":[2.,1.],
        "confidence":["high","high"],"method":["table_ratio","table_ratio"],
        "scope":["group","group"],"url":["https://example.com/2020","https://example.com/2021"],
        "ratio_amount_difference":[.001,.001],"classification_sum":[100.,100.]})


def bank_rows():
    return pd.DataFrame({"symbol":["a","a","a"],
        "report_date":pd.to_datetime(["2020-12-31","2021-03-31","2021-06-30"]),
        "notice_date":pd.to_datetime(["2021-03-20","2021-04-25","2021-08-20"]),
        "update_date":pd.to_datetime(["2021-03-20","2021-04-25","2021-08-20"]),
        "npl_ratio":[1.,.9,.8],"provision_coverage":[300.,300.,350.],
        "loan_provision_ratio":[3.,2.7,2.8]})


def test_complete_credit_waits_publication_and_aligns_same_report_period():
    m=module()
    result=m.coherent_credit_snapshot(attention_rows(),bank_rows(),pd.Timestamp("2021-05-05"))
    assert result.iloc[0].credit_report_date==pd.Timestamp("2020-12-31")
    assert result.iloc[0].credit_npl_ratio==1.
    assert result.iloc[0].credit_attention_ratio==2.
    assert result.iloc[0].credit_buffer==2.
    assert len(m.coherent_credit_snapshot(attention_rows(),bank_rows(),pd.Timestamp("2021-04-01")))==0


def test_future_attention_values_cannot_change_past_snapshot():
    m=module()
    first=m.coherent_credit_snapshot(attention_rows(),bank_rows(),pd.Timestamp("2021-05-05"))
    changed=attention_rows()
    changed.loc[1,"attention_ratio"]=25.
    second=m.coherent_credit_snapshot(changed,bank_rows(),pd.Timestamp("2021-05-05"))
    pd.testing.assert_frame_equal(first,second)


def test_unknown_attention_is_not_assumed_zero():
    m=module()
    values=attention_rows()
    values["attention_ratio"]=float("nan")
    assert m.coherent_credit_snapshot(values,bank_rows(),pd.Timestamp("2021-10-01")).empty


def test_scope_conflict_with_reported_npl_is_rejected():
    m=module()
    values=attention_rows()
    values["npl_ratio_reported"]=4.
    assert m.coherent_credit_snapshot(values,bank_rows(),pd.Timestamp("2021-10-01")).empty


def test_attention_changes_rank_but_matched_proxy_does_not_impute_missing():
    module()
    from run_extended import score_selector
    frame=pd.DataFrame({"symbol":["a","b","c"],"annual_roe":[10.]*3,"npl_ratio":[1.]*3,
        "provision_coverage":[300.]*3,"cet1_ratio":[10.]*3,"latest_profit_growth":[.1]*3,
        "pb":[.5]*3,"dividend_yield":[.05]*3,"credit_buffer":[3.,2.,9.],
        "credit_attention_ratio":[2.8,.5,float("nan")]})
    assert score_selector(frame,"reported_credit_proxy").symbol.tolist()==["a","b"]
    assert score_selector(frame,"complete_credit").symbol.tolist()==["b","a"]


def test_unknown_scope_requires_loan_total_reconciliation_or_review():
    m=module()
    values=attention_rows()
    values["scope"]="bank"
    assert m.coherent_credit_snapshot(values,bank_rows(),pd.Timestamp("2021-05-05")).empty
    values["loan_total"]=1000000.
    banks=bank_rows()
    banks["source_gross_loans"]=1e12
    got=m.coherent_credit_snapshot(values,banks,pd.Timestamp("2021-05-05"))
    assert len(got)==1 and got.iloc[0].attention_loan_total_error==0


def test_original_group_provision_preference_and_api_control_are_explicit():
    m=module()
    values=attention_rows()
    values["reported_loan_provision_ratio"]=3.1
    values["reported_loan_provision_ratio_scope"]="group"
    a=m.coherent_credit_snapshot(values,bank_rows(),pd.Timestamp("2021-05-05"))
    b=m.coherent_credit_snapshot(values,bank_rows(),pd.Timestamp("2021-05-05"),prefer_reported=False)
    assert a.iloc[0].credit_provision_ratio==3.1
    assert a.iloc[0].credit_provision_source=="original-group-report"
    assert b.iloc[0].credit_provision_ratio==3.


def test_public_evidence_keeps_actual_notice_date_not_deadline():
    m=module()
    result=m.coherent_credit_snapshot(attention_rows(),bank_rows(),pd.Timestamp("2021-05-05"),return_evidence=True)
    assert result.iloc[0].notice_date==pd.Timestamp("2021-03-20")
    replay=m.coherent_credit_snapshot(result,bank_rows(),pd.Timestamp("2021-05-05"))
    original=m.coherent_credit_snapshot(attention_rows(),bank_rows(),pd.Timestamp("2021-05-05"))
    pd.testing.assert_frame_equal(replay,original)


def test_public_input_does_not_read_extra_local_supplements(tmp_path,monkeypatch):
    import json
    m=module()
    monkeypatch.setattr(m,"ROOT",tmp_path)
    target=tmp_path/"data/quant-research/experiments/bank-credit-completion/source-probes"
    target.mkdir(parents=True)
    extra={"records":[{"symbol":"b","report_date":"2020-12-31","notice_date":"2021-03-20","attention_ratio":1.}]}
    (target/"attention-supplements.json").write_text(json.dumps(extra))
    source=tmp_path/"attention-source.parquet"
    attention_rows().to_parquet(source,index=False)
    result=m.load_attention(source,use_supplements=False)
    assert set(result.symbol)=={"a"}


def test_changes_and_static_control_share_prior_data_coverage():
    module()
    from run_extended import score_selector
    frame=pd.DataFrame({"symbol":["a","b"],"annual_roe":[10.,10.],"npl_ratio":[1.,1.],
        "provision_coverage":[300.,300.],"cet1_ratio":[10.,10.],"latest_profit_growth":[.1,.1],
        "credit_buffer":[3.,2.],"credit_attention_ratio":[2.,1.],"dividend_yield":[.05,.05],"pb":[.5,.5],
        "credit_attention_delta_yoy":[-.2,float("nan")]})
    assert score_selector(frame,"attention_change").symbol.tolist()==["a"]
    assert score_selector(frame,"credit_delta_matched").symbol.tolist()==["a"]


def test_changes_ignore_future_revisions_of_previous_year(monkeypatch):
    m=module()
    parent=m.CompleteMarket.__bases__[0]
    monkeypatch.setattr(parent,"candidates",lambda self,obs:pd.DataFrame({"symbol":["a"]}))
    book=m.CompleteMarket.__new__(m.CompleteMarket)
    book.complete_snapshots={}
    book.include_changes=True
    book.scope_tolerance=.01
    book.prefer_reported=True
    book.coverage=[]
    book.change_evidence=[]
    book.attention=pd.DataFrame({"symbol":["a"]*3,
        "report_date":pd.to_datetime(["2020-12-31","2021-12-31","2020-12-31"]),
        "notice_date":pd.to_datetime(["2021-03-20","2022-03-20","2023-04-01"]),
        "attention_ratio":[1.5,1.,8.],"confidence":["high"]*3,"scope":["group"]*3,
        "url":["https://example.com"]*3})
    book.extra=pd.DataFrame({"symbol":["a"]*2,"report_date":pd.to_datetime(["2020-12-31","2021-12-31"]),
        "notice_date":pd.to_datetime(["2021-03-20","2022-03-20"]),
        "update_date":pd.to_datetime(["2021-03-20","2022-03-20"]),
        "npl_ratio":[1.,.8],"provision_coverage":[300.,350.],"loan_provision_ratio":[3.,2.8]})
    first=book.candidates(pd.Timestamp("2022-05-05"))
    assert first.iloc[0].credit_attention_delta_yoy==-.5
    assert abs(first.iloc[0].credit_buffer_delta_yoy-.5)<1e-12
    book.attention.loc[2,"attention_ratio"]=25.
    book.complete_snapshots={}
    second=book.candidates(pd.Timestamp("2022-05-05"))
    assert second.iloc[0].credit_attention_delta_yoy==-.5
