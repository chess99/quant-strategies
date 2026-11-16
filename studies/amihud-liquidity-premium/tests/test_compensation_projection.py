"""精确来源重分类；不靠遗漏原unknown让股份权益静默消失。"""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("amihud_compensation_projection_tests", HERE / "project_compensation.py")
PROJECT = importlib.util.module_from_spec(spec); spec.loader.exec_module(PROJECT)


def fixture(tmp_path):
    tmp_path.mkdir(parents=True,exist_ok=True);cache=tmp_path/"cache";cache.mkdir();originals=tmp_path/"originals";originals.mkdir()
    review=json.loads((HERE/"compensation-share-credit-review.json").read_text());facts=review["source_facts"];binding=facts["vendor_binding"];raw=binding["raw_row"]
    payload=dict(binding["request"],status="success",response_fields=list(raw),items=[list(raw.values())]);data=json.dumps(payload).encode()
    (cache/(binding["request_sha256"]+".json")).write_bytes(data)
    binding.update(cache_sha256=hashlib.sha256(data).hexdigest(),cache_row_count=1,cache_row_index_zero_based=0)
    for doc in facts["documents"]:
        data=b"%PDF-synthetic-only-"+doc["file"].encode();(originals/doc["file"]).write_bytes(data);doc["sha256"]=hashlib.sha256(data).hexdigest()
    path=tmp_path/"review.json";path.write_text(json.dumps(review))
    candidate=dict(symbol="SH600785",ex_date=None,record_date="2017-02-23",reasons=["vendor-invalid-ex-date"],
        vendor_versions=[dict(raw=deepcopy(raw),cache_file=binding["request_sha256"]+".json",cache_row_index_zero_based=0)])
    actions=pd.DataFrame(columns=["symbol","record_date","share_multiplier"])
    inputs=SimpleNamespace(actions=actions,bars=pd.DataFrame(dict(open=[10.],volume=[100.])),calendar=pd.bdate_range("2015-01-01","2017-12-31"),unresolved_actions=[candidate],metadata={})
    return inputs,path,cache,originals,review


@pytest.mark.parametrize("scenario,rounding,rate",[("floor-reserve20","floor",.2),("floor-reserve0","floor",0.),("ceil-reserve20","ceil",.2),("ceil-reserve0","ceil",0.)])
def test_exact_one_candidate_becomes_mandatory_credit_and_keeps_prices_and_actions(tmp_path,scenario,rounding,rate):
    inputs,path,cache,originals,_=fixture(tmp_path);actions=inputs.actions.copy(deep=True);bars=inputs.bars.copy(deep=True)
    other=deepcopy(inputs.unresolved_actions[0]);other["vendor_versions"][0]["raw"]["end_date"]="20180101";inputs.unresolved_actions.append(other)
    PROJECT.project(inputs,path,cache,originals,scenario)
    assert inputs.unresolved_actions==[other]
    event=inputs.share_credit_events.iloc[0];assert event.kind=="non-dilutive-compensation-transfer"
    assert event.quantity_rounding==rounding and float(event.income_tax_reserve_rate_decimal)==rate
    assert event.record_date==pd.Timestamp("2017-02-23") and event.nav_recognition_date==pd.Timestamp("2017-11-08")
    assert not event.nav_receivable_before_credit
    assert inputs.metadata["compensation_share_credit"]["required_execution_ledger"]
    pd.testing.assert_frame_equal(inputs.actions,actions);pd.testing.assert_frame_equal(inputs.bars,bars)


@pytest.mark.parametrize("problem",["cache","document","row","alias","extra-reason","duplicate","scenario"])
def test_binding_and_other_conflicts_fail_without_erasing_original_candidate(tmp_path,problem):
    inputs,path,cache,originals,review=fixture(tmp_path)
    if problem=="cache":review["source_facts"]["vendor_binding"]["cache_sha256"]="0"*64
    if problem=="document":review["source_facts"]["documents"][0]["sha256"]="0"*64
    if problem=="row":inputs.unresolved_actions[0]["vendor_versions"][0]["raw"]["cash_div_tax"]=1
    if problem=="alias":inputs.unresolved_actions[0]["vendor_versions"][0]["cache_file"]="wrong.json"
    if problem=="extra-reason":inputs.unresolved_actions[0]["reasons"].append("other-unresolved")
    if problem=="duplicate":inputs.unresolved_actions.append(deepcopy(inputs.unresolved_actions[0]))
    path.write_text(json.dumps(review));before=deepcopy(inputs.unresolved_actions)
    with pytest.raises(ValueError):PROJECT.project(inputs,path,cache,originals,"unknown" if problem=="scenario" else "floor-reserve20")
    assert inputs.unresolved_actions==before and not hasattr(inputs,"share_credit_events")
