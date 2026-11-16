"""授权与登记边界在输入加载和资金回放前检查。"""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

import pytest


@pytest.fixture
def runner():
    path=Path(__file__).resolve().parents[1]/"run_satellite_matrix.py"
    spec=importlib.util.spec_from_file_location("capital_runner_tests",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def protocol_cases():
    return [dict(id="case-"+str(i),run_required=i!=0) for i in range(42)]


def test_no_execution_before_explicit_source_review_authorization(runner,tmp_path):
    path=tmp_path/"protocol.json"
    path.write_text(json.dumps(dict(new_account_limit=41,cases=protocol_cases(),execution_authorized=False,
        frozen_source_sha256={})))
    assert runner.read_protocol(path)["execution_authorized"] is False
    with pytest.raises(ValueError,match="explicit source-review"):
        runner.read_protocol(path,execute=True)


def test_duplicate_case_or_reference_inflation_rejected(runner,tmp_path):
    cases=protocol_cases();cases[1]["id"]=cases[0]["id"]
    path=tmp_path/"protocol.json";path.write_text(json.dumps(dict(new_account_limit=41,cases=cases,
        execution_authorized=True,frozen_source_sha256={})))
    with pytest.raises(ValueError,match="identity or reference"):
        runner.read_protocol(path,execute=True)


def test_synthetic_case_exports_then_independently_reads_the_published_bundle(runner,tmp_path,monkeypatch):
    path=Path(__file__).resolve().parent/"test_satellite_controller.py"
    spec=importlib.util.spec_from_file_location("runner_fake_source",path)
    fake=importlib.util.module_from_spec(spec);spec.loader.exec_module(fake)
    full,bars=fake.sample(43)
    stock=SimpleNamespace(market=SimpleNamespace(symbols=[]),bars=bars.iloc[:0],
        actions=pd.DataFrame(),unresolved_actions=[],lifecycle_events=pd.DataFrame())
    inputs=SimpleNamespace(stock=stock,bars=bars,actions=pd.DataFrame(),full_calendar=full,binding={})
    empty=lambda *args,**kwargs:pd.DataFrame()
    for name in ("audit_held_action_conflicts","audit_held_lifecycle_events","audit_executed_quote_validity"):
        monkeypatch.setattr(runner.INPUTS.MATRIX.RUNNER.MARKET,name,empty)
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,dict(id="synthetic-market",mode="market",group="joint-controls",
        period=dict(start=str(full[21].date()),end=str(full[-1].date()))),folder)
    assert result["status"]=="passed-independent-joint-account"
    assert (folder/"raw/native-events.jsonl.gz").is_file()
    assert json.loads((folder/"capital-validation.json").read_text())["all_passed"]


def test_registry_storage_order_cannot_jump_registered_execution_gates(runner):
    rows=[dict(id="joint",group="joint-original-period"),dict(id="common",group="common-listed-period"),
          dict(id="stock",group="standalone-stock"),dict(id="control",group="joint-controls")]
    assert [row["id"] for row in runner.execution_order(rows)]==["stock","control","joint","common"]
