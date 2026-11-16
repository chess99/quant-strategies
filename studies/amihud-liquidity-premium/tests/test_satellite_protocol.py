"""执行前固定范围；缺完整证明不得以partial审计放行。"""

import importlib.util
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def protocol():
    path=Path(__file__).resolve().parents[1]/"freeze_satellite_protocol.py"
    spec=importlib.util.spec_from_file_location("satellite_protocol_tests",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def test_registry_has_exactly_41_new_cases_and_one_honest_existing_reference(protocol):
    plan=json.loads((protocol.HERE/"satellite-capital-plan.json").read_text())
    cases=protocol.registry(plan)
    assert len(cases)==42 and sum(row["run_required"] for row in cases)==41
    assert len({row["id"] for row in cases})==42
    common=[row for row in cases if row["group"]=="common-listed-period"]
    assert len(common)==4 and all(row["period"]["start"]=="2017-01-03" for row in common)
    stock=next(row for row in common if row["mode"]=="low_touch")
    assert stock["signal_origin"]=="2015-01-05" and stock["stock_slippage_bps"]==30
    assert sum(row.get("weights_within_satellite")=={"SH512100":.99} for row in common)==1


def test_freeze_rejects_any_preexisting_new_account_execution(protocol,tmp_path,monkeypatch):
    plan=json.loads((protocol.HERE/"satellite-capital-plan.json").read_text())
    plan["new_account_runs_started"]=1
    path=tmp_path/"plan.json";path.write_text(json.dumps(plan))
    monkeypatch.setattr(protocol.INPUTS,"bind_metadata",lambda *args,**kwargs:pytest.fail("must fail before binding"))
    with pytest.raises(ValueError,match="zero new investment"):
        protocol.freeze(path,tmp_path/"protocol.json")
