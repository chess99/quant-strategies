"""精确旧资格归属：严查缓存/行/原件，保留同发行人的其他未知。"""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


spec = importlib.util.spec_from_file_location("amihud_old_scope_tests", Path(__file__).resolve().parents[1] / "old_history_scope.py")
SCOPE = importlib.util.module_from_spec(spec); spec.loader.exec_module(SCOPE)


def fixture(tmp_path):
    cache = tmp_path / "cache"; cache.mkdir()
    originals = tmp_path / "originals"; originals.mkdir()
    raw = dict(ts_code="600238.SH", end_date="19981231", ann_date="19990927", div_proc="实施",
        cash_div_tax=.2, ex_date=None, record_date=None, pay_date=None, imp_ann_date="19991102")
    request = dict(api_name="dividend", params={"ts_code": "600238.SH"}, fields="")
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    payload = dict(request, status="success", response_fields=list(raw), items=[list(raw.values())])
    path = cache / (key + ".json"); path.write_text(json.dumps(payload))
    original = originals / "source.html"; original.write_text("historical entitlement source")
    entry = dict(id="specific-old-claim", qualification_upper_bound="1999-11-22",
        documents=[dict(file=original.name, url=SCOPE.MIRROR, source_grade="B-issuer-report-text-mirror",
            sha256=hashlib.sha256(original.read_bytes()).hexdigest())],
        vendor_binding=dict(request=request, request_sha256=key, cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            cache_row_count=1, cache_row_index_zero_based=0, raw_row=raw, raw_row_sha256=SCOPE.row_fingerprint(raw)))
    review = dict(status="accepted-exact-old-rights-scope-only", changes_strategy_rules=False,
        mutates_vendor_source=False, account_start="2015-01-05", account_initial_state=SCOPE.ALL_CASH_SCOPE,
        entries=[entry])
    candidate = dict(symbol="SH600238", ex_date=None, record_date=None, reasons=["vendor-invalid-ex-date"],
        vendor_versions=[dict(raw=deepcopy(raw), cache_file=key + ".json", cache_row_index_zero_based=0)])
    inputs = SimpleNamespace(calendar=pd.DatetimeIndex(["2015-01-05", "2015-01-06"]),
        actions=pd.DataFrame([dict(symbol="SH600238", ex_date="2015-05-01", cash_per_share=.5)]),
        unresolved_actions=[candidate], metadata={})
    return inputs, review, cache, originals


def test_only_exact_old_row_removed_without_restoring_or_zeroing_economic_fields(tmp_path):
    inputs, review, cache, originals = fixture(tmp_path)
    old = deepcopy(inputs.unresolved_actions); actions = inputs.actions.copy(deep=True)
    other = deepcopy(old[0]); other["vendor_versions"][0]["raw"]["end_date"] = "20141231"
    inputs.unresolved_actions.append(other)
    source = deepcopy(review["entries"][0]["vendor_binding"]["raw_row"])
    SCOPE.apply(inputs, review, cache, originals, initial_state=SCOPE.ALL_CASH_SCOPE)
    assert inputs.unresolved_actions == [other]
    assert old[0]["vendor_versions"][0]["raw"] == source
    assert review["entries"][0]["vendor_binding"]["raw_row"] == source
    assert source["ex_date"] is None and source["record_date"] is None and source["pay_date"] is None
    pd.testing.assert_frame_equal(inputs.actions, actions)
    assert inputs.metadata["old_entitlement_scope"]["issuer_wide_unknowns_ignored"] is False


@pytest.mark.parametrize("mutation", ["cache", "row", "document", "upper-bound", "extra-reason", "alias", "duplicate-candidate"])
def test_any_source_binding_or_qualification_conflict_fails_closed(tmp_path, mutation):
    inputs, review, cache, originals = fixture(tmp_path)
    entry = review["entries"][0]
    if mutation == "cache": entry["vendor_binding"]["cache_sha256"] = "0" * 64
    if mutation == "row": entry["vendor_binding"]["raw_row"]["cash_div_tax"] = .3
    if mutation == "document": entry["documents"][0]["sha256"] = "0" * 64
    if mutation == "upper-bound": entry["qualification_upper_bound"] = "2015-01-05"
    if mutation == "extra-reason": inputs.unresolved_actions[0]["reasons"].append("additional-unknown")
    if mutation == "alias": inputs.unresolved_actions[0]["vendor_versions"][0]["cache_file"] = "other.json"
    if mutation == "duplicate-candidate": inputs.unresolved_actions.append(deepcopy(inputs.unresolved_actions[0]))
    before = deepcopy(inputs.unresolved_actions)
    with pytest.raises(ValueError):
        SCOPE.apply(inputs, review, cache, originals, initial_state=SCOPE.ALL_CASH_SCOPE)
    assert inputs.unresolved_actions == before
    assert not inputs.metadata


def test_existing_pre_start_rights_or_different_window_cannot_reuse_scope(tmp_path):
    inputs, review, cache, originals = fixture(tmp_path)
    with pytest.raises(ValueError, match="all-cash"):
        SCOPE.apply(inputs, review, cache, originals, initial_state="has-old-receivables")
    inputs.calendar = pd.DatetimeIndex(["2016-01-04"])
    with pytest.raises(ValueError, match="all-cash"):
        SCOPE.apply(inputs, review, cache, originals, initial_state=SCOPE.ALL_CASH_SCOPE)


def test_duplicate_raw_cache_rows_and_general_unreviewed_mirrors_are_not_accepted(tmp_path):
    inputs, review, cache, originals = fixture(tmp_path)
    entry = review["entries"][0]
    entry["documents"][0]["url"] = "https://finance.sina.com.cn/other-source.html"
    with pytest.raises(ValueError, match="reviewed source"):
        SCOPE.apply(inputs, review, cache, originals, initial_state=SCOPE.ALL_CASH_SCOPE)
    entry["documents"][0]["url"] = SCOPE.MIRROR
    path = cache / (entry["vendor_binding"]["request_sha256"] + ".json")
    payload = json.loads(path.read_text()); payload["items"].append(payload["items"][0]); path.write_text(json.dumps(payload))
    entry["vendor_binding"].update(cache_row_count=2, cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="unique"):
        SCOPE.apply(inputs, review, cache, originals, initial_state=SCOPE.ALL_CASH_SCOPE)
