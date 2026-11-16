"""预注册账户上限、阶段门槛与只读源检查。"""

import importlib.util
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def matrix():
    spec = importlib.util.spec_from_file_location("amihud_matrix_tests", HERE / "run_matrix.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_both_protocols_have_fixed_unique_cases_and_frozen_investment_sources(matrix):
    _, stress = matrix.registered_specs("stress")
    _, controls = matrix.registered_specs("controls")
    assert len(stress) == len({case["id"] for case in stress}) == 50
    assert len(controls) == len({case["id"] for case in controls}) == 17
    assert sum(case["stage"] == "main-cost-phases" for case in stress) == 36
    assert sum(case["stage"] == "execution-sensitivity" for case in stress) == 6
    assert sum(case["stage"] == "capacity" for case in stress) == 6


def test_operation_and_capacity_gates_require_all_prior_accounts_not_selected_winners(matrix, tmp_path):
    _, cases = matrix.registered_specs("stress")
    with pytest.raises(ValueError, match="explicit"):
        matrix.require_stage_gate("stress", None, cases, tmp_path)
    matrix.require_stage_gate("stress", "main-cost-phases", cases, tmp_path)
    with pytest.raises(ValueError, match="stage gate"):
        matrix.require_stage_gate("stress", "execution-sensitivity", cases, tmp_path)
    for case in cases:
        if case["stage"] == "main-cost-phases":
            folder = tmp_path / case["id"]; folder.mkdir()
            (folder / "manifest.json").write_text(json.dumps(dict(status="passed-private-account")))
    matrix.require_stage_gate("stress", "execution-sensitivity", cases, tmp_path)
    with pytest.raises(ValueError, match="stage gate"):
        matrix.require_stage_gate("stress", "capacity", cases, tmp_path)


def test_initializer_reuses_reviewed_exact_original_projection_before_any_account(matrix, monkeypatch, tmp_path):
    inputs = SimpleNamespace(metadata={})
    monkeypatch.setattr(matrix.RUNNER.LEGACY, "forbid_network", lambda: None)
    monkeypatch.setattr(matrix.RUNNER, "prepare_inputs", lambda *args, **kwargs: inputs)
    observed = []
    def project(candidate, review, originals, path):
        candidate.metadata["additional_canonical_keys"] = [entry["event_key"] for entry in review["entries"]]
        observed.append((candidate, review, originals, path))
    monkeypatch.setattr(matrix.PROJECTION, "project", project)
    matrix._initialize(None, tmp_path / "ts", tmp_path / "base.json", None)
    assert matrix._INPUTS is inputs
    assert len(observed) == 1 and observed[0][0] is inputs
    assert len(observed[0][1]["entries"]) >= 6
    assert observed[0][3] == matrix.PROJECTION.DEFAULT_REVIEW
    assert observed[0][2] == matrix.RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals"
    assert inputs.metadata["canonical_projected_keys"] >= 64
    assert len(inputs.metadata["additional_execution_action_reviews"]) == 1


def test_controller_policy_uses_same_strict_error_class_as_runner(matrix):
    assert matrix.CONTROLS.STRICT is matrix.RUNNER.STRICT


def test_extra_review_keeps_prior_keys_and_checks_supplementary_originals(matrix, monkeypatch, tmp_path):
    inputs = SimpleNamespace(metadata={})
    monkeypatch.setattr(matrix.RUNNER.LEGACY, "forbid_network", lambda: None)
    monkeypatch.setattr(matrix.RUNNER, "prepare_inputs", lambda *args, **kwargs: inputs)
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    monkeypatch.setattr(matrix, "wrapper_source_hashes", lambda: {"test-source": "controlled"})
    primary = tmp_path / "primary.json"
    primary.write_text(json.dumps(dict(entries=[dict(event_key="SH600001@2024-01-02")])))
    monkeypatch.setattr(matrix.PROJECTION, "DEFAULT_REVIEW", primary)
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps({"entries": [{"event_key": "SH600002@2024-01-02",
        "supplementary_documents": [{"file": "official.pdf"}]}]}))
    seen = []
    def project(candidate, review, originals, path):
        candidate.metadata["additional_canonical_keys"] = [entry["event_key"] for entry in review["entries"]]
    monkeypatch.setattr(matrix.PROJECTION, "project", project)
    monkeypatch.setattr(matrix.PROJECTION, "validate", lambda review, originals: seen.append(review))
    monkeypatch.chdir(tmp_path)
    matrix._initialize(None, tmp_path / "ts", tmp_path / "base.json", None, [Path("extra.json")])
    assert inputs.metadata["canonical_projected_keys"] == 60
    assert len(inputs.metadata["additional_canonical_keys"]) == 2
    assert len(inputs.metadata["additional_execution_action_reviews"]) == 2
    assert seen[0]["entries"][0]["document"]["file"] == "official.pdf"
    extra.write_text(json.dumps({"entries": [{"event_key": "SH600002@2024-01-02",
        "terms": {"stock_bonus_rate": .1, "bonus_tax_basis_source_ref": "unverified"}}]}))
    with pytest.raises(ValueError, match="basis must cite"):
        matrix._initialize(None, tmp_path / "ts", tmp_path / "base.json", None, [extra])


def test_default_regression_compares_uncompressed_bytes_and_all_metrics(tmp_path):
    spec = importlib.util.spec_from_file_location("amihud_exact_default_tests", HERE / "verify_default_regression.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for name in ("archive", "current"):
        folder = tmp_path / name; (folder / "raw").mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(dict(status="passed-private-account",
            parameters={"cash": 1}, metrics={"nav": 2}, inputs=[],
            execution_source_sha256={"synthetic.py": "a" * 64})))
        (folder / "raw/equity.csv.gz").write_bytes(gzip.compress(b"date,nav\n2024-01-01,2\n", mtime=1 if name == "archive" else 2))
    result = module.compare(tmp_path / "archive", tmp_path / "current")
    assert result["compared_tables"] == 1 and result["tables"][0]["exact_bytes_equal"]
    (tmp_path / "current/raw/equity.csv.gz").write_bytes(gzip.compress(b"date,nav\n2024-01-01,3\n"))
    with pytest.raises(ValueError, match="table changed"):
        module.compare(tmp_path / "archive", tmp_path / "current")


def test_old_history_scope_is_explicit_opt_in_and_carries_exact_review_hash(matrix, monkeypatch, tmp_path):
    inputs = SimpleNamespace(metadata={})
    monkeypatch.setattr(matrix.RUNNER.LEGACY, "forbid_network", lambda: None)
    monkeypatch.setattr(matrix.RUNNER, "prepare_inputs", lambda *args, **kwargs: inputs)
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    monkeypatch.setattr(matrix, "wrapper_source_hashes", lambda: {"controlled": "source"})
    primary = tmp_path / "primary.json"; primary.write_text(json.dumps(dict(entries=[])))
    monkeypatch.setattr(matrix.PROJECTION, "DEFAULT_REVIEW", primary)
    def project(candidate, *args):
        candidate.metadata["additional_canonical_keys"] = []
    monkeypatch.setattr(matrix.PROJECTION, "project", project)
    observed = []
    def scope(candidate, review, cache, originals, *, initial_state):
        observed.append((candidate, review, initial_state))
        candidate.metadata["old_entitlement_scope"] = {}
    monkeypatch.setattr(matrix.OLD_SCOPE, "apply", scope)
    matrix._initialize(None, tmp_path / "ts", tmp_path / "base.json", None)
    assert not observed and matrix._OLD_SCOPE_REVIEW_PATH is None
    review = tmp_path / "scope.json"; review.write_text(json.dumps(dict(scope="two-exact-rows")))
    monkeypatch.chdir(tmp_path)
    matrix._initialize(None, tmp_path / "ts", tmp_path / "base.json", None,
        old_history_scope_review=Path("scope.json"))
    assert len(observed) == 1 and observed[0][2] == matrix.OLD_SCOPE.ALL_CASH_SCOPE
    assert matrix._OLD_SCOPE_REVIEW_PATH == review
    assert inputs.metadata["old_entitlement_scope"]["review_sha256"] == matrix.RUNNER.sha256_file(review)
