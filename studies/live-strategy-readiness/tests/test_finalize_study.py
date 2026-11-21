import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


STUDY_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = STUDY_DIR / "finalize_study.py"
SPEC = importlib.util.spec_from_file_location("finalize_live_readiness", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_unified_results_applies_failed_supplemental_robustness_gate():
    results = MODULE.build_unified_results()

    assert len(results) == 15
    assert results["status"].value_counts().to_dict() == {
        "R1": 11,
        "R0": 4,
    }
    assert results["candidate_id"].is_unique
    safe = results[results["candidate_id"].eq("multi-asset-etf-momentum-epo-safe")].iloc[0]
    assert safe["status"] == "R1"
    assert safe["status_before_supplement"] == "R2"
    assert safe["supplemental_robustness_passed"] is False
    assert safe["supplemental_failed_gates"] == "liquidity_regime_observation_gate"
    assert safe["formal_source_sha256"]
    assert safe["platform_status"] == "local-source-preflight-passed-not-R2-eligible"
    assert safe["production_data_status"] == "blocked-missing-live-and-qdii-feeds"
    assert not results["status"].isin(["R3", "R4", "R5"]).any()


def test_platform_control_does_not_promote_candidate_platform_gates():
    audit = MODULE.platform_audit()

    control = audit[audit["candidate_status"].eq("control")].iloc[0]
    safe = audit[audit["candidate_id"].eq("multi-asset-etf-momentum-epo-safe")].iloc[0]
    assert control["platform_status"] == "directionally-reconciled"
    assert safe["candidate_status"] == "R1"
    assert safe["platform_status"] == "local-source-preflight-passed-not-R2-eligible"
    assert safe["local_exact_target_match_ratio"] == 1.0
    assert safe["real_joinquant_export_present"] is False
    assert safe["eligible_for_R3"] is False


def test_committed_portfolio_analysis_reports_no_eligible_candidates():
    portfolio = pd.read_csv(STUDY_DIR / "portfolio-analysis.csv").iloc[0]

    assert portfolio["eligible_candidate_count"] == 0
    assert portfolio["status"] == "complete-no-r2-r3-candidates"
    assert pd.isna(portfolio["eligible_candidates"])
    assert -1.0 <= portfolio["simple_core_return_correlation"] <= 1.0
    assert portfolio["candidate_historical_sharpe"] > 0.0
    assert portfolio["candidate_plus_core_sharpe"] > 0.0
    assert not bool(portfolio["proposed_frozen_portfolio"])


def test_refresh_writes_computed_tables_and_preserves_assessment(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "STUDY_DIR", tmp_path)
    assessment = tmp_path / "final-assessment.md"
    assessment.write_text("历史报告已按后续复核修订。")
    assert MODULE.main() == 0
    assert assessment.read_text() == "历史报告已按后续复核修订。"
    assert {p.name for p in tmp_path.glob("*.csv")} == {
        "unified-results.csv", "platform-golden-audit.csv", "portfolio-analysis.csv",
    }


def test_unified_results_accept_public_code_references_without_changing_financial_or_status_fields(monkeypatch):
    current = MODULE.build_unified_results()
    current_safe = current[current.candidate_id.eq("multi-asset-etf-momentum-epo-safe")].iloc[0]
    assert pd.isna(current_safe["causal_source_sha256"])
    references = json.loads(current_safe["causal_code_reference"])
    assert "studies/live-strategy-readiness/run_epo_safe_research.py" in references

    original_read = MODULE.read_json
    legacy_hash = "e" * 64
    def legacy_read(path):
        value = original_read(path)
        if Path(path).name == "safe-run-manifest.json":
            value.pop("source", None)
            value["engine_sha256"] = legacy_hash
        return value
    monkeypatch.setattr(MODULE, "read_json", legacy_read)
    legacy = MODULE.build_unified_results()
    legacy_safe = legacy[legacy.candidate_id.eq("multi-asset-etf-momentum-epo-safe")].iloc[0]
    assert legacy_safe["causal_source_sha256"] == legacy_hash
    assert pd.isna(legacy_safe["causal_code_reference"])
    financial_and_status = [column for column in current.columns
                            if column not in {"causal_source_sha256", "causal_code_reference"}]
    pd.testing.assert_frame_equal(current[financial_and_status], legacy[financial_and_status])
