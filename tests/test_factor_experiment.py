"""固定研究规格必须绑定目录及全部尝试，不能隐式换库/换标签。"""

import json
from pathlib import Path

import pytest

from quant_research.factors.experiment import load_experiment


ROOT = Path(__file__).resolve().parents[1] / "studies/factor-research"


def fixture(tmp_path):
    for filename in ("catalog.json", "evaluation-contract.json", "trial-plan.json"):
        (tmp_path / filename).write_bytes((ROOT / filename).read_bytes())
    return tmp_path / "evaluation-contract.json"


def change(path, update):
    payload = json.loads(path.read_text())
    update(payload)
    path.write_text(json.dumps(payload))


def test_registered_experiment_resolves_full_catalog_and_trial_grid():
    experiment = load_experiment()
    assert len(experiment.catalog.factors) == 73
    assert len(experiment.factors) == 16
    assert len(experiment.trials) == 96
    assert experiment.contract["scope"]["capital_is_discovery_filter"] is False
    assert experiment.contract["timing"]["primary_horizon_sessions"] == 20


def test_catalog_change_after_registration_cannot_silently_change_experiment(tmp_path):
    path = fixture(tmp_path)
    change(tmp_path / "catalog.json", lambda d: d["factors"][0].update(formula="a different formula"))
    with pytest.raises(ValueError, match="catalog.*hash"):
        load_experiment(path)


def test_missing_diagnostic_or_changed_factor_version_is_not_same_registered_trial(tmp_path):
    path = fixture(tmp_path)
    change(tmp_path / "trial-plan.json", lambda d: d["trials"].pop())
    with pytest.raises(ValueError, match="trial.*grid"):
        load_experiment(path)
    path = fixture(tmp_path)
    change(tmp_path / "trial-plan.json", lambda d: d["trials"][0].update(factor_version="99.0.0"))
    with pytest.raises(ValueError, match="trial.*version"):
        load_experiment(path)


def test_global_selection_or_capital_pre_filter_violates_this_batch_contract(tmp_path):
    path = fixture(tmp_path)
    change(path, lambda d: d["time_validation"].update(selection_scope="all_history"))
    with pytest.raises(ValueError, match="selection_scope"):
        load_experiment(path)
    path = fixture(tmp_path)
    change(path, lambda d: d["scope"].update(capital_is_discovery_filter=True))
    with pytest.raises(ValueError, match="capital"):
        load_experiment(path)


def test_as_of_and_calendar_windows_are_explicit_before_statistics(tmp_path):
    path = fixture(tmp_path)
    change(path, lambda d: d["timing"].update(data_as_of="2026-10-23"))
    with pytest.raises(ValueError, match="as_of.*timezone"):
        load_experiment(path)
    path = fixture(tmp_path)
    change(path, lambda d: d["data_tracks"][0].update(first_outer_test_start="2017-02-01"))
    with pytest.raises(ValueError, match="validation.*window"):
        load_experiment(path)
