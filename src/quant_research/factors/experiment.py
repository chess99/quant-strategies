"""绑定已登记因子、完整诊断矩阵与时间合同，不执行IC或收益筛选。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd

from .catalog import load_catalog
from .validation import validate_evaluation_contract


DEFAULT_CONTRACT = Path(__file__).resolve().parents[3] / "studies/factor-research/evaluation-contract.json"


@dataclass(frozen=True)
class FactorExperiment:
    contract: dict
    catalog: object
    factors: tuple
    trials: tuple
    contract_sha256: str


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate experiment JSON key: " + key)
        result[key] = value
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _relative_file(parent, reference):
    if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
        raise ValueError("experiment source must be a relative local file")
    path = (parent / reference).resolve()
    if not path.is_relative_to(parent.resolve()) or not path.is_file():
        raise ValueError("experiment source is missing or outside its directory")
    return path


def load_experiment(path=DEFAULT_CONTRACT):
    """拒绝登记后悄悄改库、遗漏试验或用不同时间/资金条件替换原实验。"""
    path = Path(path)
    contract = _read(path)
    if contract.get("schema_version") != 1 or not isinstance(contract.get("experiment_id"), str):
        raise ValueError("invalid factor experiment identity")
    if contract.get("status") != "registered-before-local-statistics":
        raise ValueError("experiment requires an explicit pre-statistics registration")
    if contract.get("evidence_scope") != "time_isolated_retrospective":
        raise ValueError("existing history must retain its retrospective evidence scope")
    scope = contract["scope"]
    if (scope.get("capital_is_discovery_filter") is not False
            or scope.get("early_amount_threshold_cny") is not None
            or scope.get("early_market_cap_threshold_cny") is not None):
        raise ValueError("capital and fixed capacity filters cannot precede this discovery batch")
    if (scope.get("uses_current_members") is not False
            or scope.get("labels_are_account_returns") is not False
            or scope.get("deployment") is not False):
        raise ValueError("invalid historical-universe, diagnostic-label or deployment scope")
    time = validate_evaluation_contract(contract["time_validation"])
    timing = contract["timing"]
    cutoff = pd.Timestamp(timing["data_as_of"])
    if cutoff.tzinfo is None:
        raise ValueError("data_as_of requires an explicit timezone-aware timestamp")
    primary = timing["primary_horizon_sessions"]
    diagnostics = timing["diagnostic_horizons_sessions"]
    horizons = [primary] + list(diagnostics)
    if (any(type(value) is not int or value <= 0 for value in horizons)
            or len(horizons) != len(set(horizons))):
        raise ValueError("invalid or duplicate label horizons")
    if type(timing["primary_observation_stride_sessions"]) is not int or timing["primary_observation_stride_sessions"] < primary:
        raise ValueError("primary observations must retain the registered non-overlap stride")
    source = contract["catalog"]
    catalog_path = _relative_file(path.parent, source["path"])
    if hashlib.sha256(catalog_path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("catalog hash changed after experiment registration")
    catalog = load_catalog(catalog_path)
    factors = catalog.for_batch(source["batch"])
    if not factors or [item.id for item in factors] != source["factor_ids"]:
        raise ValueError("registered factor batch changed")
    if any(item.status == "data-blocked" for item in factors):
        raise ValueError("data-blocked factors cannot enter an executable batch")
    known = {item.id: item.version for item in factors}
    tracks = contract["data_tracks"]
    if not tracks or len({item["id"] for item in tracks}) != len(tracks):
        raise ValueError("invalid or duplicate data tracks")
    for track in tracks:
        if not track["factor_ids"] or not set(track["factor_ids"]).issubset(known):
            raise ValueError("data track references an unregistered factor")
        begin = pd.Timestamp(track["feature_start"])
        valid = pd.Timestamp(track["first_validation_start"])
        test = pd.Timestamp(track["first_outer_test_start"])
        end = pd.Timestamp(track["end"])
        if any(pd.isna(value) for value in (begin, valid, test, end)) or not begin < valid < test <= end:
            raise ValueError("invalid time track ordering")
        training_months = valid.to_period("M").ordinal - begin.to_period("M").ordinal
        validation_months = test.to_period("M").ordinal - valid.to_period("M").ordinal
        if training_months < time["min_train_months"]:
            raise ValueError("training calendar window is shorter than registered")
        if validation_months != time["validation_months"]:
            raise ValueError("validation calendar window changed")
        if end.tz_localize(timing["timezone"]) > cutoff:
            raise ValueError("track end extends beyond data_as_of")
    plan_path = _relative_file(path.parent, contract.get("trial_plan", "trial-plan.json"))
    plan = _read(plan_path)
    if plan.get("experiment_id") != contract["experiment_id"] or plan.get("schema_version") != 1:
        raise ValueError("trial plan belongs to a different experiment")
    trials = tuple(plan["trials"])
    expected = {(name, version, horizon, style) for name, version in known.items()
                for horizon in horizons for style in ("raw", "industry-size-adjusted")}
    actual, identities = [], set()
    for trial in trials:
        if trial["factor_id"] not in known or trial["factor_version"] != known[trial["factor_id"]]:
            raise ValueError("trial factor version differs from registered catalog")
        if trial["trial_id"] in identities:
            raise ValueError("trial grid contains duplicate identity")
        identities.add(trial["trial_id"])
        if trial.get("capital_filter") is not False or trial.get("evidence_scope") != "time-isolated-retrospective":
            raise ValueError("trial changed its capital or evidence scope")
        main_horizon = trial["horizon_sessions"] == primary
        decision_driving = main_horizon and trial["style"] == "raw"
        if (trial.get("primary_horizon") is not main_horizon
                or trial.get("primary") is not decision_driving
                or trial.get("decision_driving") is not decision_driving):
            raise ValueError("trial primary/decision-driving role changed")
        actual.append((trial["factor_id"], trial["factor_version"], trial["horizon_sessions"], trial["style"]))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("trial diagnostic grid is incomplete or changed")
    return FactorExperiment(contract, catalog, factors, trials,
                            hashlib.sha256(path.read_bytes()).hexdigest())
