"""固定随机控制与同截面规模/成交额匹配；不读取市场结果。"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def controls():
    spec = importlib.util.spec_from_file_location("amihud_control_tests", HERE / "strict_controls.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_seventeen_controls_preserve_paired_seeds_and_fixed_matching_scope(controls):
    cases = controls.registered_cases()
    assert len(cases) == len({case["id"] for case in cases}) == 17
    assert {(case["layer"], case["seed"]) for case in cases} == {
        (layer, seed) for layer in "USTF" for seed in (0, 1, 2)} | {("M", seed) for seed in range(10, 15)}


def test_nested_pools_use_original_cap_denominator_and_same_size_pool_percentiles(controls):
    model = controls.STRICT.RESEARCH.load_models()["baseline"]
    frame = controls.STRICT.RESEARCH.synthetic_frame()
    pools = controls.control_pools(frame, model)
    assert set(pools["F"].code) <= set(pools["T"].code) <= set(pools["S"].code) <= set(pools["U"].code)
    # 原score_ranking只改变顺序；F严格为原A最终候选集。
    assert set(pools["F"].code) == set(model.rank_amihud(frame)[0])
    invalid = frame.copy()
    invalid.loc[0, "amount_med20"] = np.nan
    assert frame.loc[0, "code"] not in set(controls.control_pools(invalid, model)["U"].code)


def test_hash_ranking_is_input_order_invariant_and_date_seed_specific(controls):
    model = controls.STRICT.RESEARCH.load_models()["baseline"]
    frame = controls.STRICT.RESEARCH.synthetic_frame()
    ranker = controls.ControlRanking("S", 0, model, lambda: pd.Timestamp("2024-01-02"))
    first, _ = ranker(frame)
    second, _ = ranker(frame.sample(frac=1, random_state=42))
    assert first == second
    other = controls.ControlRanking("S", 1, model, lambda: pd.Timestamp("2024-01-02"))
    assert first[:10] != other(frame)[0][:10]
    assert len(first) == len(set(first))


def test_matching_excludes_anchors_is_deterministic_and_uses_nearest_twenty(controls):
    model = controls.STRICT.RESEARCH.load_models()["baseline"]
    frame = controls.STRICT.RESEARCH.synthetic_frame()
    ranker = controls.ControlRanking("M", 10, model, lambda: pd.Timestamp("2024-01-02"))
    ranking, _ = ranker(frame)
    anchors = model.rank_amihud(frame)[0][:10]
    assert not set(anchors).intersection(ranking[:10])
    assert len(set(ranking[:10])) == 10
    assert ranking == ranker(frame.iloc[::-1])[0]
    pairs = ranker.details[-1]["matches"]
    assert len(pairs) == 10
    assert all(pair["selected"] in pair["nearest_twenty"] for pair in pairs)
    assert all(len(pair["nearest_twenty"]) == 20 for pair in pairs)


def test_matching_waits_for_active_original_ranking_but_u_does_not(controls):
    model = controls.STRICT.RESEARCH.load_models()["baseline"]
    frame = controls.STRICT.RESEARCH.synthetic_frame()
    frame["amihud"] = 1.  # 原排序无横截面差异，不能形成A。
    m = controls.ControlRanking("M", 10, model, lambda: pd.Timestamp("2024-01-02"))
    u = controls.ControlRanking("U", 0, model, lambda: pd.Timestamp("2024-01-02"))
    assert m(frame)[0] == []
    assert len(u(frame)[0]) >= 40


def test_policy_only_replaces_rank_keeps_original_daily_functions(controls):
    fixture_spec = importlib.util.spec_from_file_location("amihud_control_fixture", HERE / "tests/test_strict_replay.py")
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    market = fixture.SyntheticMarket(sessions=24)
    policy = controls.ControlPolicy(market, layer="S", seed=0)
    assert policy.model.prepare.__code__.co_filename.endswith("baseline.py")
    assert policy.model.execute.__code__.co_filename.endswith("baseline.py")
    assert policy.model.rank_amihud is policy.ranker
    assert policy.model.N_HOLDINGS == 10 and policy.model.HOLD_SESSIONS == 30


@pytest.mark.parametrize("layer,seed", [("M", 0), ("F", 10), ("X", 0)])
def test_unregistered_controls_are_rejected(controls, layer, seed):
    with pytest.raises(ValueError):
        controls.ControlRanking(layer, seed, controls.STRICT.RESEARCH.load_models()["baseline"], lambda: None)
