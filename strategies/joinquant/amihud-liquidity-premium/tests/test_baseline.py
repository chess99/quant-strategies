import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


FAMILY = Path(__file__).resolve().parents[1]
FILES = [FAMILY / "baseline.py", *sorted((FAMILY / "variants").glob("*.py"))]


def load(path=None):
    path = path or FAMILY / "baseline.py"
    previous = sys.modules.get("jqdata")
    sys.modules["jqdata"] = types.ModuleType("jqdata")
    try:
        spec = importlib.util.spec_from_file_location("amihud_" + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("jqdata", None)
        else:
            sys.modules["jqdata"] = previous
    return module


def cross_section(n=2000):
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "code": ["%06d.XSHG" % (600000 + i) for i in range(n)],
            "eligible": True,
            "tradable": True,
            "cap_lag": np.arange(n, dtype=float) + 1e3,
            "amihud": rng.lognormal(-22, 1, n),
            "turn_cv": rng.uniform(0.1, 1, n),
            "limit_freq": 0.0,
            "ovm": rng.normal(0, 0.01, n),
            "irm": rng.normal(0, 0.1, n),
            "industry": ["I%d" % (i % 12) for i in range(n)],
            "close": 10.0,
            "amount_med20": 100_000_000.0,
        }
    )


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_files_are_standalone_and_point_in_time(path):
    source = path.read_text()
    tree = ast.parse(source)
    assert "from __future__ import annotations" not in source
    assert 'set_option("avoid_future_data", True)' in source
    assert 'set_option("use_real_price", True)' in source
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("alpha_forge", "quant_research"))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"sum", "all", "any"}
            if node.func.id in {"get_all_securities", "get_fundamentals", "get_industry"}:
                assert "date" in {kw.arg for kw in node.keywords}
    assert "snapshots[code]" in source


def test_variants_only_change_configuration():
    trees = [ast.parse(p.read_text()) for p in FILES]

    def functions(tree):
        return [ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)]

    assert len(FILES) == 5
    assert all(functions(tree) == functions(trees[0]) for tree in trees)
    assert not load().USE_LOW_TOUCH
    assert load(FAMILY / "variants/low_touch.py").USE_LOW_TOUCH


def test_base_percentiles_are_independent_and_ranking_is_deterministic():
    m = load()
    f = cross_section()
    ranking, diag = m.rank_amihud(f)
    cap_pct = f.loc[f.eligible, "cap_lag"].rank(pct=True)
    base = f.loc[cap_pct.between(0.1, 0.4)]
    keep = (base.turn_cv.rank(pct=True) <= 0.6) & base.amihud.rank(pct=True).between(0.5, 0.9)
    expected = base.loc[keep].sort_values(["amihud", "code"], ascending=[False, True]).code.tolist()
    assert ranking == expected
    assert diag["kept"] >= m.MIN_CROSS
    assert m.rank_amihud(f.sample(frac=1, random_state=7))[0] == ranking
    f["forward_open_return_30"] = 999999.0
    assert m.rank_amihud(f)[0] == ranking


def test_momentum_filters_use_same_parent_set():
    m = load(FAMILY / "variants/momentum_filter.py")
    f = cross_section()
    parent = load(FAMILY / "variants/low_touch.py").rank_amihud(f)[0]
    kept = f.set_index("code").loc[parent]
    mask = (kept.ovm.rank(pct=True) > 1 / 3) & (kept.irm.rank(pct=True) > 1 / 3)
    expected = kept.index[mask].tolist()
    assert len(expected) >= m.MIN_CROSS
    assert m.rank_amihud(f)[0] == expected


def test_missing_signal_field_cannot_be_treated_as_zero_touch():
    m = load(FAMILY / "variants/low_touch.py")
    f = cross_section()
    f["limit_freq"] = np.nan
    assert m.rank_amihud(f)[0] == []
    f = cross_section()
    f["tradable"] = False
    assert m.rank_amihud(f)[0] == []


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_sparse_slots_liquidity_and_industry_budgets(path):
    m = load(path)
    names = ["A", "B", "C", "D"]
    features = {
        c: {"industry": "I1" if i < 2 else "I2", "amount_med20": 20_000_000 + i * 1e6}
        for i, c in enumerate(names)
    }
    weights = m.allocation_weights(names, features, 1_000_000)
    assert sum(weights.values()) <= 0.4 + 1e-12
    assert all(
        1_000_000 * m.INVESTED * w <= features[c]["amount_med20"] * 0.01 + 1e-6
        for c, w in weights.items()
    )
    if m.USE_INDUSTRY_CAP:
        assert sum(weights[c] for c in ("A", "B")) <= 0.2 + 1e-12
        assert sum(weights[c] for c in ("C", "D")) <= 0.2 + 1e-12
    if m.USE_LIQUIDITY_TILT:
        assert max(weights.values()) / min(weights.values()) <= 1.5 + 1e-12
    huge = m.allocation_weights(names, features, 100_000_000)
    assert sum(huge.values()) < sum(weights.values())


def test_refill_cannot_bypass_industry_cap_or_replace_unaffordable_slot():
    m = load(FAMILY / "variants/industry_cap.py")
    f = {c: {"industry": "I1", "tradable": True, "close": 10.0} for c in ["A", "B", "C"]}
    f["D"] = {"industry": "I2", "tradable": True, "close": 1000.0}
    f["E"] = {"industry": "I3", "tradable": True, "close": 10.0}
    assert m.refill_names(["A", "B"], ["A", "B", "C"], f, 10_000) == ["A", "B"]
    assert m.pick_initial(["D", "E"], {c: r["close"] for c, r in f.items()}, 1, 10_000) == []


def price_frames():
    dates = pd.bdate_range("2026-09-01", periods=22)
    raw = pd.DataFrame(
        {
            "time": dates,
            "code": "A",
            "close": 10.0,
            "open": 10.0,
            "high": 10.1,
            "high_limit": 11.0,
            "low_limit": 9.0,
            "money": 30_000_000.0,
            "paused": False,
            "pre_close": 10.0,
        }
    )
    adj = pd.DataFrame({"time": dates, "code": "A", "close": 10.0 * 1.01 ** np.arange(22)})
    turns = pd.DataFrame({"day": dates[-20:], "code": "A", "turnover_ratio": 2.0})
    return dates, raw, adj, turns


def test_factors_exclude_future_and_reject_missing_limit_history():
    m = load()
    dates, raw, adj, turns = price_frames()
    result = m.calculate_factors(raw, adj, turns, dates[-1].date())
    assert result.loc["A", "amihud"] == pytest.approx(0.01 / 30_000_000)
    changed = pd.concat([raw, raw.tail(1).assign(time=dates[-1] + pd.Timedelta(days=4), money=1.0)])
    pd.testing.assert_frame_equal(
        result, m.calculate_factors(changed, adj, turns, dates[-1].date())
    )
    raw.loc[5, "high_limit"] = np.nan
    assert pd.isna(m.calculate_factors(raw, adj, turns, dates[-1].date()).loc["A", "limit_freq"])


def execution_fixture(m):
    m.g = SimpleNamespace(
        pending=True,
        data_ok=True,
        target_shares=None,
        execution_day=None,
        target_weights={"B": 0.1},
        completed=[],
        plan_nav=100_000.0,
        names=["B"],
    )
    m.log = SimpleNamespace(warn=lambda *x: None)
    m.get_open_orders = lambda: {}

    def snap(**kw):
        return SimpleNamespace(
            last_price=10.0, paused=False, is_st=False, high_limit=11.0, low_limit=9.0, **kw
        )

    m.get_current_data = lambda: {"A": snap(), "B": snap()}
    context = SimpleNamespace(
        current_dt=pd.Timestamp("2026-10-23 09:30"),
        portfolio=SimpleNamespace(positions={}, total_value=100_000.0, available_cash=100_000.0),
    )
    return context


def test_failed_sell_blocks_buys_and_retries_are_idempotent():
    m = load()
    c = execution_fixture(m)
    c.portfolio.positions = {"A": SimpleNamespace(total_amount=100, closeable_amount=0)}
    orders = []
    m.order_target = lambda *args: orders.append(args)
    m.execute(c)
    assert orders == [] and m.g.pending
    c.portfolio.positions = {}

    def fill(code, amount):
        orders.append((code, amount))
        c.portfolio.positions[code] = SimpleNamespace(total_amount=amount, closeable_amount=0)

    m.order_target = fill
    m.execute(c)
    m.execute(c)
    assert len(orders) == 1
    assert orders[0][1] % 100 == 0 and not m.g.pending


def test_partial_fill_and_open_orders_do_not_duplicate_intents():
    m = load()
    c = execution_fixture(m)
    orders = []
    pending = {}

    def fill(code, amount):
        orders.append((code, amount))
        pending["order"] = True
        c.portfolio.positions[code] = SimpleNamespace(total_amount=100, closeable_amount=0)

    m.order_target = fill
    m.get_open_orders = lambda: pending
    m.execute(c)
    m.execute(c)
    assert len(orders) == 1 and m.g.pending
    desired = m.g.target_shares["B"]
    c.portfolio.positions["B"].total_amount = desired
    pending.clear()
    m.execute(c)
    assert not m.g.pending and len(orders) == 1


def test_preparation_failure_suspends_existing_intents():
    m = load()
    c = execution_fixture(m)
    m.g.last_observation = None
    m.g.last_rebalance = None
    m.log = SimpleNamespace(error=lambda *x: None)
    m.load_cross_section = lambda date: (_ for _ in ()).throw(
        ValueError("missing historical input")
    )
    c.previous_date = pd.Timestamp("2026-10-22").date()
    m.prepare(c)
    assert not m.g.data_ok
    orders = []
    m.order_target = lambda *a: orders.append(a)
    m.execute(c)
    assert orders == []


def test_amihud_ranking_is_invariant_to_currency_unit_scale():
    m = load()
    frame = cross_section()
    ranking = m.rank_amihud(frame)[0]
    frame["amihud"] *= 1e-10
    assert m.rank_amihud(frame)[0] == ranking


def test_split_does_not_create_false_overnight_momentum():
    m = load()
    dates, raw, adj, turns = price_frames()
    adj["close"] = 10.0
    raw.loc[17:, ["open", "close", "high", "high_limit", "low_limit"]] *= 0.5
    result = m.calculate_factors(raw, adj, turns, dates[-1].date())
    assert result.loc["A", "ovm"] == pytest.approx(0.0)
    assert result.loc["A", "amihud"] == pytest.approx(0.0)


def test_completed_position_keeps_corporate_action_shares_during_retry():
    m = load()
    context = execution_fixture(m)
    context.portfolio.positions["B"] = SimpleNamespace(total_amount=2000, closeable_amount=2000)
    m.g.completed = ["B"]
    m.g.execution_day = pd.Timestamp("2026-10-22").date()
    orders = []
    m.order_target = lambda *args: orders.append(args)
    m.execute(context)
    assert orders == []
    assert m.g.target_shares["B"] == 2000


def test_target_budget_uses_current_nav_instead_of_initial_capital():
    m = load()
    frame = cross_section()
    small = m.build_plan(frame, 200_000.0)
    large = m.build_plan(frame, 2_000_000.0)
    assert small["names"] == large["names"]
    assert sum(small["weights"].values()) == pytest.approx(sum(large["weights"].values()))
