import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "inference.py"


def load_module():
    spec = importlib.util.spec_from_file_location("bank_extended_inference", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_curve(dates, returns):
    returns = np.asarray(returns, dtype=float)
    return pd.DataFrame({"trade_date": dates, "daily_return": returns,
                         "total_value": 1e6*np.cumprod(1+returns)})


def result(selector, sharpe, exposure=.8, turnover=2., **scenario):
    return {"scenario": {"selector": selector, **scenario},
            "development": {"sharpe": sharpe, "average_exposure": exposure,
                            "turnover": turnover},
            "validation": {"sharpe": 999.}, "later": {"sharpe": 999.}}


@pytest.fixture
def example():
    dates = pd.bdate_range("2019-02-22", "2026-10-23")
    rng = np.random.default_rng(99)
    lowvol = rng.normal(.0003, .008, len(dates))
    banking = lowvol*.8+rng.normal(0., .004, len(dates))
    better = lowvol+rng.normal(.0007, .002, len(dates))
    worse = lowvol+rng.normal(-.0001, .003, len(dates))
    curves = {"SH512890__none": make_curve(dates, lowvol),
              "SH512800__none": make_curve(dates, banking),
              "value__none": make_curve(dates, better),
              "credit__none": make_curve(dates, worse),
              "thin__none": make_curve(dates, worse*.1),
              "equal__none": make_curve(dates, banking),
              "value__fixed50": make_curve(dates, better*.5)}
    results = {"value__none": result("value", 1.2),
               "credit__none": result("credit", .9),
               "thin__none": result("thin", 9., exposure=.1),
               "equal__none": result("equal", 10.),
               "value__fixed50": result("value", 11., fixed_exposure=.5),
               "SH512890__none": {"scenario": {"etf": "SH512890"},
                                     "development": {"sharpe": 20., "average_exposure": .98}},
               "SH512800__none": {"scenario": {"etf": "SH512800"},
                                     "development": {"sharpe": 20., "average_exposure": .98}},
               "cache_entry": {"status": "error", "development": {"sharpe": 100.}}}
    return results, curves


def test_winner_only_uses_development_and_excludes_non_candidates(example):
    module = load_module()
    results, curves = example
    results["credit__none"]["validation"]["sharpe"] = 1000.
    output = module.analyze_results(results, curves)
    assert output["selection"]["winner"] == "value__none"
    assert output["selection"]["period"] == ["2019-02-22", "2021-12-31"]
    family = output["family_test"]["candidates"]
    assert set(family) == {"value__none", "credit__none", "thin__none"}
    assert output["family_test"]["period"][0] >= "2022-01-01"
    json.dumps(output, allow_nan=False)


def test_robustness_checks_cannot_replace_locked_primary_choice(example):
    module=load_module()
    results,curves=example
    results["robust"]=result("credit",100.,robustness=True)
    output=module.analyze_results(results,curves)
    assert output["selection"]["winner"]=="value__none"
    assert "robust" not in output["family_test"]["candidates"]


def test_shared_bootstrap_multiplicity_never_lowers_pvalue(example):
    module = load_module()
    output = module.analyze_results(*example)
    family = output["family_test"]
    assert family["bootstrap_samples"] >= 1000
    assert family["block_trading_days"] == 63
    for estimate in family["candidates"].values():
        assert estimate["adjusted_p_one_sided"] >= estimate["raw_p_one_sided"]
        assert 0 <= estimate["adjusted_p_one_sided"] <= 1
        assert estimate["simultaneous_95_interval_annualized_mean_difference"][0] <= estimate["annualized_mean_difference"]
    assert family["candidates"]["value__none"]["adjusted_p_one_sided"] < .05


def test_identical_account_differences_are_zero_and_degenerate_tests_not_significant():
    module = load_module()
    dates = pd.bdate_range("2019-02-22", "2026-10-23")
    returns = np.random.default_rng(4).normal(.0002, .004, len(dates))
    curve = make_curve(dates, returns)
    output = module.analyze_results(
        {"same__none": result("same", 1.)},
        {"same__none": curve, "SH512890__none": curve.copy(),
         "SH512800__none": curve.copy()})
    estimate = output["family_test"]["candidates"]["same__none"]
    assert estimate["adjusted_p_one_sided"] == 1.
    assert estimate["annualized_mean_difference"] == pytest.approx(0)
    paired = output["locked_winner"]["comparisons"]["SH512890__none"]
    assert paired["cagr_difference_95_interval"] == pytest.approx([0., 0.])
    assert paired["resampled_positive_fraction_diagnostic"] == 0.


def test_tie_breaker_is_lower_development_turnover_then_name(example):
    module = load_module()
    results, curves = example
    results["credit__none"]["development"]["sharpe"] = 1.2
    results["credit__none"]["development"]["turnover"] = 1.
    assert module.analyze_results(results, curves)["selection"]["winner"] == "credit__none"


def test_invalid_curve_is_rejected_instead_of_becoming_a_winner(example):
    module = load_module()
    results, curves = example
    curves["value__none"].loc[10, "total_value"] = -1.
    with pytest.raises(ValueError, match="total_value"):
        module.analyze_results(results, curves)


def test_no_eligible_winner_keeps_family_test_and_reports_empty_selection(example):
    module = load_module()
    results, curves = example
    for item in results.values():
        item.get("development", {})["average_exposure"] = .1
    output = module.analyze_results(results, curves)
    assert output["selection"]["winner"] is None
    assert output["locked_winner"] is None
    assert len(output["family_test"]["candidates"]) == 3
