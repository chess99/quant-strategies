"""旧训练毛分组收益相关只作描述，不删除缺失日期或替换已冻结选择。"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "studies/factor-research/describe_initial_factor_returns.py"
    spec = importlib.util.spec_from_file_location("initial_returns_test", path)
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def source_rows():
    rows = []
    for cohort in ("own", "common16"):
        for factor, values in (("a", [1., 2., 3.]), ("b", [-1., -2., -3.]),
                               ("constant", [1., 1., 1.])):
            for day, value in zip(pd.date_range("2019-01-01", periods=3), values):
                rows.append(dict(forecast_date=day, factor_id=factor, horizon=20,
                    cohort=cohort, n_requested=100, n_pairs=100, group_status="ok",
                    q1_n=20, q5_n=20, q1_mean=0., q5_mean=value))
    return pd.DataFrame(rows)


def test_correlations_preserve_sign_and_do_not_fill_constant_diagonal():
    out = module().describe_returns(source_rows(), ["a", "b", "constant"])
    pairs = out["pairs"].set_index(["cohort", "left_factor", "right_factor"])
    assert pairs.loc[("own", "a", "b"), "pearson"] == pytest.approx(-1.)
    assert pairs.loc[("common16", "a", "a"), "pearson"] == pytest.approx(1.)
    assert pd.isna(pairs.loc[("own", "constant", "constant"), "pearson"])
    assert pairs.loc[("own", "constant", "constant"), "status"] == "constant_series"
    assert len(pairs) == 2 * 3 * 3


def test_missing_tails_and_nonfinite_means_retain_grid_and_pairwise_counts():
    rows = source_rows()
    selected = rows.cohort.eq("own") & rows.factor_id.eq("b")
    rows.loc[selected & rows.forecast_date.eq(pd.Timestamp("2019-01-01")), "q5_n"] = 0
    rows.loc[selected & rows.forecast_date.eq(pd.Timestamp("2019-01-02")), "q1_mean"] = np.inf
    out = module().describe_returns(rows, ["a", "b", "constant"])
    spreads = out["spreads"]
    assert len(spreads) == len(rows)
    b = spreads.loc[spreads.cohort.eq("own") & spreads.factor_id.eq("b")]
    assert b.spread_status.tolist() == ["empty_tail", "nonfinite_tail_mean", "ok"]
    pair = out["pairs"].query("cohort == 'own' and left_factor == 'a' and right_factor == 'b'").iloc[0]
    assert pair.n_pair_dates == 1
    assert pd.isna(pair.pearson)
    assert pair.status == "insufficient_pair_dates"
    assert out["pairs"].query("cohort == 'common16' and left_factor == 'a' and right_factor == 'b'").iloc[0].n_pair_dates == 3


def test_bad_group_status_is_not_silently_accepted_even_with_tail_means():
    rows = source_rows()
    rows.loc[0, "group_status"] = "insufficient_pairs"
    out = module().describe_returns(rows, ["a", "b", "constant"])
    row = out["spreads"].query("cohort == 'own' and factor_id == 'a'").iloc[0]
    assert row.spread_status == "source_group_not_ok"
    assert pd.isna(row.q5_minus_q1)


def test_duplicate_missing_factor_and_foreign_dates_are_rejected():
    mod = module()
    rows = source_rows()
    for changed in (pd.concat([rows, rows.iloc[[0]]]), rows.iloc[1:],
                    rows.assign(forecast_date=pd.Timestamp("2023-01-01"))):
        with pytest.raises(ValueError):
            mod.describe_returns(changed, ["a", "b", "constant"])
    with pytest.raises(ValueError):
        mod.describe_returns(rows, ["a", "b"])


def test_annual_means_are_date_equal_and_never_compounded():
    rows = source_rows()
    rows.loc[0, "q5_n"] = 40
    out = module().describe_returns(rows, ["a", "b", "constant"])
    annual = out["annual"].query("cohort == 'own' and factor_id == 'a'").iloc[0]
    assert annual.year == 2019
    assert annual.n_requested_dates == 3
    assert annual.n_finite_dates == 3
    assert annual.mean_q5_minus_q1 == 2.


def test_load_checks_archive_period_and_per_date_bytes(tmp_path):
    mod = module()
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "per-date.csv"
    source_rows().to_csv(path, index=False)
    manifest = dict(experiment_id="initial16-training__historical800", period=dict(mod.PERIOD),
        metrics=dict(estimates=[dict(factor_id=x) for x in ["a", "b", "constant"]]),
        artifacts_sha256={"per-date.csv": mod.sha256_file(path)})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="16"):
        mod.load_archive(tmp_path)
    manifest["metrics"]["estimates"] = [dict(factor_id=f"f{i}") for i in range(16)]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    mod.load_archive(tmp_path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        mod.load_archive(tmp_path)
    manifest["period"]["end"] = "2026-10-23"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="period"):
        mod.load_archive(tmp_path)
