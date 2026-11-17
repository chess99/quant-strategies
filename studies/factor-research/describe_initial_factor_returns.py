"""补充首批16训练期毛Q5−Q1时间相关；只读已归档分组，不重选因子。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import sha256_file
from quant_research.result_export import local_code_source, prepare_result_directory


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/2026-11-16__initial16-training__historical800"
PERIOD = dict(start="2018-01-02", end="2020-12-31",
              fit_cutoff="2021-01-01T00:00:00+08:00")
COHORTS = ("own", "common16")


def load_archive(directory):
    """只读取旧训练清单及其已绑定的公开per-date，不访问任何面板或新标签。"""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("experiment_id") != "initial16-training__historical800"
            or manifest.get("period") != PERIOD):
        raise ValueError("requires original initial16 training archive and exact period")
    path = directory / "raw/per-date.csv"
    digest = sha256_file(path)
    if digest != manifest["artifacts_sha256"]["per-date.csv"]:
        raise ValueError("archived per-date digest differs from original manifest")
    factors = list(dict.fromkeys(row["factor_id"] for row in manifest["metrics"]["estimates"]))
    if len(factors) != 16:
        raise ValueError("requires all 16 original factors")
    return pd.read_csv(path, float_precision="round_trip"), factors, digest


def describe_returns(frame, factors):
    """保留两范围全部日期/因子；空尾、非有限值或不合格源分组不产生spread。

    Q5/Q1按原始因子值高低排序，不乘训练选出的方向。时间相关按每对共同
    有限日期计算Pearson；少于2期或任一常量时不定义，包括对角线。
    """
    required = {"forecast_date", "factor_id", "cohort", "horizon", "n_requested",
                "n_pairs", "group_status", "q1_mean", "q1_n", "q5_mean", "q5_n"}
    if required.difference(frame):
        raise ValueError("archived group columns are missing")
    selected = frame.loc[frame.horizon.eq(20), list(required)].copy()
    if selected.empty:
        raise ValueError("missing h20 training groups")
    selected["forecast_date"] = pd.to_datetime(selected.forecast_date, errors="raise")
    if (selected.forecast_date.dt.tz is not None
            or not selected.forecast_date.between(PERIOD["start"], PERIOD["end"]).all()):
        raise ValueError("only old naive-date 2018–2020 training groups are allowed")
    if selected.forecast_date.ne(selected.forecast_date.dt.normalize()).any():
        raise ValueError("forecast dates must be whole observation dates")
    if (len(factors) != len(set(factors)) or set(selected.factor_id) != set(factors)
            or set(selected.cohort) != set(COHORTS)):
        raise ValueError("factor/cohort identities differ from full registered set")
    keys = ["cohort", "factor_id", "forecast_date"]
    if selected.duplicated(keys).any():
        raise ValueError("duplicate archived group identity")
    dates = sorted(selected.forecast_date.unique())
    expected = pd.MultiIndex.from_product([COHORTS, factors, dates], names=keys)
    if set(selected.set_index(keys).index) != set(expected):
        raise ValueError("incomplete factor/cohort/date grid")
    selected = selected.set_index(keys).reindex(expected).reset_index()
    for column in ("n_requested", "n_pairs", "q1_n", "q5_n"):
        values = pd.to_numeric(selected[column], errors="raise")
        if not (np.isfinite(values) & values.ge(0) & values.eq(np.floor(values))).all():
            raise ValueError("archived group counts must be nonnegative integers")
        selected[column] = values.astype("int64")
    if (selected.q1_n.gt(selected.n_pairs) | selected.q5_n.gt(selected.n_pairs)
            | selected.n_pairs.gt(selected.n_requested)).any():
        raise ValueError("archived tail/pair counts exceed parent sample")
    for column in ("q1_mean", "q5_mean"):
        selected[column] = pd.to_numeric(selected[column], errors="raise")
    finite = np.isfinite(selected.q1_mean) & np.isfinite(selected.q5_mean)
    nonempty = selected.q1_n.gt(0) & selected.q5_n.gt(0)
    qualified = selected.group_status.eq("ok")
    selected["spread_status"] = np.select(
        [~qualified, ~nonempty, ~finite],
        ["source_group_not_ok", "empty_tail", "nonfinite_tail_mean"], default="ok")
    selected["q5_minus_q1"] = (selected.q5_mean - selected.q1_mean).where(
        qualified & nonempty & finite)
    # Nonfinite original means retain their explicit reason; CSV writes unknown rather than infinity.
    selected[["q1_mean", "q5_mean"]] = selected[["q1_mean", "q5_mean"]].replace(
        [np.inf, -np.inf], np.nan)

    pairs, matrices, counts = [], {}, {}
    for cohort in COHORTS:
        values = selected.loc[selected.cohort.eq(cohort)].pivot(
            index="forecast_date", columns="factor_id", values="q5_minus_q1").reindex(columns=factors)
        matrix = pd.DataFrame(np.nan, index=factors, columns=factors)
        count_matrix = pd.DataFrame(0, index=factors, columns=factors, dtype="int64")
        for left in factors:
            for right in factors:
                valid = values[left].notna() & values[right].notna()
                a, b = values.loc[valid, left], values.loc[valid, right]
                n = int(valid.sum())
                status, correlation = "ok", np.nan
                if n < 2:
                    status = "insufficient_pair_dates"
                elif a.nunique() < 2 or b.nunique() < 2:
                    status = "constant_series"
                else:
                    correlation = float(np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1])
                    if not np.isfinite(correlation):
                        status = "undefined_numeric_correlation"
                matrix.loc[left, right] = correlation
                count_matrix.loc[left, right] = n
                pairs.append(dict(cohort=cohort, left_factor=left, right_factor=right,
                    n_pair_dates=n, n_requested_dates=len(dates), pearson=correlation, status=status))
        matrices[cohort], counts[cohort] = matrix, count_matrix

    annual = []
    selected["year"] = selected.forecast_date.dt.year
    for (cohort, factor, year), rows in selected.groupby(["cohort", "factor_id", "year"], sort=False):
        valid = rows.q5_minus_q1.notna()
        annual.append(dict(cohort=cohort, factor_id=factor, year=int(year),
            n_requested_dates=len(rows), n_finite_dates=int(valid.sum()),
            mean_q1=float(rows.loc[valid, "q1_mean"].mean()),
            mean_q5=float(rows.loc[valid, "q5_mean"].mean()),
            mean_q5_minus_q1=float(rows.loc[valid, "q5_minus_q1"].mean())))
    selected = selected.drop(columns="year")
    columns = ["cohort", "factor_id", "forecast_date", "horizon", "n_requested", "n_pairs",
               "group_status", "q1_n", "q5_n", "q1_mean", "q5_mean", "q5_minus_q1", "spread_status"]
    return dict(spreads=selected[columns], pairs=pd.DataFrame(pairs), annual=pd.DataFrame(annual),
                correlations=matrices, pair_counts=counts)


def run(input_dir=ARCHIVE, output=None):
    frame, factors, digest = load_archive(input_dir)
    result = describe_returns(frame, factors)
    output = prepare_result_directory(output, experiment="initial16-training-factor-returns", repo_root=ROOT)
    artifacts = []
    for key, name in (("spreads", "factor-return-spreads.csv"),
                      ("pairs", "factor-return-pairs.csv"),
                      ("annual", "factor-return-annual.csv")):
        result[key].to_csv(output / name, index=False, float_format="%.17g")
        artifacts.append(name)
    for cohort in COHORTS:
        for key, suffix in (("correlations", "pearson"), ("pair_counts", "pair-counts")):
            name = f"factor-return-{cohort}-{suffix}.csv"
            result[key][cohort].rename_axis("factor_id").to_csv(output / name, float_format="%.17g")
            artifacts.append(name)
    summary = dict(schema_version=1, status="completed-descriptive-training-supplement",
        period=PERIOD, horizon=20, factors=factors, cohorts=list(COHORTS),
        input_artifact="raw/per-date.csv", input_artifact_sha256=digest,
        source=local_code_source([Path(__file__)], repo_root=ROOT),
        source_sha256=sha256_file(Path(__file__)),
        definition="Raw high-value Q5 mean gross forward label minus raw low-value Q1 mean; unsigned original factor direction; date-equal time Pearson on pairwise finite spreads.",
        qualification="Source group_status=ok, positive counts in both tails and finite tail means; all other date/factor cells retained as unknown.",
        correlation_missing_rule="Fewer than2 shared finite dates, constant series or undefined numeric result is null, including diagonal; no zero/one fill.",
        annual_rule="Within calendar year, equal-weight mean of finite observation spreads; not compounded or annualized.",
        selection_performed=False, new_full_economic_labels_accessed=False,
        risk_evidence=dict(existing="raw and industry/size-adjusted IC with regression rank and sample counts",
                           not_established="industry/size/liquidity stratification and factor risk-exposure tables"),
        limitations=[
            "Gross hypothetical long-short group spreads are descriptive labels, not executable net account returns; no borrowing, fees, tax, delay or capacity adjustment.",
            "Own cohorts differ by factor and date; common16 uses the same accepted feature cohort but tail memberships differ. Pairwise finite dates are reported, not silently treated as a common balanced covariance estimate.",
            "Pairwise deletion can produce a matrix that is not positive semidefinite. No optimization or factor reselection is authorized by this supplement.",
            "Only36 finite h20 dates exist in this historical training experiment; correlations are noisy and have no significance or independent confirmation claim.",
            "The subsequent outer results are already consumed. This retrospective supplement does not restore unseen status or alter frozen signs, representatives, models or account decisions."],
        artifacts_sha256={name: sha256_file(output / name) for name in artifacts})
    (output / "factor-return-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=summary["status"], factor_count=len(factors),
        spread_rows=len(result["spreads"]), pair_rows=len(result["pairs"]),
        annual_rows=len(result["annual"]), selection_performed=False)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
