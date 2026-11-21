"""Run the frozen industry-leader screen in the 2018–2022 development period."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import sha256_file
from quant_research.paths import data_path
from quant_research.result_export import (
    input_summary,
    prepare_result_directory,
    write_local_result_manifest,
)

START = pd.Timestamp("2018-01-01")
END = pd.Timestamp("2022-12-31")
CUTOFF = pd.Timestamp("2023-01-01", tz="Asia/Shanghai")
KEYS = ["symbol", "forecast_date", "decision_at"]
PORTFOLIOS = ("signal_return", "control_return")
PERIODS_PER_YEAR = 252 / 20


def top_fifth(frame, column):
    ranked = frame.sort_values([column, "symbol"], ascending=[False, True])
    return ranked.head((len(frame) + 4) // 5)


def mark_followers(eligible):
    leaders, followers = [], []
    for _, industry in eligible.groupby(["forecast_date", "industry"], sort=True):
        if len(industry) < 10:
            continue
        leading = top_fifth(industry, "total_market_cap")
        following = industry.drop(index=leading.index).copy()
        following["leader_return"] = leading.return_20.mean()
        following["signal"] = following.leader_return - following.return_20
        leaders.append(leading)
        followers.append(following)
    return pd.concat(leaders), pd.concat(followers)


def build_portfolios(followers):
    ordered = followers.sort_values(["return_20", "symbol"])
    sections = [
        ordered.iloc[indices].assign(quintile=rank, selected=False)
        for rank, indices in enumerate(np.array_split(np.arange(len(ordered)), 5), start=1)
    ]
    for section in sections:
        selected = top_fifth(section, "signal").index
        section.loc[selected, "selected"] = True
        section["signal_weight"] = np.where(section.selected, 0.2 / len(selected), 0.0)
        section["control_weight"] = 0.2 / len(section)
    return pd.concat(sections)


def date_returns(portfolios):
    selected = portfolios.loc[portfolios.selected]
    gross = portfolios.gross_return
    result = {
        "selected_total": len(selected),
        "selected_paired": int(selected.gross_return.count()),
        "control_total": len(portfolios),
        "control_paired": int(gross.count()),
    }
    for side, frame in [("signal", selected), ("control", portfolios)]:
        grouped = frame.groupby("quintile")
        means = grouped.gross_return.mean()
        result[f"{side}_return"] = means.mean(skipna=False)
        result[f"{side}_return_zero_missing"] = (
            frame.gross_return.fillna(0) * frame[f"{side}_weight"]
        ).sum()
        for quintile in range(1, 6):
            result[f"{side}_q{quintile}_return"] = means.loc[quintile]
        result[f"{side}_target_past_return"] = (frame.return_20 * frame[f"{side}_weight"]).sum()
        result[f"{side}_target_leader_return"] = (frame.leader_return * frame[f"{side}_weight"]).sum()
    result["spread"] = result["signal_return"] - result["control_return"]
    result["spread_zero_missing"] = (
        result["signal_return_zero_missing"] - result["control_return_zero_missing"]
    )
    result["spread_complete_date"] = result["spread"] if gross.notna().all() else np.nan
    for quintile, rows in portfolios.groupby("quintile"):
        picked = rows.loc[rows.selected]
        for field in ("return_20", "leader_return"):
            result[f"q{quintile}_{field}_difference"] = picked[field].mean() - rows[field].mean()
        result[f"q{quintile}_spread"] = picked.gross_return.mean() - rows.gross_return.mean()
    result["all_followers_return"] = gross.mean()
    result["unconditional_signal_spread"] = (
        top_fifth(portfolios, "signal").gross_return.mean() - gross.mean()
    )
    result["own_reversal_spread"] = (
        portfolios.loc[portfolios.quintile.eq(1), "gross_return"].mean() - gross.mean()
    )
    return result


def label_coverage(periods, side):
    return periods[f"{side}_paired"].sum() / periods[f"{side}_total"].sum()


def screen_gates(periods):
    valid = periods.dropna(subset=["spread"])
    years = valid.groupby(valid.forecast_date.dt.year).spread.mean()
    best = years.idxmax()
    remaining_mean = valid.loc[valid.forecast_date.dt.year.ne(best), "spread"].mean()
    coverage = min(label_coverage(periods, "selected"), label_coverage(periods, "control"))
    mean = valid.spread.mean()
    positive_years = int(years.gt(0).sum())
    passes = {
        "at_least_36_periods": len(valid) >= 36,
        "at_least_95_percent_paired_labels": bool(coverage >= 0.95),
        "at_least_30_basis_points_per_period": bool(mean >= 0.003),
        "at_least_three_positive_years": positive_years >= 3,
        "positive_without_best_year": bool(remaining_mean > 0),
    }
    return dict(
        periods=len(valid), paired_label_coverage=coverage, mean_spread=mean,
        positive_calendar_years=positive_years, best_calendar_year=best,
        mean_without_best_year=remaining_mean, passes=passes, promoted=all(passes.values()),
    )


def scan(paths, columns, criteria):
    return ds.dataset(paths, format="parquet").to_table(
        columns=columns, filter=criteria,
    ).to_pandas()


def accepted_panel(input_dir):
    summary_path = input_dir / "summary.json"
    acceptance_path = input_dir / "acceptance.json"
    summary = json.loads(summary_path.read_text())
    acceptance = json.loads(acceptance_path.read_text())
    expected = json.loads(
        (ROOT / "studies/factor-research/inputs/initial-panel-acceptance.json").read_text()
    )
    if (
        not acceptance["passed"] or acceptance["summary_sha256"] != sha256_file(summary_path)
        or acceptance["summary_sha256"] != expected["summary_sha256"]
        or acceptance["run_signature"] != expected["run_signature"]
    ):
        raise ValueError("The initial panel does not match the registered independent acceptance.")
    partitions = {kind: [] for kind in ("features", "labels", "context")}
    for part in summary["partitions"]:
        for kind in partitions:
            item = part["artifacts"][kind]
            path = input_dir / item["path"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"Panel partition changed after acceptance: {item['path']}")
            partitions[kind].append(str(path))
    return partitions, acceptance


def load_observations(partitions):
    development = ds.field("forecast_date") >= START
    development &= ds.field("forecast_date") <= END
    horizon = ds.field("horizon") == 20
    schedule = scan(partitions["labels"][:1], ["forecast_date", "label_end"], development & horizon)
    matching_dates = schedule.loc[schedule.label_end.lt(CUTOFF), "forecast_date"]
    dates = ds.field("forecast_date").isin(matching_dates.tolist())
    context = scan(
        partitions["context"], [*KEYS, "industry", "total_market_cap"],
        dates & ds.field("historical_member") & ds.field("ordinary_a_share"),
    )
    features = scan(
        partitions["features"], [*KEYS, "value"],
        dates & (ds.field("factor_id") == "return_20") & ds.field("feature_eligible"),
    ).rename(columns={"value": "return_20"})
    panel = context.merge(features, on=KEYS, how="left", validate="one_to_one")
    if set(panel.forecast_date) != set(matching_dates):
        raise ValueError("Historical observations do not exactly match the accepted label calendar.")
    return panel, dates & horizon & (ds.field("label_end") < CUTOFF)


def freeze_portfolios(panel):
    source = panel.assign(
        has_industry=panel.industry.notna() & panel.industry.ne(""),
        has_cap=np.isfinite(panel.total_market_cap) & panel.total_market_cap.gt(0),
        has_return=np.isfinite(panel.return_20),
    )
    flags = ["has_industry", "has_cap", "has_return"]
    ready = source.loc[source[flags].all(axis=1)]
    leaders, followers = mark_followers(ready)
    portfolios = pd.concat(build_portfolios(frame) for _, frame in followers.groupby("forecast_date"))
    cover = (
        source.groupby("forecast_date")[flags].sum().join(
            source.groupby("forecast_date").size().rename("ordinary_members")
        ).join(ready.groupby("forecast_date").size().rename("inputs_complete"))
        .join(leaders.groupby("forecast_date").size().rename("leaders"))
        .join(leaders.groupby("forecast_date").industry.nunique().rename("industries"))
    )
    if set(portfolios.forecast_date) != set(source.forecast_date):
        raise ValueError("A historical observation has no qualifying portfolio.")
    return portfolios, cover


def attach_returns(portfolios, labels):
    joined = portfolios.merge(labels, on=KEYS, how="left", validate="one_to_one")
    valid = joined.status.eq("ok") & joined.matured.eq(True) & np.isfinite(joined.gross_return)
    return joined.assign(gross_return=joined.gross_return.where(valid))


def portfolio_metrics(returns, target_turnover):
    series = returns.dropna()
    wealth = np.r_[1., (1 + series).cumprod()]
    drawdown = wealth / np.maximum.accumulate(wealth) - 1
    underwater = 0
    longest = 0
    for value in drawdown:
        underwater = underwater + 1 if value < 0 else 0
        longest = max(longest, underwater)
    return dict(
        cumulative_return=wealth[-1] - 1,
        annualized_return=wealth[-1] ** (PERIODS_PER_YEAR / len(series)) - 1,
        sharpe=series.mean() / series.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR),
        max_drawdown=drawdown.min(), longest_underwater_periods=longest,
        average_target_turnover=target_turnover.mean(),
    )


def summarize_periods(periods):
    numeric_columns = [
        "spread", "spread_zero_missing", "spread_complete_date",
        "unconditional_signal_spread", "own_reversal_spread",
        "signal_target_past_return", "control_target_past_return",
        "signal_target_leader_return", "control_target_leader_return",
        *PORTFOLIOS, *[f"q{i}_spread" for i in range(1, 6)],
        *[f"q{i}_{field}_difference" for i in range(1, 6)
          for field in ("return_20", "leader_return")],
    ]
    return dict(
        observations=len(periods), valid_periods=periods.spread.count(),
        complete_dates=periods.spread_complete_date.count(),
        positive_periods=periods.spread.gt(0).sum(),
        selected_coverage=label_coverage(periods, "selected"),
        control_coverage=label_coverage(periods, "control"),
        **periods[numeric_columns].mean().to_dict(),
        signal_metrics=portfolio_metrics(periods.signal_return, periods.signal_turnover),
        control_metrics=portfolio_metrics(periods.control_return, periods.control_turnover),
    )


def run(input_dir, output):
    partitions, acceptance = accepted_panel(input_dir)
    panel, label_filter = load_observations(partitions)
    portfolios, coverage = freeze_portfolios(panel)
    labels = scan(
        partitions["labels"],
        [*KEYS, "label_end", "matured", "status", "reason_codes", "gross_return"],
        label_filter,
    )
    scored = attach_returns(portfolios, labels)
    periods = pd.DataFrame(
        [{"forecast_date": day, "label_end": rows.label_end.max(), **date_returns(rows)}
         for day, rows in scored.groupby("forecast_date", sort=True)]
    ).set_index("forecast_date")
    for side in ("signal", "control"):
        weights = portfolios.pivot(
            index="forecast_date", columns="symbol", values=f"{side}_weight"
        ).fillna(0)
        periods[f"{side}_turnover"] = weights.diff().abs().sum(axis=1, min_count=1) / 2
    periods = periods.join(coverage).reset_index()
    annual = {str(year): summarize_periods(rows)
              for year, rows in periods.groupby(periods.forecast_date.dt.year)}
    blocks = {
        f"{first}–{last}": summarize_periods(
            periods.loc[periods.forecast_date.dt.year.between(first, last)]
        )
        for first, last in ((2018, 2019), (2020, 2022))
    }
    result = {
        "experiment": "industry-leaders-development-screen",
        "platform": "local",
        "baseline": "equal-weighted all followers within own trailing return quintile",
        "costs": "none; gross-label portfolio diagnostic",
        "development_start": str(START.date()),
        "label_exit_cutoff_inclusive": str(END.date()),
        "first_observation": str(periods.forecast_date.min().date()),
        "last_observation": str(periods.forecast_date.max().date()),
        "last_label_exit": str(periods.label_end.max().date()),
        "acceptance_summary_sha256": acceptance["summary_sha256"],
        "post_2022_returns_accessed": False,
        "gates": screen_gates(periods),
        "overall": summarize_periods(periods),
        "annual": annual,
        "blocks": blocks,
        "coverage": {
            name: int(periods[name].sum())
            for name in ("ordinary_members", "has_industry", "has_cap", "has_return",
                         "inputs_complete", "leaders", "control_total", "control_paired",
                         "selected_total", "selected_paired")
        },
        "inputs": [input_summary("factor-research/initial-panel", {
            "provider": "Accepted historical CSI 800 panel, JoinQuant-independent local research",
            "version": acceptance["run_signature"],
            "start": str(periods.forecast_date.min().date()),
            "end": str(periods.forecast_date.max().date()),
            "row_count": len(panel),
            "session_count": len(periods),
            "symbol_count": int(panel.symbol.nunique()),
            "quality_grade": "B; industry based on effective-date history; market data dated batches",
        })],
        "references": {
            "input_acceptance": "studies/factor-research/inputs/initial-panel-acceptance.json",
            "cohort_and_timing": "studies/factor-research/evaluation-contract.json",
            "industry_data": "docs/local-research/fundamentals-and-industry.md",
            "specification": str((HERE / "protocol.md").relative_to(ROOT)),
        },
        "artifacts": {
            "per_period": "raw/per-period.csv",
            "label_status": "raw/label-status.csv",
            "label_reasons": "raw/label-reasons.csv",
        },
    }
    output = prepare_result_directory(
        output, experiment="industry-leaders-development-screen", repo_root=ROOT
    )
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    periods.to_csv(raw / "per-period.csv", index=False)
    scored = scored.assign(status=scored.status.fillna("missing_row"))
    group_keys = ["forecast_date", "selected", "status"]
    scored.groupby(group_keys).size().rename("count").to_csv(raw / "label-status.csv")
    scored.explode("reason_codes").groupby(
        [*group_keys, "reason_codes"]
    ).size().rename("count").to_csv(raw / "label-reasons.csv")
    manifest = write_local_result_manifest(output, result, source_paths=[__file__], repo_root=ROOT)
    print(json.dumps(json.loads(manifest.read_text())["gates"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=data_path(
        "quant-research/experiments/factor-research/initial-panel"
    ))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
