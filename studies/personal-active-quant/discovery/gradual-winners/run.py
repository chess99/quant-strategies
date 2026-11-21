"""Point-in-time CSI800 gradual-winners screen on the 2018–2022 development grid."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.research_panel import read_qlib_daily  # noqa: E402
from quant_research.data.store import sha256_file  # noqa: E402
from quant_research.factors.experiment import load_experiment  # noqa: E402
from quant_research.paths import data_path  # noqa: E402
from quant_research.result_export import (  # noqa: E402
    input_summary,
    local_code_source,
    prepare_result_directory,
    public_metadata,
    write_result_manifest,
)

STUDY = ROOT / "studies/factor-research"
START = pd.Timestamp("2018-01-02")
END = pd.Timestamp("2022-12-31")
CUTOFF = (END + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai")
EXPERIMENT = "gradual-winners__csi800-development"
QLIB_FIELDS = ["open", "high", "low", "close", "volume", "amount", "factor"]
KEYS = ["symbol", "forecast_date"]
CONTEXT_COLUMNS = [*KEYS, "historical_member", "ordinary_a_share", "cohort_eligible"]
LABEL_COLUMNS = [
    *KEYS, "label_start", "label_end", "horizon", "matured", "status", "reason_codes",
    "gross_return",
]
COVERAGE_STATUSES = ["eligible", "reported_pause", "missing_qlib", "no_trade_qlib"]


def load_accepted_panel(panel, calendar_file):
    summary_path = panel / "summary.json"
    summary = json.loads(summary_path.read_text())
    acceptance = json.loads((STUDY / "inputs/initial-panel-acceptance.json").read_text())
    contract = load_experiment(STUDY / "evaluation-contract.json")
    versions = summary["versions"]
    if (summary.get("status") != "complete-input-materialization-pending-independent-acceptance"
            or acceptance.get("passed") is not True
            or acceptance["summary_sha256"] != sha256_file(summary_path)
            or acceptance["run_signature"] != summary["run_signature"]
            or acceptance["verifier_sha256"] != sha256_file(STUDY / "verify_initial_panel.py")
            or versions["evaluation_contract_sha256"] != contract.contract_sha256
            or versions["calendar_sha256"] != sha256_file(calendar_file)
            or summary["requested_symbols"] != 1403 or summary["observations"] != 107):
        raise ValueError("requires the accepted initial-panel and its identical Qlib calendar")
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    spec = importlib.util.spec_from_file_location("registered_initial_panel", STUDY / "build_initial_panel.py")
    registered = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registered)
    observed = registered.observation_dates(calendar, contract.contract)
    if len(observed) != summary["observations"]:
        raise ValueError("registered initial-panel observation grid changed")
    return summary, acceptance, calendar, observed


def development_grid(calendar, observed):
    if (calendar.has_duplicates or not calendar.is_monotonic_increasing or calendar.tz is not None
            or not calendar.equals(calendar.normalize())):
        raise ValueError("Qlib calendar is not a strictly increasing, date-only grid")
    observed = pd.DatetimeIndex(observed)
    local = observed[observed.to_series().between(START, END).to_numpy()]
    locations = calendar.get_indexer(local)
    if (locations < 252).any() or (locations + 21 >= len(calendar)).any():
        raise ValueError("incomplete formation or forward grid")
    grid = pd.DataFrame({
        "formation_start": calendar[locations - 252],
        "formation_end": calendar[locations - 20],
        "label_start": calendar[locations + 1],
        "label_end": calendar[locations + 21],
    }, index=local).rename_axis("forecast_date")
    return grid.loc[grid.label_end.le(END)]


def verified_path(root, artifact):
    relative = Path(artifact["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe input artifact reference")
    path = root / relative
    if sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"accepted artifact changed: {relative}")
    return path


def formation(quotes, paused, dates):
    if len(dates) != 233:
        raise ValueError("formation needs 233 trading sessions")
    if paused.reindex(dates).eq(True).any():
        return "reported_pause", np.nan, np.nan
    values = quotes.reindex(dates)[QLIB_FIELDS].to_numpy(dtype="float64")
    if not np.isfinite(values).all() or (values[:, [0, 1, 2, 3, 6]] <= 0).any():
        return "missing_qlib", np.nan, np.nan
    if (values[:, [4, 5]] <= 0).any():
        return "no_trade_qlib", np.nan, np.nan
    close = values[:, 3]
    daily = np.round(close[1:] / close[:-1] - 1, decimals=6)
    continuity = (np.count_nonzero(daily > 0) - np.count_nonzero(daily < 0)) / daily.size
    return "eligible", close[-1] / close[0] - 1, continuity


def assign_groups(signals):
    ordered = signals.sort_values(["formation_return", "symbol"], ascending=[False, True])
    winners = ordered.iloc[:(len(ordered) + 4) // 5].copy()
    winners = winners.loc[winners.formation_return.gt(0)].reset_index(drop=True)
    winners["group"] = 0
    winners["selected"] = False
    if len(winners) < 5:
        return winners.iloc[:0]
    for group, indices in enumerate(np.array_split(winners.index.to_numpy(), 5), 1):
        rows = winners.loc[indices].sort_values(["continuity", "symbol"], ascending=[False, True])
        winners.loc[indices, "group"] = group
        winners.loc[rows.index[:(len(rows) + 4) // 5], "selected"] = True
    return winners


def build_assignments(panel, qlib, status_root, status_manifest, summary, calendar, grid):
    status_parts = {
        item["partition_values"]["symbol"]: item for item in status_manifest["data_files"]
    }
    contexts = []
    filters = [("forecast_date", "in", grid.index.tolist())]
    for part in summary["partitions"]:
        path = verified_path(panel, part["artifacts"]["context"])
        context = pd.read_parquet(path, columns=CONTEXT_COLUMNS, filters=filters)
        if (not context.symbol.eq(part["symbol"]).all()
                or set(context.forecast_date) != set(grid.index)
                or context.forecast_date.duplicated().any()
                or not context.cohort_eligible.eq(context.historical_member & context.ordinary_a_share).all()):
            raise ValueError("accepted context does not match the requested grid or cohort")
        contexts.append(context.loc[context.cohort_eligible, KEYS])
    candidates = pd.concat(contexts, ignore_index=True)
    if candidates.duplicated(KEYS).any():
        raise ValueError("duplicate observation members")

    rows = []
    status_symbols = 0
    history_start, history_end = grid.formation_start.min(), grid.formation_end.max()
    status_filters = [("trade_date", ">=", history_start), ("trade_date", "<=", history_end)]
    for symbol, members in candidates.groupby("symbol", sort=False):
        try:
            raw_quotes = read_qlib_daily(qlib, symbol, calendar)
            quotes = raw_quotes.set_index("trade_date").loc[history_start:history_end]
        except FileNotFoundError:
            quotes = pd.DataFrame(columns=QLIB_FIELDS, index=pd.DatetimeIndex([]), dtype=float)
        paused = pd.Series(dtype="boolean")
        if symbol in status_parts:
            path = verified_path(status_root, status_parts[symbol])
            status = pd.read_parquet(path, columns=["trade_date", "paused", "symbol"],
                                     filters=status_filters)
            if not status.symbol.eq(symbol).all() or status.trade_date.duplicated().any():
                raise ValueError("invalid reported session status identity")
            paused = status.set_index("trade_date").paused.astype("boolean")
            status_symbols += int(not paused.empty)
        for date in members.forecast_date:
            bounds = grid.loc[date]
            first, last = calendar.get_loc(bounds.formation_start), calendar.get_loc(bounds.formation_end)
            state, change, continuity = formation(quotes, paused, calendar[first:last + 1])
            rows.append((symbol, date, state, change, continuity))

    signals = pd.DataFrame(rows, columns=[*KEYS, "status", "formation_return", "continuity"])
    counts = (pd.crosstab(signals.forecast_date, signals.status)
              .reindex(index=grid.index, columns=COVERAGE_STATUSES, fill_value=0))
    coverage = grid.join(counts).assign(candidates=counts.sum(axis=1))
    assignments = []
    for day in grid.index:
        clean = signals.loc[signals.forecast_date.eq(day) & signals.status.eq("eligible")]
        assigned = assign_groups(clean)
        coverage.loc[day, "baseline_n"] = len(assigned)
        coverage.loc[day, "selected_n"] = int(assigned.selected.sum())
        assignments.append(assigned)
    coverage = coverage.astype({"selected_n": int, "baseline_n": int})
    return coverage, pd.concat(assignments, ignore_index=True), candidates.symbol.nunique(), status_symbols


def attach_labels(panel, summary, grid, assignments):
    if assignments.empty:
        return assignments.assign(
            gross_return=pd.Series(dtype=float), label_status=pd.Series(dtype=str),
            reason_codes=pd.Series(dtype=object),
        )
    partitions = {item["symbol"]: item for item in summary["partitions"]}
    labels = []
    for symbol, rows in assignments.groupby("symbol", sort=False):
        artifact = partitions[symbol]["artifacts"]["labels"]
        filters = [
            ("horizon", "==", 20), ("forecast_date", "in", rows.forecast_date.tolist()),
            ("label_end", "<", CUTOFF),
        ]
        path = verified_path(panel, artifact)
        frame = pd.read_parquet(path, columns=LABEL_COLUMNS, filters=filters)
        if not frame.symbol.eq(symbol).all() or not frame.forecast_date.isin(rows.forecast_date).all():
            raise ValueError("label reader returned a foreign identity")
        labels.append(frame)
    labels = pd.concat(labels, ignore_index=True)
    linked = assignments.merge(
        labels.rename(columns={"status": "source_label_status"}),
        on=KEYS, how="left", validate="one_to_one", indicator=True,
    )
    found = linked._merge.eq("both")
    for field in ["label_start", "label_end"]:
        expected = (linked.loc[found, "forecast_date"].map(grid[field])
                    .dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=9, minutes=30))
        if not linked.loc[found, field].eq(expected).all():
            raise ValueError("accepted label endpoint differs from the registered trading calendar")
    linked["label_status"] = linked.source_label_status.fillna("missing_accepted_label")
    valid = found & linked.matured.eq(True) & linked.label_status.eq("ok") & np.isfinite(linked.gross_return)
    linked.loc[linked.label_status.eq("ok") & ~valid, "label_status"] = "invalid_accepted_label"
    linked["gross_return"] = linked.gross_return.where(valid)
    return linked


def fixed_weight_bounds(groups, date_range):
    lower, upper = 0.0, 0.0
    for arm in groups:
        selected = arm.selected.to_numpy()
        values = arm.gross_return.to_numpy(dtype=float)
        weights = selected / selected.sum() - 1 / len(arm)
        missing = ~np.isfinite(values)
        finite = values[~missing]
        minimum, maximum = (finite.min(), finite.max()) if finite.size else date_range
        lo = np.where(weights >= 0, minimum, maximum)
        hi = np.where(weights >= 0, maximum, minimum)
        lower += weights @ np.where(missing, lo, values)
        upper += weights @ np.where(missing, hi, values)
    return lower / 5, upper / 5


def measure(rows):
    groups = [group for _, group in rows.groupby("group", sort=True)]
    if len(groups) != 5:
        raise ValueError("measurement requires all five preassigned groups")
    values = rows.gross_return
    selected = rows.loc[rows.selected, "gross_return"]
    means = pd.DataFrame({
        "baseline": [group.gross_return.mean() for group in groups],
        "selected": [group.loc[group.selected, "gross_return"].mean() for group in groups],
    })
    date_range = values.min(), values.max()
    lower, upper = fixed_weight_bounds(groups, date_range)
    return {
        "baseline_pairs": int(values.notna().sum()), "selected_pairs": int(selected.notna().sum()),
        "baseline_return": means.baseline.mean(skipna=False),
        "selected_return": means.selected.mean(skipna=False),
        "spread": (means.selected - means.baseline).mean(skipna=False),
        "fixed_lower": lower, "fixed_upper": upper,
    }


def summarize(monthly):
    valid = monthly.loc[monthly.spread.notna()]
    annual = valid.groupby(valid.forecast_date.dt.year).spread.agg(["size", "mean"])
    best = int(annual["mean"].idxmax()) if len(annual) else None
    average = valid.spread.mean()
    without_best = valid.loc[valid.forecast_date.dt.year.ne(best), "spread"].mean()
    ratio = {
        arm: int(monthly[f"{arm}_pairs"].sum()) / max(1, int(monthly[f"{arm}_n"].sum()))
        for arm in ("selected", "baseline")
    }
    complete = monthly.loc[monthly.baseline_n.eq(monthly.baseline_pairs)]
    positive = int(annual["mean"].gt(0).sum())
    gates = {
        "at_least_36_periods": len(valid) >= 36,
        "both_arms_95_pct_paired": all(value >= 0.95 for value in ratio.values()),
        "mean_at_least_30_bps": bool(average >= 0.003),
        "at_least_three_positive_years_and_positive_without_best": (
            positive >= 3 and bool(without_best > 0)
        ),
    }
    return {
        "periods": len(valid), "scheduled_periods": len(monthly), "coverage": ratio,
        "mean_spread": average, "positive_years": positive,
        "best_year": best, "without_best_year_mean": without_best,
        "by_year": [
            {"year": int(year), "periods": int(row["size"]), "mean_spread": row["mean"]}
            for year, row in annual.iterrows()
        ],
        "sensitivity": {
            "complete_label_periods": int(complete.spread.notna().sum()),
            "complete_label_mean": complete.spread.mean(),
            "fixed_bounds_periods": int(monthly.fixed_lower.notna().sum()),
            "fixed_lower_mean": monthly.fixed_lower.mean(),
            "fixed_upper_mean": monthly.fixed_upper.mean(),
        },
        "gates": gates, "passed": all(gates.values()),
    }


def run(panel, qlib, status_root, output):
    output = prepare_result_directory(output, experiment=EXPERIMENT, repo_root=ROOT)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    summary, acceptance, calendar, observed = load_accepted_panel(panel, qlib / "calendars/day.txt")
    grid = development_grid(calendar, observed)
    source_manifest = json.loads((qlib / "source-manifest.json").read_text())
    status_path = status_root / "manifests/daily_official_status.json"
    status_manifest = json.loads(status_path.read_text())

    coverage, assignments, symbols, status_symbols = build_assignments(
        panel, qlib, status_root, status_manifest, summary, calendar, grid
    )
    coverage.to_csv(raw / "formation-coverage.csv")
    print(f"Formation coverage written for {len(coverage)} periods before reading labels.", flush=True)

    linked = attach_labels(panel, summary, grid, assignments)
    measured = [{"forecast_date": date, **measure(group)}
                for date, group in linked.groupby("forecast_date", sort=True)]
    estimates = pd.DataFrame(measured, columns=[
        "forecast_date", "baseline_pairs", "selected_pairs", "baseline_return",
        "selected_return", "spread", "fixed_lower", "fixed_upper",
    ]).set_index("forecast_date")
    monthly = coverage.join(estimates).reset_index()
    for column in ["baseline_pairs", "selected_pairs"]:
        monthly[column] = monthly[column].fillna(0).astype(int)
    missing = linked.loc[linked.gross_return.isna()]
    missing_reasons = [{
        "forecast_date": row.forecast_date, "symbol": row.symbol, "group": row.group,
        "selected": row.selected, "label_status": row.label_status,
        "reason_codes": "|".join(row.reason_codes) if isinstance(row.reason_codes, (np.ndarray, list)) else "",
    } for row in missing.itertuples(index=False)]
    pd.DataFrame(missing_reasons, columns=[
        "forecast_date", "symbol", "group", "selected", "label_status", "reason_codes",
    ]).to_csv(raw / "missing-labels.csv", index=False)
    monthly.to_csv(raw / "per-period.csv", index=False)
    result = summarize(monthly)
    result["formation_counts"] = {field: int(monthly[field].sum())
                                  for field in ["candidates", *COVERAGE_STATUSES]}
    result["selected_n"] = int(monthly.selected_n.sum())
    result["baseline_n"] = int(monthly.baseline_n.sum())
    result["selected_pairs"] = int(monthly.selected_pairs.sum())
    result["baseline_pairs"] = int(monthly.baseline_pairs.sum())
    version = source_manifest["release_tag"]
    manifest = public_metadata({
        "schema_version": 1,
        "experiment_id": EXPERIMENT,
        "platform": "local",
        "period": {"start": START.date(), "end": END.date(), "exit_cutoff_timezone": "Asia/Shanghai"},
        "comparison": "five-group equal-weight all positive top-quintile formation winners",
        "costs": "gross economic forward labels; no transaction or account costs",
        "reference": "https://academicweb.nd.edu/~zda/Frog.pdf",
        "source": local_code_source([Path(__file__), HERE / "protocol.md"], repo_root=ROOT),
        "protocol_sha256": sha256_file(HERE / "protocol.md"),
        "inputs": [
            input_summary("qlib-cn-date-aligned-adjusted-prices", {
                "provider": "chenditc/investment_data", "version": version, "symbol_count": symbols,
                "start": grid.formation_start.min().date(), "end": grid.formation_end.max().date(),
                "source_url": f"https://github.com/chenditc/investment_data/releases/tag/{version}",
            }),
            input_summary("daily_official_status", {
                "provider": status_manifest["provider"], "quality_grade": status_manifest["quality_grade"],
                "version": sha256_file(status_path), "symbol_count": status_symbols,
                "start": grid.formation_start.min().date(), "end": grid.formation_end.max().date(),
            }),
            input_summary("accepted-initial-panel-csi800-ordinary-a-context", {
                "version": acceptance["summary_sha256"], "session_count": len(grid),
                "symbol_count": symbols, "row_count": result["formation_counts"]["candidates"],
                "start": grid.index.min().date(), "end": grid.index.max().date(),
            }),
            input_summary("accepted-initial-panel-h20-gross-economic-labels", {
                "version": acceptance["summary_sha256"], "session_count": len(grid), "row_count": len(linked),
                "start": grid.label_start.min().date(), "end": grid.label_end.max().date(),
            }),
        ],
        "metrics": result,
        "artifacts_sha256": {f"raw/{file.name}": sha256_file(file) for file in sorted(raw.glob("*.csv"))},
    }, repo_root=ROOT)
    write_result_manifest(output, manifest, repo_root=ROOT)
    print(json.dumps(manifest["metrics"], ensure_ascii=False, allow_nan=False, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=data_path(
        "quant-research/experiments/factor-research/initial-panel"
    ))
    parser.add_argument("--qlib", type=Path, default=data_path("qlib/cn_data"))
    parser.add_argument("--status-root", type=Path, default=data_path("quant-research"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.panel, args.qlib, args.status_root, args.output)


if __name__ == "__main__":
    main()
