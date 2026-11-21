"""Test the marginal value of 252-session high recency in the 2018–2022 CSI800 grid."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHARED_PATH = HERE.parent / "gradual-winners/run.py"
spec = importlib.util.spec_from_file_location("gradual_winners", SHARED_PATH)
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

from quant_research.data.research_panel import read_qlib_daily  # noqa: E402
from quant_research.data.store import sha256_file  # noqa: E402
from quant_research.paths import data_path  # noqa: E402
from quant_research.result_export import (  # noqa: E402
    input_summary,
    local_code_source,
    prepare_result_directory,
    public_metadata,
    write_result_manifest,
)

EXPERIMENT = "high-recency__csi800-development"
FIELDS = ["close", "volume"]
STATUSES = ["eligible", "missing_qlib", "no_trade_qlib"]
WINDOW = 252
REFERENCES = [
    "https://doi.org/10.1016/j.jbankfin.2013.05.025",
    "https://www.szse.cn/aboutus/research/secuities/documents/P020180328493450018869.pdf",
]


def development_grid(calendar, observed):
    grid = shared.development_grid(calendar, observed)
    locations = calendar.get_indexer(grid.index)
    return grid.assign(formation_start=calendar[locations - WINDOW + 1], formation_end=grid.index)


def formation(close, volume):
    if len(close) != WINDOW or len(volume) != WINDOW:
        raise ValueError("formation requires 252 consecutive trading sessions")
    if not np.isfinite(close).all() or (close <= 0).any() or not np.isfinite(volume).all():
        return "missing_qlib", np.nan, np.nan
    if (volume <= 0).any():
        return "no_trade_qlib", np.nan, np.nan
    highest = close.max()
    age = int(np.argmax(close[::-1]))
    return "eligible", close[-1] / highest, age


def assign_groups(signals):
    ordered = signals.sort_values(["nearness", "symbol"], ascending=[False, True])
    near = ordered.iloc[:(len(ordered) + 4) // 5].reset_index(drop=True)
    near["group"] = 0
    near["selected"] = False
    if len(near) < 5:
        return near.iloc[:0]
    for group, indices in enumerate(np.array_split(near.index.to_numpy(), 5), 1):
        rows = near.loc[indices].sort_values(["age", "symbol"])
        near.loc[indices, "group"] = group
        near.loc[rows.index[:(len(rows) + 4) // 5], "selected"] = True
    return near


def load_candidates(panel, summary, grid):
    contexts = []
    filters = [("forecast_date", "in", grid.index.tolist())]
    for part in summary["partitions"]:
        path = shared.verified_path(panel, part["artifacts"]["context"])
        context = pd.read_parquet(path, columns=shared.CONTEXT_COLUMNS, filters=filters)
        if (not context.symbol.eq(part["symbol"]).all()
                or set(context.forecast_date) != set(grid.index)
                or context.forecast_date.duplicated().any()
                or not context.cohort_eligible.eq(context.historical_member & context.ordinary_a_share).all()):
            raise ValueError("accepted context does not match the requested grid or cohort")
        contexts.append(context.loc[context.cohort_eligible, shared.KEYS])
    candidates = pd.concat(contexts, ignore_index=True)
    if candidates.duplicated(shared.KEYS).any():
        raise ValueError("duplicate observation members")
    return candidates


def build_assignments(candidates, qlib, calendar, grid):
    history = calendar[calendar.slice_indexer(grid.formation_start.min(), grid.index.max())]
    end_points = pd.Series(history.get_indexer(grid.index) + 1, index=grid.index)
    rows = []
    for symbol, members in candidates.groupby("symbol", sort=False):
        try:
            frame = read_qlib_daily(qlib, symbol, calendar).set_index("trade_date")
        except FileNotFoundError:
            frame = pd.DataFrame(columns=FIELDS)
        close, volume = frame.reindex(history)[FIELDS].to_numpy(dtype="float64").T
        for date in members.forecast_date:
            end = end_points.at[date]
            window = slice(end - WINDOW, end)
            rows.append((symbol, date, *formation(close[window], volume[window])))
    signals = pd.DataFrame(rows, columns=[*shared.KEYS, "status", "nearness", "age"])
    counts = (pd.crosstab(signals.forecast_date, signals.status)
              .reindex(index=grid.index, columns=STATUSES, fill_value=0))
    coverage = grid.join(counts).assign(candidates=counts.sum(axis=1))
    assignments = []
    for date in grid.index:
        clean = signals.loc[signals.forecast_date.eq(date) & signals.status.eq("eligible")]
        assigned = assign_groups(clean)
        coverage.loc[date, "baseline_n"] = len(assigned)
        coverage.loc[date, "selected_n"] = int(assigned.selected.sum())
        for arm, group in (("baseline", assigned), ("selected", assigned.loc[assigned.selected])):
            mean = group.groupby("group")[["nearness", "age"]].mean().mean()
            for field in mean.index:
                coverage.loc[date, f"{arm}_{field}"] = mean[field]
        assignments.append(assigned)
    return coverage.astype({"selected_n": int, "baseline_n": int}), pd.concat(assignments)


def measure_periods(coverage, linked):
    measured = [{"forecast_date": date, **shared.measure(group)}
                for date, group in linked.groupby("forecast_date", sort=True)]
    estimates = pd.DataFrame(measured, columns=[
        "forecast_date", "baseline_pairs", "selected_pairs", "baseline_return",
        "selected_return", "spread", "fixed_lower", "fixed_upper",
    ]).set_index("forecast_date")
    monthly = coverage.join(estimates).reset_index()
    for column in ["baseline_pairs", "selected_pairs"]:
        monthly[column] = monthly[column].fillna(0).astype(int)
    return monthly


def summarize(monthly):
    result = shared.summarize(monthly)
    result["matched_formation_means"] = {
        field: monthly[field].mean()
        for field in ("selected_nearness", "baseline_nearness", "selected_age", "baseline_age")
    }
    result["formation_counts"] = {field: int(monthly[field].sum())
                                  for field in ["candidates", *STATUSES]}
    for arm in ("selected", "baseline"):
        for field in ("n", "pairs"):
            result[f"{arm}_{field}"] = int(monthly[f"{arm}_{field}"].sum())
    non_rebalance = monthly.loc[~monthly.forecast_date.dt.month.isin([6, 12]), "spread"].dropna()
    result["sensitivity"].update(
        excluding_june_december_periods=len(non_rebalance),
        excluding_june_december_mean=non_rebalance.mean(),
    )
    return result


def run(panel, qlib, output):
    output = prepare_result_directory(output, experiment=EXPERIMENT, repo_root=shared.ROOT)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    summary, acceptance, calendar, observed = shared.load_accepted_panel(
        panel, qlib / "calendars/day.txt"
    )
    grid = development_grid(calendar, observed)
    if len(grid) != 60:
        raise ValueError("requires exactly 60 accepted development periods")
    candidates = load_candidates(panel, summary, grid)
    coverage, assignments = build_assignments(candidates, qlib, calendar, grid)
    coverage.to_csv(raw / "formation-coverage.csv")
    print(f"Formation coverage written for {len(coverage)} periods before reading labels.", flush=True)

    linked = shared.attach_labels(panel, summary, grid, assignments)
    monthly = measure_periods(coverage, linked)
    monthly.to_csv(raw / "per-period.csv", index=False)
    missing = linked.loc[linked.gross_return.isna(), [
        "forecast_date", "symbol", "group", "selected", "label_status", "reason_codes",
    ]].copy()
    missing["reason_codes"] = missing.reason_codes.map(
        lambda value: "|".join(value) if isinstance(value, (np.ndarray, list)) else ""
    )
    missing.to_csv(raw / "missing-labels.csv", index=False)
    result = summarize(monthly)
    version = json.loads((qlib / "source-manifest.json").read_text())["release_tag"]
    manifest = public_metadata({
        "schema_version": 1,
        "experiment_id": EXPERIMENT,
        "platform": "local",
        "period": {"start": shared.START.date(), "end": shared.END.date(),
                   "exit_cutoff_timezone": "Asia/Shanghai"},
        "comparison": "five equal-weight nearness groups; all top-quintile near-high stocks",
        "costs": "gross economic forward labels; no transaction or account costs",
        "references": REFERENCES,
        "source": local_code_source([Path(__file__), HERE / "protocol.md", SHARED_PATH],
                                    repo_root=shared.ROOT),
        "protocol_sha256": sha256_file(HERE / "protocol.md"),
        "inputs": [
            input_summary("qlib-cn-date-aligned-adjusted-prices", {
                "provider": "chenditc/investment_data", "version": version,
                "symbol_count": candidates.symbol.nunique(),
                "start": grid.formation_start.min().date(), "end": grid.formation_end.max().date(),
                "source_url": f"https://github.com/chenditc/investment_data/releases/tag/{version}",
            }),
            input_summary("accepted-initial-panel-csi800-ordinary-a-context", {
                "version": acceptance["summary_sha256"], "session_count": len(grid),
                "symbol_count": candidates.symbol.nunique(), "row_count": len(candidates),
                "start": grid.index.min().date(), "end": grid.index.max().date(),
            }),
            input_summary("accepted-initial-panel-h20-gross-economic-labels", {
                "version": acceptance["summary_sha256"], "session_count": len(grid),
                "row_count": len(linked), "start": grid.label_start.min().date(),
                "end": grid.label_end.max().date(),
            }),
        ],
        "metrics": result,
        "artifacts_sha256": {f"raw/{file.name}": sha256_file(file) for file in sorted(raw.glob("*.csv"))},
    }, repo_root=shared.ROOT)
    write_result_manifest(output, manifest, repo_root=shared.ROOT)
    print(json.dumps(manifest["metrics"], ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=data_path(
        "quant-research/experiments/factor-research/initial-panel"
    ))
    parser.add_argument("--qlib", type=Path, default=data_path("qlib/cn_data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.panel, args.qlib, args.output)
