"""Run the 2018–2022 510300 volume-reversal event screen."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.research_panel import read_qlib_daily  # noqa: E402
from quant_research.data.store import sha256_file  # noqa: E402
from quant_research.paths import data_path  # noqa: E402
from quant_research.result_export import (  # noqa: E402
    input_summary,
    local_code_source,
    public_metadata,
    write_result_manifest,
)

START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2022-12-31")
COST = 0.001
FIELDS = ["intraday", "overnight", "gross"]


def classify(index, calendar, start, end):
    index = index.reindex(calendar).copy()
    close = index.close.where(np.isfinite(index.close) & index.close.gt(0))
    amount = index.amount.where(np.isfinite(index.amount) & index.amount.gt(0))
    index["index_return"] = close.pct_change(fill_method=None)
    index["amount_q80"] = amount.shift(1).rolling(60).quantile(0.8)
    index["high_amount"] = amount.gt(index.amount_q80)
    exits = pd.Series(calendar, index=calendar).shift(-2)
    eligible = ((calendar >= start) & (calendar <= end) & exits.le(end)
                & index.index_return.le(-0.01) & amount.notna()
                & index.amount_q80.notna())
    return index.loc[eligible]


def match(observed):
    rows = []
    for year, group in observed.sort_index().groupby(lambda date: date.year):
        controls = group.loc[~group.high_amount, "index_return"]
        for date, event in group[group.high_amount].iterrows():
            gap = (controls - event.index_return).abs()
            similar = gap.index[np.isclose(gap, gap.min(), atol=1e-12, rtol=0)]
            rows.append({"signal_date": date, "year": year,
                         "control_date": similar[0] if len(similar) else pd.NaT})
    return pd.DataFrame(rows, columns=["signal_date", "year", "control_date"])


def price_windows(etf, dividend, calendar):
    etf = etf.reindex(calendar)
    quotes = etf[["open", "close"]].where(np.isfinite(etf[["open", "close"]]))
    quotes = quotes.where(quotes.gt(0))
    entry = quotes.open.shift(-1)
    close = quotes.close.shift(-1)
    exit_open = quotes.open.shift(-2)
    cash = dividend.reindex(calendar, fill_value=0).shift(-2)
    exit_cash = exit_open + cash
    sessions = pd.Series(calendar, index=calendar)
    return pd.DataFrame({
        "entry": sessions.shift(-1), "exit": sessions.shift(-2),
        "entry_open": entry, "entry_close": close, "exit_open": exit_open,
        "dividend_per_share": cash,
        "intraday": close / entry - 1, "overnight": exit_cash / close - 1,
        "gross": exit_cash / entry - 1,
    })


def load_etf(directory, calendar):
    bars = pd.read_csv(directory / "raw-bars.csv", index_col="trade_date",
                       parse_dates=["trade_date"]).loc[START:END]
    if (not bars.index.is_unique or not bars.symbol.eq("SH510300").all()
            or not bars.price_kind.eq("raw-executable").all()):
        raise ValueError("Unexpected ETF bar identity or price basis")
    actions = pd.read_csv(directory / "actions.csv", parse_dates=["action_date", "record_date"])
    actions = actions.loc[actions.action_date.between(START, END)]
    expected_record = pd.Series(calendar, index=calendar).shift(1)
    if (not actions.symbol.eq("SH510300").all()
            or not actions.action_type.eq("cash_dividend").all()
            or not actions.share_multiplier.eq(1).all()
            or not actions.cash_per_share.gt(0).all()
            or not np.isfinite(actions.cash_per_share).all()
            or not actions.record_date.eq(actions.action_date.map(expected_record)).all()):
        raise ValueError("Unsupported ETF entitlement")
    return bars, actions.groupby("action_date").cash_per_share.sum()


def group_metrics(group):
    control_reuse = group.control_date.value_counts()
    gap_bp = group.match_gap_bp
    metrics = {
        "pairs": len(group), "unique_controls": len(control_reuse),
        "extra_control_uses": int(max(0, control_reuse.sum() - len(control_reuse))),
        "max_control_uses": int(control_reuse.max()) if len(control_reuse) else 0,
        "match_gap_bp": {stat: value for stat, value in
                         zip(["mean", "median", "max"], [gap_bp.mean(), gap_bp.median(), gap_bp.max()])},
    }
    for label in ("signal", "control"):
        metrics[label + "_mean_bp"] = {
            field: group[f"{label}_{field}"].mean() * 10000 for field in FIELDS
        }
        metrics[label + "_mean_bp"]["gross_less_10bp"] = (
            metrics[label + "_mean_bp"]["gross"] - COST * 10000
        )
    metrics["increment_mean_bp"] = group.increment.mean() * 10000
    return metrics


def summarize(observed, paired):
    complete = paired.dropna(subset=[f"{side}_{field}" for side in ("signal", "control")
                                     for field in FIELDS])
    annual = {}
    for year in range(START.year, END.year + 1):
        population = observed.loc[observed.index.year == year]
        annual[year] = {
            "signals": int(population.high_amount.sum()),
            "control_candidates": int((~population.high_amount).sum()),
            **group_metrics(complete.loc[complete.year == year]),
        }
    measured = {year: row["increment_mean_bp"] for year, row in annual.items() if row["pairs"]}
    best_year = max(measured, key=measured.get, default=None)
    without_best = complete.loc[complete.year.ne(best_year), "increment"].mean() * 10000
    metrics = group_metrics(complete)
    gates = {
        "at_least_30_complete_signals": len(complete) >= 30,
        "at_least_3_positive_increment_years": sum(value > 0 for value in measured.values()) >= 3,
        "increment_positive_excluding_best_year": bool(without_best > 0),
        "gross_signal_above_10bp": bool(metrics["signal_mean_bp"]["gross"] > COST * 10000),
        "gross_signal_above_control": bool(metrics["increment_mean_bp"] > 0),
    }
    extremes = {}
    for field in ("signal_gross", "control_gross", "increment"):
        ordered = complete.sort_values(field)
        extremes[field] = [
            {"signal_date": row.signal_date.date().isoformat(),
             "control_date": row.control_date.date().isoformat(),
             "value_bp": getattr(row, field) * 10000}
            for row in pd.concat([ordered.head(1), ordered.tail(1)]).itertuples(index=False)
        ]
    return {
        **metrics,
        "classified_signals": int(observed.high_amount.sum()),
        "control_candidates": int((~observed.high_amount).sum()),
        "unmatched_signals": int(paired.control_date.isna().sum()),
        "incomplete_etf_pairs": int(paired.control_date.notna().sum()) - len(complete),
        "dividend_pairs": int(complete[["signal_dividend_per_share", "control_dividend_per_share"]]
                              .gt(0).any(axis=1).sum()),
        "best_increment_year": best_year,
        "increment_without_best_year_bp": without_best,
        "positive_increment_years": int(sum(value > 0 for value in measured.values())),
        "annual": annual,
        "extremes": extremes,
        "gates": gates,
        "advance_to_account_review": all(gates.values()),
    }


def run(qlib, etf_directory, output):
    calendar_path = qlib / "calendars/day.txt"
    full_calendar = pd.DatetimeIndex(pd.to_datetime(calendar_path.read_text().splitlines()))
    if not full_calendar.is_monotonic_increasing or not full_calendar.is_unique:
        raise ValueError("Invalid Qlib calendar")
    period = full_calendar[(full_calendar >= START) & (full_calendar <= END)]
    calendar = full_calendar[full_calendar < START][-60:].append(period)
    index = read_qlib_daily(qlib, "sh000300", full_calendar).set_index("trade_date").reindex(calendar)
    observed = classify(index, calendar, START, END)
    paired = match(observed)
    bars, dividend = load_etf(etf_directory, calendar)
    windows = price_windows(bars, dividend, calendar)
    details = observed[["index_return", "amount", "amount_q80"]].join(windows)
    for side in ("signal", "control"):
        paired = paired.join(details.add_prefix(side + "_"), on=side + "_date")
    paired["match_gap_bp"] = (paired.signal_index_return - paired.control_index_return).abs() * 10000
    paired["increment"] = paired.signal_gross - paired.control_gross
    metrics = summarize(observed, paired)
    metrics["etf_missing_open_or_close_sessions"] = int(
        bars[["open", "close"]].reindex(period).isna().any(axis=1).sum()
    )
    metrics["index_missing_close_or_amount_sessions"] = int(
        index[["close", "amount"]].reindex(period).isna().any(axis=1).sum()
    )

    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    paired_path = raw / "matched-events.csv"
    paired.to_csv(paired_path, index=False)
    release = json.loads((qlib / "source-manifest.json").read_text())["release_tag"]
    inputs = [
        input_summary("qlib-sh000300-close-amount", {
            "provider": "chenditc/investment_data", "version": release, "symbol_count": 1,
            "session_count": len(calendar), "start": calendar[0].date(), "end": calendar[-1].date(),
            "source_url": f"https://github.com/chenditc/investment_data/releases/tag/{release}",
        }),
        input_summary("h2-sh510300-unadjusted-bars", {
            "provider": "Sina", "version": sha256_file(etf_directory / "raw-bars.csv"),
            "symbol_count": 1, "row_count": len(bars), "start": bars.index.min().date(),
            "end": bars.index.max().date(),
        }),
        input_summary("h2-sh510300-reviewed-cash-actions", {
            "provider": "Eastmoney", "version": sha256_file(etf_directory / "actions.csv"),
            "symbol_count": 1, "row_count": len(dividend), "start": START.date(), "end": END.date(),
        }),
    ]
    manifest = {
        "schema_version": 1,
        "experiment_id": "csi300-volume-reversal-etf-development-v1",
        "platform": "local",
        "period": {"start": START.date().isoformat(), "end": END.date().isoformat()},
        "source": local_code_source([Path(__file__), HERE / "protocol.md"], repo_root=ROOT),
        "inputs": inputs,
        "reference": "https://doi.org/10.1016/j.econmod.2026.107783",
        "transaction_cost_bp": COST * 10000,
        "metrics": public_metadata(metrics, repo_root=ROOT),
        "artifacts_sha256": {"raw/matched-events.csv": sha256_file(paired_path)},
    }
    write_result_manifest(output, manifest, repo_root=ROOT)
    print(json.dumps(manifest["metrics"], indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib", type=Path, default=data_path("qlib/cn_data"))
    parser.add_argument("--etf", type=Path, default=data_path(
        "quant-research/experiments/personal-active-quant/inputs/h2/SH510300"
    ))
    parser.add_argument("--output", type=Path, default=data_path(
        "quant-research/experiments/personal-active-quant/volume-reversal"
    ))
    args = parser.parse_args()
    run(args.qlib, args.etf, args.output)
