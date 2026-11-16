"""既有合格账户的旧价风险诊断；30%/50%仅为单时点估值折价。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results/2026-11-16__strict-matched-controls"
BASELINE = HERE / "results/2026-11-16__strict-phase0-account/baseline__cash-tax-20"


def _runs(mask, dates):
    mask = pd.Series(np.asarray(mask, dtype=bool), index=pd.DatetimeIndex(dates))
    groups = mask.ne(mask.shift()).cumsum()
    return [dict(start=part.index[0], end=part.index[-1], sessions=len(part))
        for _, part in mask[mask].groupby(groups[mask])]


def diagnose_case(case_id, equity, holdings):
    equity, holdings = equity.copy(deep=True), holdings.copy(deep=True)
    equity["trade_date"] = pd.to_datetime(equity.trade_date)
    holdings["trade_date"] = pd.to_datetime(holdings.trade_date)
    if (equity.trade_date.duplicated().any() or not equity.trade_date.is_monotonic_increasing
            or equity.empty or not np.isfinite(equity.total_value).all() or equity.total_value.le(0).any()
            or holdings.duplicated(["trade_date", "symbol"]).any()
            or not set(holdings.trade_date).issubset(set(equity.trade_date))
            or holdings.stale_quote.isna().any() or not holdings.stale_quote.isin([True, False]).all()
            or not np.isfinite(holdings.market_value).all() or holdings.market_value.lt(0).any()):
        raise ValueError("invalid or unknown existing account risk inputs")
    stale = holdings[holdings.stale_quote.eq(True)].groupby("trade_date").market_value.sum()
    daily = equity[["trade_date", "total_value", "cash_ratio"]].copy()
    daily.insert(0, "case_id", case_id)
    daily["stale_quote_value"] = daily.trade_date.map(stale).fillna(0.)
    daily["stale_quote_nav_weight"] = daily.stale_quote_value / daily.total_value
    aggregate_runs = _runs(daily.stale_quote_value.gt(0), daily.trade_date)
    position_runs = []
    for symbol, part in holdings.groupby("symbol"):
        values = part.set_index("trade_date").stale_quote.reindex(equity.trade_date, fill_value=False)
        position_runs.extend(dict(symbol=symbol, **run) for run in _runs(values, equity.trade_date))
    longest = max(position_runs, key=lambda row: (row["sessions"], -row["start"].value), default={})
    zero_runs = _runs(equity.daily_return.abs().lt(1e-14), equity.trade_date)
    runs = []
    for run in zero_runs:
        if run["sessions"] < 5:
            continue
        part = daily[daily.trade_date.between(run["start"], run["end"])]
        runs.append(dict(case_id=case_id, **run, average_cash_ratio=float(part.cash_ratio.mean()),
            average_stale_quote_nav_weight=float(part.stale_quote_nav_weight.mean())))
    summary = dict(case_id=case_id, average_cash_ratio=float(daily.cash_ratio.mean()),
        average_stale_quote_nav_weight=float(daily.stale_quote_nav_weight.mean()),
        maximum_stale_quote_nav_weight=float(daily.stale_quote_nav_weight.max()),
        sessions_with_stale_quotes=int(daily.stale_quote_value.gt(0).sum()),
        maximum_zero_daily_return_run_sessions=max([row["sessions"] for row in zero_runs] or [0]),
        maximum_consecutive_any_stale_sessions=max([row["sessions"] for row in aggregate_runs] or [0]),
        maximum_consecutive_stale_position_sessions=longest.get("sessions", 0),
        longest_stale_symbol=longest.get("symbol"), longest_stale_start=longest.get("start"),
        longest_stale_end=longest.get("end"))
    pressure = []
    # 只取既有数据的最坏单时点，不输出逐日压力净值或假设任何清算/现金流。
    for haircut in (.30, .50):
        for criterion, field in (("maximum_nav_fraction", "stale_quote_nav_weight"),
                                 ("maximum_cny_loss", "stale_quote_value")):
            point = daily.loc[daily[field].idxmax()]
            loss = float(point.stale_quote_value * haircut)
            pressure.append(dict(case_id=case_id, haircut=haircut, criterion=criterion,
                trade_date=point.trade_date, marked_nav_cny=float(point.total_value),
                stale_quote_value_cny=float(point.stale_quote_value), nav_loss_cny=loss,
                nav_loss_fraction=float(loss / point.total_value),
                snapshot_stressed_nav_cny=float(point.total_value - loss),
                method="conditional-single-snapshot-markdown-not-cash-exit"))
    return daily, summary, pd.DataFrame(runs), pd.DataFrame(pressure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args()
    paths = {"A": args.baseline, **{f"control-m__seed-{seed}": args.results / f"control-m__seed-{seed}"
                                  for seed in range(10, 15)}}
    daily, summaries, runs, pressure = [], [], [], []
    for case_id, folder in paths.items():
        result = diagnose_case(case_id, pd.read_csv(folder / "raw/equity.csv.gz"),
            pd.read_csv(folder / "raw/holdings.csv.gz"))
        daily.append(result[0]); summaries.append(result[1]); runs.append(result[2]); pressure.append(result[3])
    pd.concat(daily, ignore_index=True).to_csv(args.results / "stale-exposure-daily.csv.gz", index=False)
    pd.DataFrame(summaries).to_csv(args.results / "stale-quote-and-cash-diagnostics.csv", index=False)
    pd.concat(runs, ignore_index=True).to_csv(args.results / "zero-return-runs.csv", index=False)
    pd.concat(pressure, ignore_index=True).to_csv(args.results / "stale-snapshot-pressure.csv", index=False)
    print("diagnosed six existing accounts; no new returns or liquidation cash generated")


if __name__ == "__main__":
    main()
