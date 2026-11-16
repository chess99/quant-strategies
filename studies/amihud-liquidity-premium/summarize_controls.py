"""严格控制账户的全量表现、同步月差块区间与实际持仓暴露。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.backtest import performance_metrics
from quant_research.data.store import ResearchDataStore


STAGES = (("full", "2015-01-05", "2026-10-23"), ("2015-2017", "2015-01-05", "2017-12-31"),
    ("2018-2020", "2018-01-01", "2020-12-31"), ("2021-2023", "2021-01-01", "2023-12-31"),
    ("2024-2026", "2024-01-01", "2026-10-23"))
BASELINE = HERE / "results/2026-11-16__strict-phase0-account/baseline__cash-tax-20"


def registered_groups():
    return {layer: [f"control-{layer.lower()}__seed-{seed}" for seed in (range(10, 15) if layer == "M" else range(3))]
            for layer in "USTFM"}


def publication_groups(statuses):
    rows = {}
    for layer, cases in registered_groups().items():
        missing = [case for case in cases if statuses.get(case) != "passed-private-account"]
        rows[layer] = dict(required_case_ids=cases, required_count=len(cases),
            passed_count=len(cases) - len(missing), missing_case_ids=missing, publishable=not missing)
    return rows


def monthly_returns(equity):
    frame = equity.sort_values("trade_date")
    returns = pd.Series(frame.daily_return.to_numpy(), index=pd.DatetimeIndex(frame.trade_date))
    return (1. + returns).resample("ME").prod() - 1.


def synchronous_block_intervals(differences, *, draws=5000, block=12, seed=20261116):
    """各列共用同一月索引；12月循环块，有限样本95%分位区间。"""
    if differences.empty or differences.isna().any().any() or not np.isfinite(differences.to_numpy()).all():
        raise ValueError("monthly contrasts require complete finite synchronized observations")
    n = len(differences)
    if n < block or draws < 2:
        raise ValueError("monthly block inference requires at least one full block")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    samples = differences.to_numpy()[indices].mean(axis=1) * 12.
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame(dict(contrast=differences.columns,
        annualized_arithmetic_mean_monthly_difference=differences.mean().to_numpy() * 12.,
        lower_95=bounds[0], upper_95=bounds[1], months=n, draws=draws, block_months=block,
        bootstrap_seed=seed))


def contrast_months(months):
    parts = {}
    groups = {}
    if "A" not in months:
        raise ValueError("frozen original account reference is required")
    complete = {layer: set(cases).issubset(months.columns) for layer, cases in registered_groups().items()}
    for upper, lower, label in (("S", "U", "size"), ("T", "S", "cv"), ("F", "T", "amihud-band")):
        if not complete[upper] or not complete[lower]:
            continue
        names = []
        for seed in range(3):
            key = label + "__seed-" + str(seed)
            parts[key] = months[f"control-{upper.lower()}__seed-{seed}"] - months[f"control-{lower.lower()}__seed-{seed}"]
            names.append(key)
        groups[label] = names
    for layer, seeds, label in (("F", range(3), "amihud-ranking"), ("M", range(10, 15), "size-amount-matched")):
        if not complete[layer]:
            continue
        names = []
        for seed in seeds:
            key = label + "__seed-" + str(seed)
            parts[key] = months["A"] - months[f"control-{layer.lower()}__seed-{seed}"]
            names.append(key)
        groups[label] = names
    output = pd.DataFrame(parts)
    for label, names in groups.items():
        output[label + "__seed-mean-diagnostic"] = output[names].mean(axis=1)
    if output.isna().any().any():
        raise ValueError("monthly account coverage differs")
    return output


def account_summary(case_id, manifest, equity, trades):
    output = []
    for period, start, end in STAGES:
        sample = equity[equity.trade_date.between(start, end)].copy()
        tx = trades[trades.trade_date.between(start, end)]
        if sample.empty:
            raise ValueError("missing required fixed stage")
        metrics = performance_metrics(sample, tx, trading_days=250)
        metrics.pop("yearly_returns"); metrics.pop("turnover")
        years = len(sample) / 250.
        metrics["annualized_two_sided_turnover"] = (tx.gross_value.sum() / sample.total_value.mean()) / years
        output.append(dict(case_id=case_id, period=period, **metrics))
    return output


def actual_exposure(holdings, equity_by_case, store):
    """按实际持股市值加权；缺特征保留未知权重，不把未知填0后充作暴露。"""
    manifest = store.read_manifest("price_liquidity_panel")
    joined = []
    for item in manifest["data_files"]:
        panel = pd.read_parquet(store.root / item["path"], columns=["trade_date", "symbol", "cap_lag", "amount_med20", "industry"])
        panel.trade_date = pd.to_datetime(panel.trade_date)
        selected = holdings[holdings.trade_date.dt.year.eq(panel.trade_date.dt.year.iloc[0])]
        if selected.empty:
            continue
        joined.append(selected.merge(panel, on=["trade_date", "symbol"], how="left", validate="many_to_one"))
    frame = pd.concat(joined, ignore_index=True)
    values = pd.concat([equity[["trade_date", "total_value"]].assign(case_id=case)
        for case, equity in equity_by_case.items()], ignore_index=True)
    frame = frame.merge(values, on=["case_id", "trade_date"], validate="many_to_one")
    frame["nav_weight"] = frame.market_value / frame.total_value
    frame["industry"] = frame.industry.astype(object).fillna("UNK")
    for field in ("cap_lag", "amount_med20"):
        good = pd.to_numeric(frame[field], errors="coerce").gt(0) & np.isfinite(pd.to_numeric(frame[field], errors="coerce"))
        frame[field + "_known_weight"] = frame.nav_weight.where(good, 0.)
        frame[field + "_weighted_value"] = (frame.nav_weight * frame[field]).where(good, 0.)
    grouped = frame.groupby(["case_id", "trade_date"], observed=True)
    daily = grouped[["nav_weight", "cap_lag_known_weight", "amount_med20_known_weight",
        "cap_lag_weighted_value", "amount_med20_weighted_value"]].sum().reset_index()
    for field in ("cap_lag", "amount_med20"):
        daily["holding_weighted_" + field] = daily[field + "_weighted_value"] / daily[field + "_known_weight"].replace(0., np.nan)
    # 现金日也进入平均暴露的分母，不能只平均有持仓的日子。
    daily = values.merge(daily, on=["case_id", "trade_date"], how="left", validate="one_to_one")
    daily["nav_weight"] = daily.nav_weight.fillna(0.)
    for field in ("cap_lag", "amount_med20"):
        for suffix in ("_known_weight", "_weighted_value"):
            daily[field + suffix] = daily[field + suffix].fillna(0.)
    industries = frame.groupby(["case_id", "trade_date", "industry"], observed=True).nav_weight.sum().reset_index()
    period_rows = []
    for case, equity in equity_by_case.items():
        for period, start, end in STAGES:
            denominator = int(equity.trade_date.between(start, end).sum())
            part = industries[industries.case_id.eq(case) & industries.trade_date.between(start, end)]
            for industry, total in part.groupby("industry", observed=True).nav_weight.sum().items():
                period_rows.append(dict(case_id=case, period=period, industry=industry,
                    average_nav_weight=float(total / denominator), trading_days=denominator))
    return daily, pd.DataFrame(period_rows)


def exposure_summary(daily):
    rows = []
    for case, sample in daily.groupby("case_id"):
        for period, start, end in STAGES:
            part = sample[sample.trade_date.between(start, end)]
            row = dict(case_id=case, period=period, average_invested_nav_weight=float(part.nav_weight.mean()))
            for field in ("cap_lag", "amount_med20"):
                known = part[field + "_known_weight"].sum()
                row[field + "_capital_weighted"] = float(part[field + "_weighted_value"].sum() / known) if known > 0 else np.nan
                row[field + "_unknown_nav_weight"] = float((part.nav_weight - part[field + "_known_weight"]).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--store", type=Path)
    args = parser.parse_args()
    protocol = json.loads((HERE / "strict-controls-protocol.json").read_text())
    folders = {"A": BASELINE, **{case["id"]: args.controls_root / case["id"] for case in protocol["cases"]}}
    coverage, statuses = [], {}
    for case in protocol["cases"]:
        folder = folders[case["id"]]
        manifest_path, failure_path = folder / "manifest.json", folder / "failure.json"
        document = json.loads(manifest_path.read_text()) if manifest_path.exists() else (
            json.loads(failure_path.read_text()) if failure_path.exists() else dict(status="not-run"))
        status = document.get("status", "unknown")
        if status == "passed-private-account":
            if not (folder / "validation.json").exists() or not json.loads((folder / "validation.json").read_text()).get("all_passed"):
                raise ValueError("passed control is missing independent full-ledger validation")
        statuses[case["id"]] = status
        coverage.append(dict(case_id=case["id"], layer=case["layer"], seed=case["seed"], status=status,
            reason=document.get("reason"), blocking_event_keys="|".join(document.get("blocking_event_keys", []))))
    groups = publication_groups(statuses)
    # 不读取不完整组已通过seed的财富；只发布完整预定组，覆盖清单仍保留17个ID。
    publishable = {"A"} | {case for group in groups.values() if group["publishable"] for case in group["required_case_ids"]}
    equities, held, summary, yearly = {}, [], [], []
    for case, folder in folders.items():
        if case not in publishable:
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        equity = pd.read_csv(folder / "raw/equity.csv.gz", parse_dates=["trade_date"])
        trades = pd.read_csv(folder / "raw/trades.csv.gz", parse_dates=["trade_date"])
        holdings = pd.read_csv(folder / "raw/holdings.csv.gz", parse_dates=["trade_date"])
        equities[case] = equity
        held.append(holdings.assign(case_id=case))
        summary.extend(account_summary(case, manifest, equity, trades))
        yearly.extend(dict(case_id=case, year=str(year), net_return=float((1. + group.daily_return).prod() - 1.))
            for year, group in equity.groupby(equity.trade_date.dt.year))
    months = pd.DataFrame({case: monthly_returns(equity) for case, equity in equities.items()})
    differences = contrast_months(months)
    intervals = synchronous_block_intervals(differences) if not differences.empty else pd.DataFrame()
    daily, industry = actual_exposure(pd.concat(held, ignore_index=True), equities, ResearchDataStore(args.store))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(args.output / "all-case-input-coverage.csv", index=False)
    (args.output / "group-publication-gates.json").write_text(json.dumps(dict(groups=groups,
        rule="only complete predeclared seed groups; missing groups publish input coverage and reasons only",
        partial_seed_averages_published=False), ensure_ascii=False, indent=2) + "\n")
    summary = pd.DataFrame(summary)
    summary["layer"] = summary.case_id.map(lambda case: "A" if case == "A" else case.split("__")[0][-1].upper())
    metrics = [column for column in summary if column not in {"case_id", "period", "layer"}]
    distributions = summary.groupby(["layer", "period"])[metrics].agg(["count", "mean", "median", "min", "max"])
    distributions.columns = [metric + "__" + aggregate for metric, aggregate in distributions.columns]
    for filename, frame in (("account-summary.csv", summary), ("yearly-returns.csv", pd.DataFrame(yearly)),
        ("seed-distributions.csv", distributions.reset_index()), ("actual-exposure-summary.csv", exposure_summary(daily)),
        ("industry-exposure.csv", industry), ("block-intervals.csv", intervals)):
        frame.to_csv(args.output / filename, index=False)
    months.to_csv(args.output / "monthly-account-returns.csv", index_label="month")
    differences.to_csv(args.output / "monthly-paired-differences.csv", index_label="month")
    daily.to_csv(args.output / "actual-exposure-daily.csv.gz", index=False)
    print(json.dumps(dict(status="summarized", independent_controls=17, baseline_references=1,
        published_complete_groups=[layer for layer, group in groups.items() if group["publishable"]],
        synchronized_months=len(months), partial_seed_averages_published=False)))


if __name__ == "__main__":
    main()
