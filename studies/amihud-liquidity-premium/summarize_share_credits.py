"""三个实权账户的四会计场景；只比较登记范围内的预定12例。"""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

import pandas as pd


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("amihud_credit_reporting", HERE / "summarize_matrix.py")
MATRIX = importlib.util.module_from_spec(spec); spec.loader.exec_module(MATRIX)
SCENARIOS = ("floor-reserve20", "floor-reserve0", "ceil-reserve20", "ceil-reserve0")
PREFIX_DATES = {"equity": "trade_date", "cash": "trade_date", "holdings": "trade_date",
    "trades": "trade_date", "orders": "trade_date", "actions": "trade_date", "signals": "trade_date",
    "receivables": "ex_date", "lifecycle": "executed_date", "plans": "execution_date"}


def compare_prefix(primary, other, date_field, credit_date):
    left = primary[primary[date_field].astype(str).lt(credit_date)].reset_index(drop=True)
    right = other[other[date_field].astype(str).lt(credit_date)].reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("account path differs before credit: " + date_field)
    return len(left)


def archive(root, output, matrix_archive):
    review = json.loads((HERE / "compensation-share-credit-review.json").read_text())
    cases = review["affected_registered_case_ids"]
    rows, prefixes, sources = [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    for case_id in cases:
        main = root / case_id
        first = {name: pd.read_csv(main / "raw" / (name + ".csv.gz"), dtype=str, keep_default_na=False)
                 for name in PREFIX_DATES}
        for scenario in SCENARIOS:
            folder = main if scenario == "floor-reserve20" else main / "accounting-scenarios" / scenario
            manifest = json.loads((folder / "manifest.json").read_text())
            validation = json.loads((folder / "validation.json").read_text())
            if manifest.get("status") != "passed-private-account" or validation.get("all_passed") is not True:
                raise ValueError("incomplete predeclared accounting sensitivity")
            if manifest.get("accounting_input_scenario") != scenario:
                raise ValueError("accounting scenario identity mismatch")
            credit = pd.read_csv(folder / "raw/share_credits.csv.gz")
            if len(credit) != 1 or credit.loc[0, "status"] != "credited":
                raise ValueError("expected actual single entitled credit")
            date = str(credit.loc[0, "credit_date"])
            for name, date_field in PREFIX_DATES.items():
                other = pd.read_csv(folder / "raw" / (name + ".csv.gz"), dtype=str, keep_default_na=False)
                count = compare_prefix(first[name], other, date_field, date)
                prefixes.append(dict(case_id=case_id, scenario=scenario, table=name, before_credit=date,
                    compared_rows=count, exact_cells_equal=True))
            equity = pd.read_csv(folder / "raw/equity.csv.gz", parse_dates=["trade_date"])
            trades = pd.read_csv(folder / "raw/trades.csv.gz", parse_dates=["trade_date"])
            MATRIX.verify_metrics(equity, trades, manifest["metrics"])
            row = dict(case_id=case_id, scenario=scenario, slippage_bps=round(manifest["parameters"]["slippage"]*10000),
                **{key: manifest["metrics"][key] for key in ("annualized_return", "maximum_drawdown", "sharpe",
                    "average_cash_ratio", "annualized_turnover", "longest_underwater_trading_days")},
                ending_nav_cny=float(equity.total_value.iloc[-1]))
            row.update(credit.iloc[0][["eligible_shares", "credited_shares", "quantity_rounding", "valuation_price",
                "valuation_price_source", "tax_base_cny", "tax_reserve_cny", "record_date", "credit_date",
                "share_available_date", "nav_receivable_before_credit"]].to_dict())
            rows.append(row)
            sources[case_id + "/" + scenario] = dict(source_sha256=manifest.get("execution_source_sha256"),
                inputs=manifest.get("execution_input_audit"))
            if scenario == "floor-reserve20":
                continue  # 主场景已在完整矩阵中，不重复复制。
            target = output / case_id / scenario; (target / "raw").mkdir(parents=True, exist_ok=True)
            hashes = {}
            for path in sorted((folder / "raw").iterdir()):
                destination = target / "raw" / path.name
                shutil.copyfile(path, destination); hashes["raw/" + path.name] = MATRIX.sha256(destination)
                if hashes["raw/" + path.name] != MATRIX.sha256(path):
                    raise ValueError("accounting raw copy differs")
            for filename in ("validation.json", "execution-audit.json"):
                shutil.copyfile(folder / filename, target / filename)
            MATRIX.write_result_manifest(target, dict(manifest, archived_raw_sha256=hashes), repo_root=MATRIX.ROOT)
    frame = pd.DataFrame(rows)
    for case_id, part in frame.groupby("case_id"):
        main = part[part.scenario.eq("floor-reserve20")].iloc[0]
        frame.loc[part.index, "cagr_difference_from_primary"] = part.annualized_return - main.annualized_return
        frame.loc[part.index, "ending_nav_difference_from_primary_cny"] = part.ending_nav_cny - main.ending_nav_cny
    frame.to_csv(output / "accounting-sensitivity.csv", index=False)
    pd.DataFrame(prefixes).to_csv(output / "precredit-exact-comparison.csv", index=False)
    MATRIX.write_json(output / "execution-provenance.json", sources)
    MATRIX.write_json(output / "validation.json", dict(all_passed=True, independent_accounts=12,
        archived_sensitivity_accounts=9, primary_accounts_duplicated=False, precredit_table_comparisons=len(prefixes),
        precredit_exact_equal=True, archived_metrics_recomputed=True,
        original_full_account_validations_all_passed=True, posterior_account_bounds_claimed=False))
    MATRIX.write_local_result_manifest(output, dict(schema_version=1, study_id="amihud-compensation-accounting-sensitivity",
        platform="local-python", archived_at="2026-11-16", status="predeclared-accounting-sensitivity",
        capital_approved=False, period=dict(start="2015-01-05", end="2026-10-23"),
        affected_case_ids=cases, accounting_scenarios=list(SCENARIOS), independent_accounts=12,
        primary_accounts_reference=matrix_archive.relative_to(MATRIX.ROOT).as_posix(), report="report.md"),
        source_paths=[Path(__file__), HERE / "summarize_matrix.py", HERE / "share_credit_contract.py",
                      HERE / "project_compensation.py", HERE / "compensation-share-credit-review.json"], repo_root=MATRIX.ROOT)
    lines = ["# 600785非稀释股份信用：预定会计敏感性", "",
        "baseline相位10在三档费用下，各自运行取整floor/ceil与税预留20%/0%四会计场景，共12个独立账户。主规则固定floor及20%预留；另外9例只检查未知碎股和税款的影响，不选取收益最好者。", "",
        "|每边滑点|会计场景|登记股数|到账股数|预留税元|年化|回撤|Sharpe|终值相对主场景差额元|", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in frame.itertuples():
        lines.append(f"|{row.slippage_bps}bp|{row.scenario}|{row.eligible_shares}|{row.credited_shares}|{row.tax_reserve_cny:.3f}|{row.annualized_return:.4%}|{row.maximum_drawdown:.4%}|{row.sharpe:.4f}|{row.ending_nav_difference_from_primary_cny:.2f}|")
    lines.extend(["", "2017-02-23只登记资格，2017-11-08才按公告到账确认股份、2017-11-09可卖。12例的到账前财富、交易、现金、持仓、普通行动和信号等10张表逐单元格完全一致，未提前记NAV应收或改变交易。", "",
        "floor/ceil是未取得完整股东名册排序结果时的两个取整会计场景：15/30bp到账8或9股，50bp到账7或8股。20%按到账交易前开盘标记预留税属于模型压力，公告没有确定实际个人税款。税率和碎股改变可通过后续整数股、预算和现金路径影响终值，这些账户不是收益上下界。", "",
        "三主场景完整原始账户见主矩阵；本目录仅复制另外9个敏感性账户。各自原独立账本验算保留，归档再次核对原始输出、到账前精确相等性并重算财富指标，未重做原始行情独立验账。"])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix-archive", type=Path, required=True)
    args = parser.parse_args()
    print("archived", len(archive(args.input, args.output, args.matrix_archive.resolve())), "independent accounting cases")


if __name__ == "__main__":
    main()
