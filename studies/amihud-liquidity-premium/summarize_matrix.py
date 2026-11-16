"""归档完整注册执行矩阵；源自各自独立账户，不缩放、拼接或挑选相位。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.backtest import performance_metrics
from quant_research.result_export import public_metadata, write_result_manifest, write_local_result_manifest


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTROLS = _load("amihud_matrix_reporting", HERE / "summarize_controls.py")
RISK = _load("amihud_matrix_risk", HERE / "risk_diagnostics.py")
STAGES = {"main-cost-phases", "execution-sensitivity", "capacity"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(public_metadata(value, repo_root=ROOT), ensure_ascii=False,
        indent=2, allow_nan=False) + "\n")


def require_complete(cases, root, stages):
    """只接受完整注册组，参数须与实际运行清单逐项一致。"""
    output = {}
    for case in cases:
        if case["stage"] not in stages:
            continue
        folder = Path(root) / case["id"]
        path = folder / "manifest.json"
        if not path.exists() or json.loads(path.read_text()).get("status") != "passed-private-account":
            raise ValueError("incomplete registered stage: " + case["id"])
        document = json.loads(path.read_text())
        identity = {field: document.get(field, 0 if field == "execution_delay_sessions" else None)
                    for field in ("variant", "phase", "execution_delay_sessions")}
        expected = {field: case[field] for field in identity}
        parameters = document["parameters"]
        wanted = dict(initial_cash=case["initial_cash"], slippage=case["slippage_bps"] / 10000.,
            max_adv=case["max_adv"], cash_dividend_tax=case["cash_dividend_tax"], stock_bonus_tax=case["stock_bonus_tax"])
        if identity != expected or any(parameters.get(key) != value for key, value in wanted.items()):
            raise ValueError("registered identity mismatch: " + case["id"])
        validation = folder / "validation.json"
        if not validation.exists():
            raise ValueError("missing independent full ledger validation: " + case["id"])
        audit = json.loads(validation.read_text())
        if audit.get("all_passed") is not True or audit.get("scope") != "full-ledger":
            raise ValueError("failed independent full ledger validation: " + case["id"])
        output[case["id"]] = (case, folder, document)
    return output


def verify_metrics(equity, trades, expected):
    metrics = performance_metrics(equity, trades, trading_days=250)
    for key in ("annualized_return", "maximum_drawdown", "sharpe", "total_return", "annualized_volatility",
                "turnover", "longest_underwater_trading_days", "average_cash_ratio", "maximum_cash_ratio"):
        if not np.isclose(metrics[key], expected[key], rtol=1e-9, atol=1e-11):
            raise ValueError("wealth metric mismatch: " + key)
    if metrics["yearly_returns"].keys() != expected["yearly_returns"].keys() or any(
        not np.isclose(value, expected["yearly_returns"][key], rtol=1e-9, atol=1e-11)
        for key, value in metrics["yearly_returns"].items()):
        raise ValueError("wealth metric mismatch: yearly_returns")
    return metrics


def phase_distribution(frame):
    rows = []
    for (variant, slip), part in frame.groupby(["variant", "slippage_bps"]):
        if len(part) != 6 or sorted(part.phase) != [0, 5, 10, 15, 20, 25]:
            raise ValueError("phase distribution requires all six registered phases")
        row = dict(variant=variant, slippage_bps=int(slip), count=len(part))
        for field in ("annualized_return", "maximum_drawdown", "sharpe", "average_cash_ratio"):
            row.update({field + "_" + name: float(getattr(part[field], name)())
                        for name in ("min", "median", "max")})
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(cases, root):
    rows = []
    for case in cases:
        if case["stage"] == "existing-zero-tax-reference":
            rows.append(dict(case_id=case["id"], stage=case["stage"], status="existing-verified-reference",
                source="studies/amihud-liquidity-premium/results/2026-11-16__strict-phase0-account"))
            continue
        folder = Path(root) / case["id"]
        path = folder / "manifest.json"
        if not path.exists():
            path = folder / "failure.json"
        doc = json.loads(path.read_text()) if path.exists() else dict(status="not-run")
        rows.append(dict(case_id=case["id"], stage=case["stage"], status=doc["status"],
            reason=doc.get("reason"), blocking_event_keys="|".join(doc.get("blocking_event_keys", []))))
    return pd.DataFrame(rows)


def archive(root, output, stages):
    protocol_path = HERE / "strict-matrix-protocol.json"
    protocol = json.loads(protocol_path.read_text())
    complete = require_complete(protocol["cases"], root, stages)
    output.mkdir(parents=True, exist_ok=True)
    summaries, yearly, risks, stale_daily, pressure = [], [], [], [], []
    hashes, sources, inputs = {}, {}, []
    for case_id, (case, folder, document) in complete.items():
        target = output / case_id
        (target / "raw").mkdir(parents=True, exist_ok=True)
        case_hashes = {}
        for path in sorted((folder / "raw").iterdir()):
            if not path.is_file() or path.stat().st_size > 25 * 1024 * 1024:
                raise ValueError("raw artifact must be a file no larger than 25MB")
            destination = target / "raw" / path.name
            shutil.copyfile(path, destination)
            case_hashes["raw/" + path.name] = sha256(destination)
            if case_hashes["raw/" + path.name] != sha256(path):
                raise ValueError("raw copy fingerprint mismatch")
        for filename in ("validation.json", "execution-audit.json"):
            shutil.copyfile(folder / filename, target / filename)
        # 保留实际运行source/input audit；不以当前源码hash覆写早先运行的声明。
        write_result_manifest(target, dict(document, archived_raw_sha256=case_hashes), repo_root=ROOT)
        hashes[case_id] = case_hashes
        sources[case_id] = {key: document[key] for key in ("execution_source_sha256", "execution_input_audit",
            "execution_environment") if key in document}
        for summary in document.get("inputs", []):
            if summary not in inputs:
                inputs.append(summary)
        equity = pd.read_csv(target / "raw/equity.csv.gz", parse_dates=["trade_date"])
        trades = pd.read_csv(target / "raw/trades.csv.gz", parse_dates=["trade_date"])
        holdings = pd.read_csv(target / "raw/holdings.csv.gz", parse_dates=["trade_date"])
        verify_metrics(equity, trades, document["metrics"])
        parts = CONTROLS.account_summary(case_id, document, equity, trades)
        for row in parts:
            row.update({key: case[key] for key in ("stage", "variant", "phase", "slippage_bps", "initial_cash",
                                                  "cash_dividend_tax", "execution_delay_sessions", "max_adv")})
            if row["period"] == "full":
                initial = equity.total_value.iloc[0] / (1. + equity.daily_return.iloc[0])
                years = (equity.trade_date.iloc[-1] - equity.trade_date.iloc[0]).days / 365.25
                row["calendar_cagr"] = (equity.total_value.iloc[-1] / initial) ** (1. / years) - 1.
                row["ending_nav_cny"] = float(equity.total_value.iloc[-1])
        summaries.extend(parts)
        yearly.extend(dict(case_id=case_id, year=int(year), net_return=float(value))
            for year, value in document["metrics"]["yearly_returns"].items())
        daily, risk, _, snapshots = RISK.diagnose_case(case_id, equity, holdings)
        stale_daily.append(daily); risks.append(risk); pressure.append(snapshots)
    frame = pd.DataFrame(summaries)
    main = frame[frame.stage.eq("main-cost-phases") & frame.period.eq("full")]
    distributions = phase_distribution(main)
    files = {"account-summary.csv": frame, "yearly-returns.csv": pd.DataFrame(yearly),
        "phase-distributions.csv": distributions, "all-50-case-coverage.csv": coverage(protocol["cases"], root),
        "stale-quote-and-cash-diagnostics.csv": pd.DataFrame(risks),
        "stale-exposure-daily.csv.gz": pd.concat(stale_daily, ignore_index=True),
        "stale-snapshot-pressure.csv": pd.concat(pressure, ignore_index=True)}
    for filename, value in files.items():
        value.to_csv(output / filename, index=False)
    write_json(output / "execution-provenance.json", sources)
    write_json(output / "raw-sha256.json", hashes)
    write_json(output / "validation.json", dict(all_passed=True, registered_accounts_archived=len(complete),
        archived_stages=sorted(stages), original_independent_full_ledger_validations_all_passed=True,
        archive_recomputed_wealth_metrics_all_passed=True, archived_raw_sha256_matches_original=True,
        all_registered_phases_published=True, independent_raw_price_replay_rerun_at_archive=False,
        stale_mark_source_verification="original validator limitations preserved in each account",
        single_snapshot_pressure_changes_wealth=False))
    write_local_result_manifest(output, dict(schema_version=1, study_id="amihud-strict-execution-matrix",
        platform="local-python", archived_at="2026-11-16", status="registered-historical-execution-research",
        capital_approved=False, period=protocol["period"], inputs=inputs,
        registered_stages=sorted(stages), independent_accounts=len(complete),
        protocol_sha256=sha256(protocol_path), metrics="account-summary.csv", report="report.md",
        provenance="execution-provenance.json", raw_hashes="raw-sha256.json",
        earlier_runtime_source_declaration="studies/amihud-liquidity-premium/strict-controlled-run-source-declaration.json"),
        source_paths=[Path(__file__), HERE / "summarize_controls.py", HERE / "risk_diagnostics.py", protocol_path,
                      HERE / "run_matrix.py", HERE / "run_strict_cases.py"], repo_root=ROOT)
    report(output, frame, distributions, pd.DataFrame(risks), stages)
    return frame


def report(output, frame, distributions, risks, stages):
    lines = ["# Amihud原规则：注册执行矩阵", "", "原规则冻结，2015-01-05—2026-10-23；主矩阵为100万元、两版本、六相位及三档每边滑点。所有财富由各自账户、整数股、滞后成交量容量和原停买规则产生。", "",
        "年化与Sharpe统一250交易日，无风险利率0；年度尾段2026年仅至10月23日。双边换手为交易总额/平均NAV/年。相位为同一市场历史的执行路径敏感性，不能当独立样本或挑选最好值。", "",
        "|版本|每边滑点|六相位年化：最低/中位/最高|回撤：最低/中位/最高|Sharpe：最低/中位/最高|", "|---|---:|---:|---:|---:|"]
    for row in distributions.itertuples():
        lines.append(f"|{row.variant}|{row.slippage_bps}bp|{row.annualized_return_min:.2%} / {row.annualized_return_median:.2%} / {row.annualized_return_max:.2%}|{row.maximum_drawdown_min:.2%} / {row.maximum_drawdown_median:.2%} / {row.maximum_drawdown_max:.2%}|{row.sharpe_min:.3f} / {row.sharpe_median:.3f} / {row.sharpe_max:.3f}|")
    for stage, title in (("execution-sensitivity", "执行压力"), ("capacity", "独立资金容量")):
        lines.extend(["", "## " + title, ""])
        if stage not in stages:
            lines.append("该注册阶段未完成；不发布通过子集或推算账户收益。")
            continue
        lines.extend(["|版本|初始资金|延迟交易日|参与率|年化|回撤|Sharpe|双边年换手|最长水下交易日|平均现金|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in frame[frame.stage.eq(stage) & frame.period.eq("full")].itertuples():
            lines.append(f"|{row.variant}|{row.initial_cash/10000:g}万|{row.execution_delay_sessions}|{row.max_adv:.1%}|{row.annualized_return:.2%}|{row.maximum_drawdown:.2%}|{row.sharpe:.3f}|{row.annualized_two_sided_turnover:.2f}|{row.longest_underwater_trading_days}|{row.average_cash_ratio:.2%}|")
    lines.extend(["", "## 解释与验证范围", "", "逐账户全区间、固定阶段、年度、换手及水下期见 account-summary.csv 与 yearly-returns.csv。原2个税0参考仍在 strict-phase0-account，未复制为新增样本；50个注册规格的覆盖逐项列在 all-50-case-coverage.csv。", "",
        "归档前核对注册参数、原独立完整账本验证，逐字节核对原始输出并从归档CSV重算财富指标；归档过程没有再运行原始行情独立验账。较早账户的实际来源和限制保留在各自manifest及原受控运行声明，没有补填当前源码hash。", "",
        "长期停牌可使原规则因旧仓卖不出而停止全组合加仓，现金和旧价会压低表面波动。stale-quote-and-cash-diagnostics.csv 报告实际现金及旧价暴露；stale-snapshot-pressure.csv 为30%/50%单时点旧价折价，未产生可成交退出、现金或新收益曲线。原验证器未独立核源的历史沿用旧价仍属于限制。", "",
        "低触板版的六相位中位表现整体优于基础版，但15bp时最差回撤仍为53.84%，50bp时升至60.68%。延迟交易没有使默认相位完全失效，却可拉长水下期；资金增大后的闲置现金会改变路径与风险，不能只比较年化或按比例放大曲线。", "",
        "本轮资金判断：不采用这两种现行规则直接配置主动实盘资金。原因是成本敏感、调仓路径差异、长期停牌与水下期的组合代价；不以默认相位19%左右的年化代表可获得的稳定能力。Amihud增量线索由匹配控制研究继续评估，本轮不通过重选相位或调整权重补救已见曲线。"])
    (output / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", action="append", choices=sorted(STAGES))
    args = parser.parse_args()
    stages = set(args.stage or STAGES)
    if "main-cost-phases" not in stages or "capacity" in stages and "execution-sensitivity" not in stages:
        raise ValueError("archive stages must preserve the registered preceding-stage gates")
    frame = archive(args.input, args.output, stages)
    print(json.dumps(dict(archived_accounts=int(frame[frame.period.eq("full")].shape[0]),
        stages=sorted(stages), wealth_metrics_recomputed=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
