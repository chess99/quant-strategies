"""H1 固定ETF参考；参考持仓独立于主账户，仅用于实际风险下的描述性比较。

读取已验收H2原价与明确公司行动，沿用ETF自然税费和开盘拒单代理。
本模块不采用波动率缩放；主经济门槛仍为20个匹配控制的中位数。
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.result_export import (  # noqa: E402
    input_summary, prepare_result_directory, public_metadata, write_local_result_manifest,
)


_spec = importlib.util.spec_from_file_location("personal_h1_etf_reference_inputs", HERE / "h2_run.py")
H2 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = H2
_spec.loader.exec_module(H2)
PROTOCOL = json.loads((HERE / "h1-protocol.json").read_text())
WEIGHTS = {name: dict(PROTOCOL["controls"]["simple_references"][name]["weights"])
           for name in ("equity_etf", "core_40_40_20")}
START, END = PROTOCOL["period"]["start"], PROTOCOL["period"]["end"]
PARAMETERS = dict(initial_cash=1000000., commission=.0003, min_commission=5., slippage=.001,
                  max_adv=.005, retry_days=2, cash_rate=0., asset_type="etf", cash_dividend_tax=0.)


class ReferenceInputError(ValueError):
    def __init__(self, reason, audit):
        self.audit = audit
        super().__init__(reason)


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(public_metadata(H2.clean_json(value), repo_root=ROOT),
                               ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _calendar(values):
    days = pd.DatetimeIndex(pd.to_datetime(values)).normalize()
    if days.empty or days.isna().any() or days.has_duplicates or not days.is_monotonic_increasing:
        raise ValueError("calendar-must-be-nonempty-unique-and-increasing")
    return days


def monthly_schedule(calendar, weights):
    """完整日历每月首日执行，观察日为前一交易日；目标权重固定且不读取价格。"""
    days = _calendar(calendar)
    if (not weights or any(not np.isfinite(w) or w < 0 for w in weights.values())
            or abs(sum(weights.values()) - .95) > 1e-12):
        raise ValueError("fixed-reference-budget-must-equal-95-percent")
    first = days[~days.to_period("M").duplicated()]
    rows = []
    for day in first[(first >= START) & (first <= END)]:
        position = days.get_loc(day)
        if position == 0:
            raise ValueError("reference-calendar-missing-prior-session")
        rows.append(dict(execution_date=day, scheduled_date=day,
                         observation_date=days[position - 1], weights=dict(weights)))
    return rows


def _returns(series, dates):
    value = pd.Series(series).copy()
    value.index = pd.DatetimeIndex(pd.to_datetime(value.index)).normalize()
    value = pd.to_numeric(value, errors="raise")
    if (not value.index.equals(dates) or value.index.has_duplicates
            or not np.isfinite(value).all() or value.le(-1).any()):
        raise ValueError("reference-and-primary-returns-must-be-aligned-finite-and-above-minus-one")
    return value


def joint_diagnostics(primary_returns, reference_returns):
    """共同水下：两个累计净值同时低于各自此前峰值；深度分别报告，不合成组合。"""
    dates = _calendar(pd.Series(reference_returns).index)
    reference = _returns(reference_returns, dates)
    primary = _returns(primary_returns, dates)
    def drawdown(returns):
        wealth = (1 + returns).cumprod().to_numpy()
        peaks = np.maximum.accumulate(np.r_[1., wealth])[1:]
        return pd.Series(wealth / peaks - 1, index=dates)
    a, b = drawdown(primary), drawdown(reference)
    both = a.lt(0) & b.lt(0)
    groups = both.ne(both.shift()).cumsum()
    return dict(daily_return_correlation=(float(primary.corr(reference))
                    if primary.std(ddof=1) > 0 and reference.std(ddof=1) > 0 else None),
        both_underwater_sessions=int(both.sum()), both_underwater_fraction=float(both.mean()),
        longest_joint_underwater_sessions=int(both.groupby(groups).sum().max()),
        maximum_primary_drawdown_when_both_underwater=float(-a[both].min()) if both.any() else 0.,
        maximum_reference_drawdown_when_both_underwater=float(-b[both].min()) if both.any() else 0.,
        fraction_primary_underwater_also_reference_underwater=float(both.sum() / a.lt(0).sum()) if a.lt(0).any() else None,
        interpretation="each net account below its own running peak; no combined-risk or alpha claim")


def _save_frame(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if path.stat().st_size > 25 * 1024 * 1024:
        with path.open("rb") as source, gzip.open(str(path) + ".gz", "wb") as destination:
            shutil.copyfileobj(source, destination)
        path.unlink()


def _prepare_output(output):
    output = prepare_result_directory(output, experiment="personal-active-quant-h1-references", repo_root=ROOT)
    manifest = output / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("study_id") != "personal-active-quant-h1-references":
            raise ValueError("output-belongs-to-another-study")
        for item in old.get("artifacts", []):
            path = (output / item["path"]).resolve()
            if not path.is_relative_to(output):
                raise ValueError("unsafe-existing-artifact")
            path.unlink(missing_ok=True)
        manifest.unlink()
    if any(p.is_file() and p.name != "failure.json" for p in output.rglob("*")):
        raise ValueError("output-contains-unmanaged-files")
    for directory in sorted((p for p in output.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        directory.rmdir()
    return output


def build_reference_accounts(inputdir, output, primary_returns=None):
    """仅显式调用时执行两个固定参考，全部通过后原子发布。

    primary_returns 为完整H1评价日历上的日净收益，仅用于事后相关与共同水下诊断。
    两个参考都保留equity/trades，core保留完整账本；另存独立原价供账本验证。
    输入失败只留带来源定位的failure，不发布错误净值。
    """
    output = _prepare_output(output)
    try:
        data = H2.load_inputs(inputdir)
        calendar = _calendar(data["calendar"])
        evaluation = calendar[(calendar >= START) & (calendar <= END)]
        if evaluation.empty or evaluation[0] != pd.Timestamp(START) or evaluation[-1] != pd.Timestamp(END):
            raise ValueError("reference-calendar-does-not-cover-frozen-H1-period")
        primary = _returns(primary_returns, evaluation) if primary_returns is not None else None
        symbols = sorted({symbol for weights in WEIGHTS.values() for symbol in weights})
        bars = data["bars"][data["bars"].symbol.isin(symbols) & data["bars"].trade_date.le(END)].copy()
        actions = data["actions"][data["actions"].symbol.isin(symbols) & data["actions"].ex_date.le(END)].copy()
        if set(bars.symbol) != set(symbols):
            raise ValueError("missing-fixed-reference-asset")
        executable = H2.MODEL.conservative_execution_bars(bars, actions)
        summaries, diagnostics, registry = {}, {}, []
        with tempfile.TemporaryDirectory(prefix="h1-reference-", dir=output.parent) as temporary:
            stage = Path(temporary)
            for name, weights in WEIGHTS.items():
                schedule = monthly_schedule(calendar, weights)
                selected = list(weights)
                account = H2.ACCOUNT.run_account(executable[executable.symbol.isin(selected)], evaluation,
                    schedule, actions[actions.symbol.isin(selected)], **PARAMETERS)
                audit = H2.post_trade_audit(account["trades"], bars)
                if not audit.get("valid"):
                    raise ReferenceInputError("reference-post-trade-input-audit-failed", dict(reference_id=name, **audit))
                summary = H2.summarize_account(account)
                summary["stages"] = []
                for start, end in PROTOCOL["diagnostics_not_parameter_selection"]["calendar_stages"]:
                    equity, trades = account["equity"], account["trades"]
                    mask = equity.trade_date.between(start, end)
                    if mask.any():
                        fills = trades[trades.trade_date.between(start, end)] if len(trades) else trades
                        summary["stages"].append(dict(start=start, end=end,
                            **H2.summarize_account(dict(equity=equity[mask], trades=fills))))
                summaries[name] = summary
                if primary is not None:
                    diagnostics[name] = joint_diagnostics(primary, account["equity"].set_index("trade_date").daily_return)
                for label, frame in account.items():
                    if isinstance(frame, pd.DataFrame) and (name == "core_40_40_20" or label in {"equity", "trades"}):
                        _save_frame(stage / "raw" / name / (label + ".csv"), frame)
                _json(stage / "raw" / name / "schedule.json", schedule)
                registry.append(dict(case_id=name, account_id=name, role="reference", status="completed"))
            bars.to_csv(stage / "raw/source-bars.csv.gz", index=False, compression="gzip")
            _save_frame(stage / "raw/source-actions.csv", actions)
            _json(stage / "registry.json", registry)
            _json(stage / "analysis.json", dict(references=summaries, joint_diagnostics=diagnostics))
            _json(stage / "input-audit.json", data["audit"])
            pd.DataFrame([dict(reference_id=name, **{k: v for k, v in summary.items() if k not in {"stages", "yearly_returns"}})
                          for name, summary in summaries.items()]).to_csv(stage / "case-summary.csv", index=False)
            (stage / "report.md").write_text("# H1 固定ETF参考\n\n月首交易日按固定95%预算执行：沪深300 ETF单资产；或股票/国债/黄金40/40/20。\n"
                "账户保留真实风险、现金与ETF自然费用：佣金万三、最低5元、单边滑点千一；主股票账户滑点千二，并有股票交易税与权益税。\n"
                "不作10%波动预算、择时或杠杆。相关及共同水下仅描述同期风险，不能据不同风险参考认定选股alpha；主经济门槛仍为20个匹配控制的中位数。\n")
            artifacts = [{"path": p.relative_to(stage).as_posix()} for p in stage.rglob("*") if p.is_file()]
            metadata = dict(schema_version=1, study_id="personal-active-quant-h1-references", platform="local",
                status="completed-retrospective", period={"start": START, "end": END},
                references={name: dict(weights=weights, account=PARAMETERS) for name, weights in WEIGHTS.items()},
                full_account_ids=["core_40_40_20"], primary_economic_hurdle="matched-control-median-only", artifacts=artifacts,
                protocol_sha256=hashlib.sha256((HERE / "h1-protocol.json").read_bytes()).hexdigest(),
                inputs=[input_summary("reviewed-H2-raw-reference-ETFs", dict(provider="reviewed H2 raw ETF inputs and explicit actions",
                    start=START, end=END, symbols=symbols, rows=len(bars), quality_grade="B market / C open execution proxy"))])
            write_local_result_manifest(stage, metadata, repo_root=ROOT,
                source_paths=[HERE / name for name in ("h1_references.py", "h2_run.py", "h2_research.py", "account.py", "h1-protocol.json", "h2-protocol.json")]
                             + [ROOT / "src/quant_research/backtest.py"])
            (output / "failure.json").unlink(missing_ok=True)
            stage.replace(output)
        return dict(status="completed", references=summaries, joint_diagnostics=diagnostics)
    except (ValueError, OSError, KeyError, TypeError) as error:
        failure = dict(status="blocked", reason=str(error) if isinstance(error, ValueError) else "reference-input-or-output-contract-failed",
                       investment_equity_published=False)
        if getattr(error, "audit", None):
            failure["input_failure_audit"] = error.audit
        failure = public_metadata(H2.clean_json(failure), repo_root=ROOT)
        _json(output / "failure.json", failure)
        return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-equity", type=Path)
    args = parser.parse_args()
    primary = None
    if args.primary_equity:
        frame = pd.read_csv(args.primary_equity, parse_dates=["trade_date"])
        primary = frame.set_index("trade_date").daily_return
    result = build_reference_accounts(args.inputs, args.output, primary)
    print(json.dumps(H2.clean_json(result), ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
