"""Amihud 策略族的离线信号与参考证据实验。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent
FAMILY = ROOT / "strategies/joinquant/amihud-liquidity-premium"
VARIANTS = ["baseline", "low_touch", "momentum_filter", "industry_cap", "liquidity_tilt"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(name):
    return FAMILY / "baseline.py" if name == "baseline" else FAMILY / "variants" / f"{name}.py"


def load_models():
    models = {}
    previous = sys.modules.get("jqdata")
    sys.modules["jqdata"] = types.ModuleType("jqdata")
    try:
        for name in VARIANTS:
            spec = importlib.util.spec_from_file_location(
                f"amihud_research_{name}", source_path(name)
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            models[name] = module
    finally:
        if previous is None:
            sys.modules.pop("jqdata", None)
        else:
            sys.modules["jqdata"] = previous
    return models


def read_reference_exports():
    directory = STUDY / "references/alpha-forge"
    provenance = json.loads((directory / "provenance.json").read_text())
    result = {}
    for asset in provenance["assets"]:
        path = directory / asset["local_file"]
        if sha256(path) != asset["sha256"]:
            raise ValueError(f"参考资产哈希不符: {path}")
        if asset["kind"] != "external_platform_export":
            continue
        frame = pd.read_csv(path, encoding="gb18030")
        dates = pd.to_datetime(frame["时间"]).dt.normalize()
        if dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError("参考净值日期重复或未排序")
        nav = pd.Series(1 + frame["策略收益"].to_numpy() / 100, index=dates)
        benchmark = pd.Series(1 + frame["基准收益"].to_numpy() / 100, index=dates)
        result[path.name.split("-")[0]] = (nav, benchmark)
    return result


def nav_metrics(nav, anchor_date="2020-12-31"):
    anchor = pd.Timestamp(anchor_date)
    if nav.empty or nav.index[0] <= anchor or (nav <= 0).any():
        raise ValueError("净值或初始锚点无效")
    extended = pd.concat([pd.Series([1.0], index=[anchor]), nav])
    drawdown = 1 - extended / extended.cummax()
    trough = drawdown.idxmax()
    peak = extended.loc[:trough].idxmax()
    recovery = extended.loc[trough:]
    recovery = recovery[recovery >= extended.loc[peak]]
    monthly = extended.resample("ME").last().pct_change().dropna()
    elapsed = (nav.index[-1] - anchor).days
    yearly = {}
    prior = 1.0
    for year, group in nav.groupby(nav.index.year):
        yearly[str(year)] = float(group.iloc[-1] / prior - 1)
        prior = float(group.iloc[-1])
    return {
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "observations": len(nav),
        "cumulative_return": float(nav.iloc[-1] - 1),
        "calendar_cagr": float(nav.iloc[-1] ** (365.25 / elapsed) - 1),
        "maximum_drawdown": float(drawdown.max()),
        "drawdown_peak": str(peak.date()),
        "drawdown_trough": str(trough.date()),
        "first_recovery": None if recovery.empty else str(recovery.index[0].date()),
        "peak_to_recovery_calendar_days": None
        if recovery.empty
        else (recovery.index[0] - peak).days,
        "worst_month": str(monthly.idxmin().date()),
        "worst_month_return": float(monthly.min()),
        "yearly": yearly,
    }


def reference_experiment():
    exports = read_reference_exports()
    metrics = {name: nav_metrics(nav) for name, (nav, _) in exports.items()}
    aligned = pd.concat(
        {name: nav.pct_change() for name, (nav, _) in exports.items()}, axis=1
    ).dropna()
    excess = pd.concat(
        {
            name: nav.pct_change() - benchmark.pct_change()
            for name, (nav, benchmark) in exports.items()
        },
        axis=1,
    ).dropna()
    return {
        "evidence_kind": "external_reference_recalculation_not_own_backtest",
        "metrics": metrics,
        "daily_return_correlation": float(aligned["s5"].corr(aligned["v3"])),
        "daily_excess_correlation": float(excess["s5"].corr(excess["v3"])),
        "precision_note": "源CSV累计收益舍入至0.01%；未据此声称还原平台未舍入Sharpe或费用",
    }


def synthetic_frame(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "code": [f"{600000 + i:06d}.XSHG" for i in range(n)],
            "eligible": True,
            "tradable": True,
            "cap_lag": np.arange(n) + 1000.0,
            "amihud": rng.lognormal(-22, 1, n),
            "turn_cv": rng.uniform(0.1, 1, n),
            "limit_freq": 0.0,
            "ovm": rng.normal(0, 0.01, n),
            "irm": rng.normal(0, 0.1, n),
            "industry": [f"I{i % 12}" for i in range(n)],
            "close": 10.0,
            "amount_med20": 100_000_000.0,
        }
    )


def constraint_experiment(models):
    cases = []
    for name, model in models.items():
        frame = synthetic_frame()
        plan = model.build_plan(frame, 1_000_000.0)
        if model.USE_INDUSTRY_CAP:
            industries = [plan["features"][c]["industry"] for c in plan["names"]]
            assert max(industries.count(industry) for industry in set(industries)) <= 2
            for industry in set(industries):
                assert (
                    sum(
                        w
                        for c, w in plan["weights"].items()
                        if plan["features"][c]["industry"] == industry
                    )
                    <= 0.2 + 1e-12
                )
        tampered = frame.assign(forward_open_return_30=1_000_000.0)
        assert model.build_plan(tampered, 1_000_000.0)["names"] == plan["names"]
        for capital in (200_000, 1_000_000, 2_000_000, 10_000_000):
            features = {
                str(i): {"industry": "I1" if i < 2 else "I2", "amount_med20": 20_000_000.0}
                for i in range(4)
            }
            weights = model.allocation_weights(list(features), features, float(capital))
            sector = max(
                sum(w for c, w in weights.items() if features[c]["industry"] == industry)
                for industry in ("I1", "I2")
            )
            assert sum(weights.values()) <= 0.4 + 1e-12
            assert max(weights.values()) * capital * model.INVESTED <= 200_000 + 1e-6
            if model.USE_INDUSTRY_CAP:
                assert sector <= 0.2 + 1e-12
            cases.append(
                {
                    "variant": name,
                    "capital_rmb": capital,
                    "sparse_target_exposure": sum(weights.values()) * model.INVESTED,
                    "maximum_sector_target_exposure": sector * model.INVESTED,
                    "selected_in_synthetic_full_cross_section": len(plan["names"]),
                }
            )
    return {
        "evidence_kind": "synthetic_constraint_experiment_not_market_performance",
        "cases": cases,
    }


def matched_controls(frame, names, observation, seed):
    """同日同规模带，按规模/流动性分位邻近匹配；完全不读取收益标签。"""
    cap = pd.to_numeric(frame.cap_lag, errors="coerce")
    eligible = frame.eligible & frame.tradable & cap.gt(0) & frame.amount_med20.gt(0)
    cap_pct = cap.loc[frame.eligible & cap.gt(0)].rank(pct=True)
    pool = frame.loc[eligible & cap_pct.reindex(frame.index).between(0.1, 0.4)].copy()
    pool = pool.sort_values("code").set_index("code")
    pool["_cap_rank"] = pool.cap_lag.rank(pct=True, method="average")
    pool["_amount_rank"] = pool.amount_med20.rank(pct=True, method="average")
    chosen = []
    for target in names:
        if target not in pool.index:
            raise ValueError("目标不在匹配对照母集")
        available = pool.drop(index=list(set(names + chosen)), errors="ignore")
        if available.empty:
            raise ValueError("匹配对照候选不足")
        distance = (available["_cap_rank"] - pool.loc[target, "_cap_rank"]) ** 2 + (
            available["_amount_rank"] - pool.loc[target, "_amount_rank"]
        ) ** 2
        nearby = distance.sort_values(kind="mergesort").head(20).index
        ranked = sorted(
            nearby,
            key=lambda c: hashlib.sha256(f"{seed}|{observation}|{target}|{c}".encode()).hexdigest(),
        )
        chosen.append(ranked[0])
    return dict(zip(names, chosen))


def panel_experiment(frame, calendar, asof, models):
    protocol = json.loads((STUDY / "protocol.json").read_text())
    required = set(protocol["feature_contract"]["required"]) | {
        "observation_date",
        "feature_available_on",
        "cap_observation_date",
        "forward_open_return_30",
        "label_end_date",
    }
    if required.difference(frame.columns):
        raise ValueError(f"特征面板缺少字段: {sorted(required.difference(frame.columns))}")
    if frame.empty:
        raise ValueError("特征面板为空")
    data = frame.copy()
    for column in (
        "observation_date",
        "feature_available_on",
        "cap_observation_date",
        "label_end_date",
    ):
        data[column] = pd.to_datetime(data[column], errors="raise")
        if data[column].isna().any():
            raise ValueError("特征时间戳缺失")
    data["observation_date"] = data.observation_date.dt.normalize()
    if data.duplicated(["observation_date", "code"]).any():
        raise ValueError("面板日期/证券重复")
    for column in ("eligible", "tradable"):
        if not pd.api.types.is_bool_dtype(data[column]) or data[column].isna().any():
            raise ValueError(f"{column} 必须为无缺失布尔值")
    if (
        data.feature_available_on
        >= data.observation_date.dt.normalize() + pd.Timedelta(hours=15, microseconds=1)
    ).any():
        raise ValueError("特征可见时间晚于观察日收盘")
    if (data.cap_observation_date.dt.normalize() >= data.observation_date.dt.normalize()).any():
        raise ValueError("市值未滞后一交易日")
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("交易日历重复或未排序")
    observed = pd.DatetimeIndex(data.observation_date.unique()).normalize().sort_values()
    expected = calendar[(calendar >= observed[0]) & (calendar <= observed[-1])]
    if not observed.equals(expected):
        raise ValueError("特征面板未完整覆盖声明的交易日历")
    asof = pd.Timestamp(asof).normalize()
    rows = []
    skipped = 0
    for day in expected[::30]:
        cross = data.loc[data.observation_date.eq(day)].copy()
        ends = cross.label_end_date.dt.normalize().unique()
        if len(ends) != 1 or ends[0] <= day:
            raise ValueError("同一截面标签终点不一致或未晚于观察日")
        if day > asof or ends[0] > asof:
            skipped += 1
            continue
        position = calendar.get_loc(day)
        if (
            position == 0
            or not cross.cap_observation_date.dt.normalize().eq(calendar[position - 1]).all()
        ):
            raise ValueError("市值必须来自观察日前一个交易日")
        if position + 31 >= len(calendar) or ends[0] != calendar[position + 31]:
            raise ValueError("标签终点与30日开盘持有区间不符")
        # 在统一评价日成熟后要求完整标签，避免按未来数据缺失挑选股票。
        labels = pd.to_numeric(cross.forward_open_return_30, errors="coerce")
        if not np.isfinite(labels).all() or (labels < -1).any():
            raise ValueError("成熟截面收益标签缺失或无效，不能据此删除证券")
        returns = pd.Series(labels.values, index=cross.code)
        for name, model in models.items():
            plan = model.build_plan(cross, 1_000_000.0)
            names, weights = plan["names"], plan["weights"]
            if not names:
                rows.append(
                    {
                        "observation_date": str(day.date()),
                        "variant": name,
                        "names": 0,
                        "signal_sleeve_return": 0.0,
                        "matched_control_return_mean": 0.0,
                        "matched_excess": 0.0,
                        "target_exposure": 0.0,
                    }
                )
                continue
            value = sum(model.INVESTED * weights[c] * returns[c] for c in names)
            controls = []
            for seed in range(20):
                matched = matched_controls(cross, names, str(day.date()), seed)
                controls.append(
                    sum(model.INVESTED * weights[c] * returns[matched[c]] for c in names)
                )
            rows.append(
                {
                    "observation_date": str(day.date()),
                    "variant": name,
                    "names": len(names),
                    "signal_sleeve_return": float(value),
                    "matched_control_return_mean": float(np.mean(controls)),
                    "matched_excess": float(value - np.mean(controls)),
                    "target_exposure": float(sum(weights.values()) * model.INVESTED),
                }
            )
    return {
        "evidence_kind": "signal_panel_not_executed_account_backtest",
        "evaluation_asof": str(asof.date()),
        "unmatured_cross_sections_skipped": skipped,
        "observations": rows,
        "limitation": "未计费用、整手实际成交、补位、停牌卖不出和公司行为现金账；禁止换算成账户年化",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--as-of")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("结果目录已存在；每次实验使用新的 run-id")
    if args.panel and not (args.calendar and args.as_of):
        parser.error("--panel 必须同时指定 --calendar 和 --as-of")
    protocol = json.loads((STUDY / "protocol.json").read_text())
    models = load_models()
    check = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(FAMILY / "tests"),
            str(STUDY / "tests"),
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if check.returncode:
        raise RuntimeError(check.stdout + check.stderr)
    reference = reference_experiment()
    constraints = constraint_experiment(models)
    panel = None
    if args.panel:
        panel = panel_experiment(
            pd.read_parquet(args.panel), args.calendar.read_text().splitlines(), args.as_of, models
        )
    args.output.mkdir(parents=True)
    snapshot = args.output / "source"
    snapshot.mkdir()
    hashes = {}
    for name in VARIANTS:
        target = snapshot / f"{name}.py"
        shutil.copyfile(source_path(name), target)
        hashes[name] = sha256(target)
    shutil.copyfile(__file__, snapshot / "research.py")
    shutil.copyfile(STUDY / "protocol.json", args.output / "protocol.json")
    manifest = {
        "study_id": protocol["study_id"],
        "protocol_sha256": sha256(STUDY / "protocol.json"),
        "source_sha256": hashes,
        "research_source_sha256": sha256(__file__),
        "evidence_level": "implementation_and_external_reference_only"
        if panel is None
        else "signal_panel",
        "own_market_backtest_executed": False,
        "input_panel_sha256": None if args.panel is None else sha256(args.panel),
        "calendar_sha256": None if args.calendar is None else sha256(args.calendar),
        "reference_provenance_sha256": sha256(STUDY / "references/alpha-forge/provenance.json"),
    }
    for name, payload in (
        ("manifest.json", manifest),
        ("reference_metrics.json", reference),
        ("constraints.json", constraints),
        ("signal_panel.json", panel),
    ):
        if payload is not None:
            (args.output / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            )
    (args.output / "tests.txt").write_text(check.stdout + check.stderr)
    s5 = reference["metrics"]["s5"]
    v3 = reference["metrics"]["v3"]
    report = f"""# Amihud 策略族首次离线验收

## 已验证

五个自包含策略的语义测试通过；20 个“版本×资金”稀疏行业场景通过。
缺失字段、未来标签、行业补位、预算空槽、部分成交与失败卖出均有专门检查。

## 外部参考证据复算

原始 CSV 按 provenance 哈希核对，以下只描述外部策略：

| 曲线 | 日历年化 | 最大回撤 | 峰至修复天数 |
| --- | ---: | ---: | ---: |
| 外部 S5 | {s5["calendar_cagr"]:.2%} | {s5["maximum_drawdown"]:.2%} | {s5["peak_to_recovery_calendar_days"]} |
| 外部量 CV | {v3["calendar_cagr"]:.2%} | {v3["maximum_drawdown"]:.2%} | {v3["peak_to_recovery_calendar_days"]} |

日收益相关 {reference["daily_return_correlation"]:.3f}，日超额相关
{reference["daily_excess_correlation"]:.3f}。两条曲线不足以支持明显的组合分散优势。

## 判断与后续实验

当前达到实现验收阶段，保持 research。本族的真实市场收益和各增强层增益尚待验证。
完整行情、历史换手和行业数据就绪后，执行协议 E03–E05，并进行平台成交校准。
这次合成场景不生成市场年化收益，外部参考曲线不进入本族 backtests。
"""
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {"status": "passed", "output": str(args.output), "own_market_backtest_executed": False},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
