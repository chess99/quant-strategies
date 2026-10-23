"""归档本机真实行情矩阵、完整账户曲线和来源指纹。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.store import ResearchDataStore, sha256_file  # noqa: E402

STUDY = Path(__file__).resolve().parent
FAMILY = ROOT / "strategies/joinquant/amihud-liquidity-premium"
VARIANTS = ["baseline", "low_touch", "momentum_filter", "industry_cap", "liquidity_tilt"]
LABELS = {
    "baseline": "基础版",
    "low_touch": "低触板",
    "momentum_filter": "加动量过滤",
    "industry_cap": "再加行业约束",
    "liquidity_tilt": "再加流动性权重",
}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2) + "\n")


def interval(values, *, block=20, repeats=1000):
    values = np.asarray(values, dtype=float)
    n = len(values)
    rng = np.random.default_rng(20261024)
    draws = []
    offset = np.arange(block)
    for _ in range(repeats):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        index = ((starts[:, None] + offset) % n).ravel()[:n]
        draws.append(values[index].mean() * 252)
    return {
        "annualized_mean_daily_difference": float(values.mean() * 252),
        "lower95": float(np.quantile(draws, 0.025)),
        "upper95": float(np.quantile(draws, 0.975)),
        "block_trading_days": block,
        "repeats": repeats,
        "selection_adjusted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-date", default="2026-10-24")
    parser.add_argument("--run-id", default="local-public-v1")
    args = parser.parse_args()
    results = STUDY / "results" / f"{args.run_date}__local-market-v1"
    if results.exists():
        raise FileExistsError("immutable study result already exists")
    metrics = pd.read_csv(args.input / "metrics.csv")
    if len(metrics) != 94:
        raise ValueError("experiment matrix is incomplete")
    if metrics.data_error_days.sum() != 0:
        raise ValueError("data-error runs need review before archive")
    plan = json.loads((args.input / "run-plan.json").read_text())
    assert sha256_file(STUDY / "local_backtest.py") == plan["runner_sha256"]
    assert sha256_file(ROOT / "src/quant_research/backtest.py") == plan["engine_sha256"]
    store = ResearchDataStore()
    for name, digest in plan["inputs"].items():
        if sha256_file(store.manifest_path(name)) != digest:
            raise ValueError(f"input changed: {name}")
    results.mkdir(parents=True)
    (results / "source").mkdir()
    (results / "assets").mkdir()
    shutil.copyfile(STUDY / "local_backtest.py", results / "source/local_backtest.py")
    shutil.copyfile(ROOT / "src/quant_research/backtest.py", results / "source/matching_engine.py")
    shutil.copyfile(STUDY / "protocol-local-market-v1.json", results / "protocol.json")
    shutil.copyfile(args.input / "metrics.csv", results / "metrics.csv")
    shutil.copyfile(args.input / "execution.json", results / "execution.json")
    write_json(results / "run-plan.json", plan)
    # 归档脱敏的完整数据清单，保留原始指纹；实质数据留在Git忽略目录。
    original_hashes = {}
    with tarfile.open(results / "data-manifests.tar.gz", "w:gz") as archive:
        for path in sorted(store.manifest_dir.glob("*.json")):
            raw = path.read_bytes()
            original_hashes[path.name] = hashlib.sha256(raw).hexdigest()
            text = (
                raw.decode()
                .replace(str(store.root), "${RESEARCH_DATA}")
                .replace(str(ROOT / "data"), "${DATA_HOME}")
            )
            payload = text.encode()
            info = tarfile.TarInfo(path.name)
            info.size = len(payload)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(payload))
    write_json(results / "data-manifest-original-hashes.json", original_hashes)
    primary = {}
    curves = {}
    archives = {}
    for variant in VARIANTS:
        name = f"{variant}__capital-1000000"
        folder = args.input / name
        result = json.loads((folder / "result.json").read_text())
        primary[variant] = result["metrics"]
        equity = pd.read_parquet(folder / "equity.parquet")
        curves[variant] = equity
        source = FAMILY / ("baseline.py" if variant == "baseline" else f"variants/{variant}.py")
        if sha256_file(source) != plan["policy_sha256"][variant]:
            raise ValueError("policy changed")
        run = FAMILY / "backtests" / f"{args.run_date}__{variant.replace('_', '-')}__{args.run_id}"
        if run.exists():
            raise FileExistsError(str(run))
        (run / "raw").mkdir(parents=True)
        shutil.copyfile(source, run / "source.py")
        shutil.copyfile(STUDY / "local_backtest.py", run / "engine.py")
        shutil.copyfile(ROOT / "src/quant_research/backtest.py", run / "matching_engine.py")
        shutil.copyfile(STUDY / "protocol-local-market-v1.json", run / "protocol.json")
        raw_hashes = {}
        for file in folder.glob("*.parquet"):
            frame = pd.read_parquet(file)
            target = run / "raw" / (file.stem + ".csv.gz")
            frame.to_csv(target, index=False, compression="gzip")
            raw_hashes[target.name] = sha256_file(target)
        m = result["metrics"]
        manifest = {
            "schema_version": 1,
            "strategy_id": "amihud-liquidity-premium",
            "variant": variant.replace("_", "-"),
            "platform": "joinquant",
            "execution_backend": "local_raw_price_daily_account_replay",
            "platform_backtest": False,
            "archived_at": args.run_date,
            "source_file": "source.py",
            "source_sha256": sha256_file(run / "source.py"),
            "engine_sha256": sha256_file(run / "engine.py"),
            "matching_engine_sha256": sha256_file(run / "matching_engine.py"),
            "period": {"start": plan["start"], "end": plan["end"]},
            "benchmark": {"symbol": "H00905", "kind": "total_return"},
            "scenario": result["scenario"],
            "metrics": m,
            "raw_sha256": raw_hashes,
            "data_manifest_sha256": plan["inputs"],
            "status": "research",
            "source_study": str(results.relative_to(ROOT)),
        }
        write_json(run / "manifest.json", manifest)
        (run / "report.md").write_text(
            f"""# {LABELS[variant]}：本地原始价账户回放

区间 {plan["start"]}—{plan["end"]}，初始资金100万元，前收信号、次日开盘日频代理。
本次为本机撮合结果，聚宽原生成交校准尚待完成。

| 指标 | 结果 |
| --- | ---: |
| 日历年化 | {m["calendar_cagr"]:.2%} |
| 中证500全收益日历年化 | {m["benchmark_calendar_cagr"]:.2%} |
| 最大回撤 | {m["maximum_drawdown"]:.2%} |
| Sharpe（252日、无风险利率0） | {m["sharpe"]:.3f} |
| 年化单边换手 | {m["annualized_one_sided_turnover"]:.2f} |
| 最长水下交易日 | {m["longest_underwater_trading_days"]} |
| 平均现金 | {m["average_cash_ratio"]:.2%} |
| 受阻卖出等待交易日 | {m["blocked_sell_wait_days"]} |

完整94情景比较、分年结果与数据/执行限制见研究目录本轮 report.md。
原始曲线、订单、成交、持仓、现金及公司行动已压缩保存在 raw/；失败或劣化情景保留在研究矩阵。
现金在除息日按应收记账；持有期红利税另列20%压力情景。日成交量用于容量代理。
保持 research，不以本结果直接晋级模拟盘或实盘。
""",
            encoding="utf-8",
        )
        archives[variant] = str(run.relative_to(ROOT))
    controls = []
    for seed in range(20):
        frame = pd.read_parquet(args.input / f"matched-control__seed-{seed}/equity.parquet")
        controls.append(frame.set_index("trade_date").daily_return)
    control_daily = pd.concat(controls, axis=1).mean(axis=1)
    uncertainty = {
        v: interval(frame.set_index("trade_date").daily_return - control_daily)
        for v, frame in curves.items()
    }
    write_json(results / "paired-bootstrap.json", uncertainty)
    combined = []
    for v, f in curves.items():
        combined.append(f.assign(variant=v))
    pd.concat(combined, ignore_index=True).to_parquet(
        results / "primary-equity.parquet", index=False
    )
    from importlib.metadata import distributions

    environment = {
        "python": platform.python_version(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "requirements_lock_sha256": sha256_file(
            ROOT / "requirements/research-macos-arm64-py312.lock"
        ),
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
    }
    write_json(results / "environment.json", environment)
    controls_metrics = metrics[metrics.control_seed.notna()]
    phase_summary = {}
    for v in VARIANTS:
        f = metrics[
            (metrics.variant == v)
            & metrics.capital.eq(1e6)
            & metrics.slippage_bps.eq(15)
            & metrics.holding_days.eq(30)
            & metrics.holdings.eq(10)
            & metrics.dividend_tax.eq(0)
            & metrics.terminal.eq("zero")
            & metrics.control_seed.isna()
        ]
        phase_summary[v] = {
            "minimum": float(f.calendar_cagr.min()),
            "median": float(f.calendar_cagr.median()),
            "maximum": float(f.calendar_cagr.max()),
            "maximum_phase_drawdown": float(f.maximum_drawdown.max()),
        }
    summary = {
        "study_id": "amihud-liquidity-premium",
        "kind": "own_local_market_account_experiments",
        "period": {"start": plan["start"], "end": plan["end"]},
        "scenarios": len(metrics),
        "primary": primary,
        "matched_control_calendar_cagr": {
            "median": float(controls_metrics.calendar_cagr.median()),
            "minimum": float(controls_metrics.calendar_cagr.min()),
            "maximum": float(controls_metrics.calendar_cagr.max()),
        },
        "phase_summary": phase_summary,
        "archives": archives,
        "paired_bootstrap": uncertainty,
        "decision": "保留基础版与低触板作为后续候选；增强链未表现出一致改进；保持research",
        "network_guard": "AF_INET/AF_INET6连接在回放进程中禁止",
    }
    write_json(results / "summary.json", summary)
    lines = [
        "# Amihud 本机独立研究：首轮真实行情实验",
        "",
        f"区间 {plan['start']}—{plan['end']}。本机完整执行94个账户情景；所有回放工作进程禁止IP网络连接。",
        "主比较为100万元、10只、30交易日刷新、单边15bp滑点；佣金最低5元、印花税和过户费均入账。",
        "",
        "## 研究结论",
        "",
        "基础版值得继续研究；低触板在默认相位以较小收益损失换取较低回撤。动量过滤和完整增强链本轮没有带来一致改进，暂不提升。",
        "所有结果属于回溯研究。数据版本、行业体系和日线执行代理仍需平台校准，当前保持research。",
        "",
        "## 主结果",
        "",
        "| 版本 | 日历年化 | 最大回撤 | Sharpe | 年化单边换手 | 平均现金 | 最长水下交易日 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v, m in primary.items():
        lines.append(
            f"| {LABELS[v]} | {m['calendar_cagr']:.2%} | {m['maximum_drawdown']:.2%} | {m['sharpe']:.3f} | {m['annualized_one_sided_turnover']:.2f} | {m['average_cash_ratio']:.2%} | {m['longest_underwater_trading_days']} |"
        )
    lines += [
        "",
        f"同窗中证500全收益日历年化 {primary['baseline']['benchmark_calendar_cagr']:.2%}。20个基线规模/流动性匹配对照的年化中位数 {controls_metrics.calendar_cagr.median():.2%}，范围 {controls_metrics.calendar_cagr.min():.2%}—{controls_metrics.calendar_cagr.max():.2%}。",
        "匹配对照用于基线识别；增强层的主要证据来自相邻版本比较。未把控制账户收益均值包装为可交易组合。",
        "",
        "## 费用与调仓相位",
        "",
        "| 版本 | 30bp滑点年化 | 50bp滑点年化 | 六相位年化范围 | 六相位最差回撤 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for v in VARIANTS:
        c30 = metrics.loc[metrics.name.eq(f"{v}__slippage-30"), "calendar_cagr"].iloc[0]
        c50 = metrics.loc[metrics.name.eq(f"{v}__slippage-50"), "calendar_cagr"].iloc[0]
        s = phase_summary[v]
        lines.append(
            f"| {LABELS[v]} | {c30:.2%} | {c50:.2%} | {s['minimum']:.2%}—{s['maximum']:.2%} | {s['maximum_phase_drawdown']:.2%} |"
        )
    lines += [
        "",
        "默认相位不代表稳健的最佳收益。六种起点完整保留，未据此修改默认相位。资金、持仓数、持有期、红利税和终止结算情景详见 metrics.csv。",
        "",
        "## 收益来源与执行解释",
        "",
        f"基础版有 {primary['baseline']['blocked_sell_wait_days']} 个交易日在等待受阻减仓，平均现金 {primary['baseline']['average_cash_ratio']:.2%}。现金占用还受到单票流动性额度、净值增长和空槽影响；不能将全部差异归于因子本身。",
        "当前执行策略在旧仓减仓受阻时暂停新买入。该政策会在长期停牌阶段形成明显现金拖累；后续若研究可用现金的独立再配置，应另立执行实验。",
        " paired-bootstrap.json 以20交易日分块、1000次重抽样给出相对匹配对照的平均日收益差×252区间。区间未做整个研究家族的选择校正，不用于直接宣称发现可实盘alpha。",
        "",
        "## 数据与适用边界",
        "",
        "- 使用包含退市与换码样本的历史证券池，市值严格滞后一个交易日；未以当前存续名单替代过去股票池。",
        "- 行业为申万一级历史有效区间，属于本项目本地数据版本。旧源码中的证监会分组并未被宣称精确复刻。",
        "- 已报告换手优先；其余使用同日原始成交股数/同日流通股本构造，缺失值不以后来的股本回填。",
        "- 原始股数、价格与现金分红/送股分别记账；现金按除息日应收处理，另有20%红利税压力情景。",
        "- 日频仅在开盘尝试一次，未模拟09:35重试、开盘排队或真实到账日；日成交量为容量代理。",
        "- 终止结算主情景按零回收保守处理，另列末次报价诊断；默认五版本均未发生持仓终止结算事件。",
        "- 数据商可能修订历史值，整体仍为B/C级研究数据。未知状态被保留审计并禁止买入。",
        "",
        "## 复现",
        "",
        "激活仓库研究环境后：",
        "",
        "```bash",
        "python tools/prepare_local_research.py --offline",
        "python studies/amihud-liquidity-premium/local_backtest.py --scenario all --workers 2 --output data/quant-research/experiments/amihud/replay-new-run",
        "```",
        "",
        "每次结果使用新目录。run-plan.json、冻结协议、源码和脱敏数据清单共同约束复现版本。",
    ]
    (results / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 标准静态科研图，作为报告附件，不代替指标和数据契约。
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for v, frame in curves.items():
        nav = frame.total_value / 1_000_000
        axes[0].plot(frame.trade_date, nav, label=v, linewidth=1)
        axes[1].plot(frame.trade_date, nav / nav.cummax() - 1, label=v, linewidth=0.8)
    benchmark = store.read_parquet("benchmark_total_return").set_index("trade_date").close
    dates = pd.DatetimeIndex(curves["baseline"].trade_date)
    prior = benchmark.loc[benchmark.index < dates[0]].iloc[-1]
    axes[0].plot(
        dates, benchmark.reindex(dates) / prior, "k--", label="CSI500 total return", linewidth=1
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Wealth multiple (log)")
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("Local raw-price account replay | 2015-2026 | fees included")
    fig.tight_layout()
    fig.savefig(results / "assets/equity-and-drawdown.png", dpi=160)
    plt.close(fig)
    print(json.dumps({"result": str(results), "archives": archives}, ensure_ascii=False))


if __name__ == "__main__":
    main()
