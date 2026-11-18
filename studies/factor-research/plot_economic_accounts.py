"""从已验收的经济53账户汇总绘制固定净值、回撤及六档资金比较。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


PRIMARY_CAPITAL = 1_000_000
CAPITALS = (100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000)
PRIMARY_CASES = (
    "baseline16-simple", "baseline16-selected", "augmented20-simple", "augmented20-selected",
)
CURVES = (
    "augmented20-selected", "baseline16-selected",
    "three-asset-monthly-reference__capital-1000000", "market-etf__capital-1000000",
)
LABELS = {
    "baseline16-simple": "原16因子 · 简单打分",
    "baseline16-selected": "原16因子 · 年度选模",
    "augmented20-simple": "增补20因子 · 简单打分",
    "augmented20-selected": "增补20因子 · 年度选模",
    "three-asset-monthly-reference__capital-1000000": "三资产月度再平衡",
    "market-etf__capital-1000000": "市场ETF",
}
COLORS = {
    "baseline16-simple": "#C18430", "baseline16-selected": "#C96A10",
    "augmented20-simple": "#65A5DC", "augmented20-selected": "#2166B5",
    "three-asset-monthly-reference__capital-1000000": "#218B78",
    "market-etf__capital-1000000": "#747D8B",
}
FILENAMES = ("economic-equity-drawdown.png", "economic-capacity.png")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


class SummaryInputs:
    """只接受汇总器完成后发布的归档，不接入运行中的账户目录。"""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.bound = {}
        path = self.directory / "manifest.json"
        require(path.is_file() and not path.is_symlink(), "缺少正式汇总manifest")
        self.bound[path] = sha(path)
        self.manifest = read_json(path)
        m = self.manifest
        require(m.get("experiment_id") == "economic-matched16-vs20-net"
            and m.get("status") == "valid-economic-account-summary"
            and m.get("account_count") == 53
            and m.get("all53_fresh_full_audits_passed") is True
            and m.get("all_raw_metrics_recomputed") is True,
            "仅接受全部53账户验账和原始指标复算完成后的标准汇总")
        require(not (self.directory / "failure.json").exists(), "汇总仍有失败标记")
        self.artifacts = m.get("artifacts_sha256", {})
        require(isinstance(self.artifacts, dict) and self.artifacts, "汇总缺少归档文件绑定")
        self.period = m["period"]
        require(self.period.get("start") == "2023-01-01"
            and self.period.get("end") == "2026-10-23", "研究区间与固定绘图口径不符")

    def file(self, relative):
        path = (self.directory / relative).resolve()
        require(path.is_relative_to(self.directory)
            and (self.directory / relative).is_file()
            and not (self.directory / relative).is_symlink(), "汇总文件缺失或越界")
        expected = self.artifacts.get(relative)
        require(isinstance(expected, str) and sha(path) == expected,
            "汇总文件SHA不符：" + relative)
        self.bound[path] = expected
        return path

    def unchanged(self):
        require(all(p.is_file() and sha(p) == fingerprint for p, fingerprint in self.bound.items()),
            "绘图期间汇总输入发生变化")


def scenario(case, capital):
    return case if capital == PRIMARY_CAPITAL else case + "__capital-" + str(capital)


def load_plot_data(directory):
    source = SummaryInputs(directory)
    metrics = pd.read_csv(source.file("case-metrics.csv"))
    needed = {"scenario", "case", "group", "capital", "annualized_return", "maximum_drawdown"}
    require(needed.issubset(metrics.columns) and len(metrics) == 53
        and not metrics.scenario.duplicated().any(), "正式指标表必须包含唯一的53账户")
    metrics = metrics.set_index("scenario", drop=False)
    evidence = read_json(source.file("evidence.json"))
    require(set(evidence) == set(metrics.index)
        and all(e.get("fresh_full_audit_passed") is True for e in evidence.values()),
        "指标表与53账户验账证据不一致")
    capacity = []
    for case in PRIMARY_CASES:
        for capital in CAPITALS:
            identity = scenario(case, capital)
            require(identity in metrics.index, "缺少固定容量账户：" + identity)
            row = metrics.loc[identity]
            require(row["case"] == case and row["group"] == ("primary" if capital == PRIMARY_CAPITAL else "capacity")
                and float(row["capital"]) == capital, "容量账户身份或资金不符")
            annual, drawdown = float(row.annualized_return), float(row.maximum_drawdown)
            require(np.isfinite([annual, drawdown]).all() and annual > -1 and 0 <= drawdown < 1,
                "容量指标缺失或不合法")
            capacity.append(dict(case=case, capital=capital, annualized_return=annual, maximum_drawdown=drawdown))
    curves, calendar = {}, None
    for identity in CURVES:
        require(identity in metrics.index, "缺少固定净值账户：" + identity)
        manifest = read_json(source.file("accounts/" + identity + "/manifest.json"))
        require(manifest.get("status") == "passed-independent-economic-account", "账户未通过独立验账")
        initial = float(manifest["parameters"]["initial_cash"])
        require(initial == PRIMARY_CAPITAL and float(metrics.loc[identity, "capital"]) == initial,
            "四曲线必须为实际100万元账户")
        frame = pd.read_csv(source.file("accounts/" + identity + "/raw/equity.csv.gz"))
        require({"trade_date", "total_value", "daily_return"}.issubset(frame.columns), "净值表字段不完整")
        dates = pd.DatetimeIndex(pd.to_datetime(frame.trade_date, errors="raise"))
        require(len(dates) > 1 and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
            and dates.min() >= pd.Timestamp(source.period["start"])
            and dates.max() <= pd.Timestamp(source.period["end"]), "净值日期不合法")
        require(calendar is None or calendar.equals(dates), "四曲线交易日必须完全一致，不删日拼接")
        calendar = dates
        wealth = pd.to_numeric(frame.total_value, errors="raise").to_numpy(float)
        require(np.isfinite(wealth).all() and (wealth > 0).all(), "净值缺失或非正")
        returns = wealth / np.r_[initial, wealth[:-1]] - 1
        require(np.allclose(returns, frame.daily_return.to_numpy(float), atol=1e-11, rtol=1e-9),
            "净值与日收益不一致")
        # 保留首日费用；本金纳入高水位，不能用第一行收盘净值重置收益。
        normalized = wealth / initial
        drawdown = normalized / np.maximum.accumulate(np.r_[1.0, normalized])[1:] - 1
        annual = float(normalized[-1] ** (250 / len(normalized)) - 1)
        maximum_drawdown = float(-drawdown.min())
        for name, actual in (("annualized_return", annual), ("maximum_drawdown", maximum_drawdown)):
            require(np.isclose(actual, float(metrics.loc[identity, name]), atol=1e-9, rtol=1e-8),
                "净值复算与正式指标不一致：" + identity + "/" + name)
        curves[identity] = dict(dates=dates, normalized=normalized, drawdown=drawdown,
            annualized_return=annual, maximum_drawdown=maximum_drawdown)
    source.unchanged()
    return source, curves, pd.DataFrame(capacity)


def configure_style(font_file=None):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quant-research-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    if font_file:
        font_manager.fontManager.addfont(str(font_file))
        family = font_manager.FontProperties(fname=str(font_file)).get_name()
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        candidates = ("PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Heiti SC",
            "Arial Unicode MS", "WenQuanYi Micro Hei", "SimHei")
        family = next((name for name in candidates if name in available), None)
        require(family is not None, "缺少中文字体，请通过--font-file指定字体")
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#CBD1D8",
        "text.color": "#172536", "axes.labelcolor": "#39485A", "xtick.color": "#576574",
        "ytick.color": "#576574", "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#E5E9EF", "grid.linewidth": .7, "axes.axisbelow": True,
        "savefig.dpi": 180})
    return plt


def period_label(source):
    return source.period["start"] + " — " + source.period["end"]


def equity_figure(plt, source, curves):
    from matplotlib import dates as mdates, ticker
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 9.0), sharex=True,
        gridspec_kw={"height_ratios": [2.35, 1]})
    fig.subplots_adjust(left=.09, right=.97, bottom=.23, top=.82, hspace=.15)
    fig.text(.09, .955, "100万元：同样本净值与回撤", fontsize=21)
    fig.text(.09, .915, "历史账户回放  ·  " + period_label(source) + "  ·  期初资金 = 1", color="#647184")
    for identity in CURVES:
        row = curves[identity]
        for axis, key in zip(axes, ("normalized", "drawdown")):
            axis.plot(row["dates"], row[key], color=COLORS[identity], linewidth=1.8,
                label=LABELS[identity])
    axes[0].axhline(1, color="#B4BDC8", linewidth=.8, zorder=0)
    axes[0].set_ylabel("净值（期初本金 = 1）")
    axes[0].legend(loc="lower left", bbox_to_anchor=(-.01, 1.02), ncol=2, frameon=False,
        columnspacing=2.5, handlelength=2.5, fontsize=10.5)
    axes[1].axhline(0, color="#B4BDC8", linewidth=.8)
    axes[1].set_ylabel("距历史高点的回撤")
    axes[1].yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for axis in axes:
        axis.grid(axis="y")
        axis.margins(x=.01)
    table = [[LABELS[k], f"{curves[k]['annualized_return']:.2%}",
        f"{curves[k]['maximum_drawdown']:.2%}"] for k in CURVES]
    panel = fig.add_axes([.09, .045, .88, .13]); panel.axis("off")
    tab = panel.table(cellText=table, colLabels=["账户", "年化收益", "最大回撤"],
        cellLoc="center", colWidths=[.56, .22, .22], bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False); tab.set_fontsize(10.5)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("#E5E9EF"); cell.set_linewidth(.6)
        if row == 0:
            cell.set_facecolor("#F0F4F8")
        elif col == 0:
            cell.get_text().set_color(COLORS[CURVES[row - 1]])
    fig.text(.09, .015, "年化按250交易日。净值保留首日费用；回撤高水位包含期初本金。四账户使用完全相同的交易日期。",
        fontsize=9, color="#647184")
    return fig


def capacity_figure(plt, source, capacity):
    from matplotlib import ticker
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 8.8), sharex=True)
    fig.subplots_adjust(left=.09, right=.97, bottom=.12, top=.80, hspace=.20)
    fig.text(.09, .955, "资金规模对净收益与回撤的影响", fontsize=21)
    fig.text(.09, .915, "历史账户回放  ·  " + period_label(source) + "  ·  四种固定规格", color="#647184")
    for case in PRIMARY_CASES:
        rows = capacity[capacity.case == case].set_index("capital").loc[list(CAPITALS)]
        style = "--" if case.endswith("simple") else "-"
        marker = "s" if case.endswith("simple") else "o"
        for axis, metric in zip(axes, ("annualized_return", "maximum_drawdown")):
            axis.plot(range(len(CAPITALS)), rows[metric], label=LABELS[case],
                color=COLORS[case], linestyle=style, marker=marker, markersize=5, linewidth=1.8)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-.01, 1.03), ncol=2,
        frameon=False, columnspacing=2.8, handlelength=3)
    axes[0].set_ylabel("年化收益")
    axes[1].set_ylabel("最大回撤（越低越好）")
    for axis in axes:
        axis.axvspan(1.8, 2.2, color="#E8F0FC", zorder=0)
        axis.grid(axis="y")
        axis.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=1))
        axis.margins(x=.035)
    axes[0].axhline(0, color="#B4BDC8", linewidth=.8, zorder=0)
    axes[1].set_ylim(0, min(1, float(capacity.maximum_drawdown.max()) * 1.15 + .01))
    axes[1].set_xticks(range(len(CAPITALS)), ["10万", "30万", "100万", "300万", "1000万", "3000万"])
    axes[1].set_xlabel("起始资金（元）")
    fig.text(.09, .035, "100万元档已标色。各档为独立成交回放，未按资金比例缩放净值；年化按250交易日。",
        fontsize=9.5, color="#647184")
    return fig


def render(directory, output, font_file=None):
    source, curves, capacity = load_plot_data(directory)
    output = Path(output)
    require(not output.is_symlink(), "图表目录不能为符号链接")
    output.mkdir(parents=True, exist_ok=True)
    plt = configure_style(font_file)
    figures, temporary = [], []
    try:
        figures = [equity_figure(plt, source, curves), capacity_figure(plt, source, capacity)]
        for figure, name in zip(figures, FILENAMES):
            with tempfile.NamedTemporaryFile(prefix="." + name, suffix=".png", dir=output, delete=False) as handle:
                path = Path(handle.name)
            temporary.append(path)
            figure.savefig(path, metadata={"Software": "Quant Strategies / economic account comparison"})
        source.unchanged()
        for path, name in zip(temporary, FILENAMES):
            require(not (output / name).is_symlink(), "图表输出不能为符号链接")
            os.replace(path, output / name)
        return dict(status="rendered-fixed-economic-comparison", sessions=len(curves[CURVES[0]]["dates"]),
            period=source.period, annualization=250, summary_manifest_sha256=source.bound[source.directory / "manifest.json"],
            capacity_points=len(capacity),
            curves={k: {"ending_normalized_value": float(v["normalized"][-1]),
                "annualized_return": v["annualized_return"], "maximum_drawdown": v["maximum_drawdown"]}
                for k, v in curves.items()},
            images={name: sha(output / name) for name in FILENAMES})
    finally:
        for figure in figures:
            plt.close(figure)
        for path in temporary:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="核验正式汇总并生成两张固定PNG")
    mode.add_argument("--check-inputs", action="store_true", help="只核汇总绑定、四净值及24容量点，不绘图")
    parser.add_argument("--summary", type=Path, required=True, help="summarize_economic_accounts.py已完成的正式导出目录")
    parser.add_argument("--output", type=Path, help="图表输出目录；执行时必须显式指定")
    parser.add_argument("--font-file", type=Path, help="可选的中文字体文件")
    args = parser.parse_args()
    if args.execute:
        if args.output is None:
            parser.error("--execute需要--output")
        result = render(args.summary, args.output, args.font_file)
    elif args.check_inputs:
        source, curves, capacity = load_plot_data(args.summary)
        result = dict(status="completed-summary-checked", sessions=len(curves[CURVES[0]]["dates"]),
            curves=list(curves), capacity_points=len(capacity), period=source.period)
    else:
        result = dict(status="plan-only", account_csv_read=False, curves=list(CURVES),
            capacity_cases=list(PRIMARY_CASES), capitals=list(CAPITALS), filenames=list(FILENAMES))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
