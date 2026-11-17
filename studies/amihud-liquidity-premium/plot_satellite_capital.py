"""绘制已完成42项资本实验的净值、回撤及主规格实际股票权重。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASES = (
    ('joint-low-touch-20-core-80__phase-00__slip-30bp__capital-1000000', '20%主动卫星＋80%核心 · 30bp', '#097969', '-'),
    ('h1-core-100__capital-1000000', '纯核心', '#4267a8', '-'),
    ('joint-market-20-core-80__capital-1000000', '20%市场ETF＋80%核心', '#9b6c34', '-'),
    ('joint-low-touch-20-core-80__phase-00__slip-50bp__capital-1000000', '主动组合 · 50bp压力', '#097969', '--'),
)


def draw(directory, output):
    import json
    directory = Path(directory)
    validation = json.loads((directory / 'validation.json').read_text())
    if validation.get('all_passed') is not True or validation.get('registered_entries') != 42:
        raise ValueError('complete42 accepted archive required')
    fonts = [p for p in fm.findSystemFonts()
             if any(name in Path(p).name for name in ('STHeiti', 'Songti', 'NotoSansCJK'))]
    if not fonts:
        raise ValueError('a Chinese font is required to render this research figure')
    font = min(fonts, key=lambda p: ('STHeiti' not in p, 'NotoSansCJK' not in p, p))
    fm.fontManager.addfont(font)
    plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.2), sharex=True,
                             gridspec_kw={'height_ratios': [2.2, 1, 1]})
    calendar = None
    for case, label, color, style in CASES:
        frame = pd.read_csv(directory / case / 'raw/equity.csv.gz', float_precision='round_trip')
        dates = pd.DatetimeIndex(pd.to_datetime(frame.trade_date))
        if calendar is not None and not dates.equals(calendar):
            raise ValueError('plot account calendars differ')
        calendar = dates
        wealth = frame.total_value.to_numpy(float)
        nav = wealth / 1_000_000.
        peaks = np.maximum.accumulate(np.r_[1_000_000., wealth])[1:]
        axes[0].plot(dates, nav, label=label, color=color, ls=style, lw=1.4)
        axes[1].plot(dates, 100 * (wealth / peaks - 1), color=color, ls=style, lw=1.15)
    drift = pd.read_csv(directory / 'sleeve-drift-daily.csv.gz', float_precision='round_trip')
    drift = drift.loc[drift.case_id.eq(CASES[0][0])]
    dates = pd.DatetimeIndex(pd.to_datetime(drift.trade_date))
    if not dates.equals(calendar):
        raise ValueError('actual exposure calendar differs')
    axes[2].plot(dates, 100 * drift.stock_security_nav_weight, color=CASES[0][2], lw=1.05,
                 label='主规格实际直接股票／总净值')
    axes[2].axhline(20., color='#777777', ls='--', lw=1, label='卫星资金目标20%（含现金）')
    axes[0].set_title('固定20%主动卫星资本实验｜实际联合账本净收益', loc='left', pad=12)
    axes[0].set_ylabel('净值 · 初始资金为1')
    axes[1].set_ylabel('回撤（%）')
    axes[2].set_ylabel('直接股票权重（%）')
    axes[0].legend(loc='upper left', frameon=False, fontsize=9)
    axes[2].legend(loc='lower right', frameon=False, fontsize=8)
    axes[2].set_ylim(-1, 27)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    fig.text(.08, .018,
             '2015-01-05—2026-10-23；30/50bp为股票每边滑点，ETF为10bp；税费及失败成交已进入净值。\n'
             '20%是月首资金目标；图中直接股票权重保留空槽、现金、受阻卖出及市值漂移。历史回撤不是未来损失上限。',
             fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .065, 1, 1))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    draw(args.input, args.output)
