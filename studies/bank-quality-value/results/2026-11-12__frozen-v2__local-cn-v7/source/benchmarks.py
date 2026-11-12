"""离线重建银行与红利低波 ETF 参照，原始价格与份额变动分别保留。"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_END = pd.Timestamp("2026-10-23")
DIVIDEND_ARCHIVE = (
    "studies/dividend-low-vol-score-timing/results/"
    "2026-10-24__frozen-v1__run-02-official/inputs"
)
BANK_SPLIT_SOURCE = (
    "https://www.sse.com.cn/disclosure/fund/announcement/c/new/"
    "2025-07-01/512800_20250701_6LD2.pdf"
)


@dataclass(frozen=True)
class BenchmarkInput:
    symbol: str
    bars: pd.DataFrame
    actions: pd.DataFrame
    metadata: dict


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_source_manifest(input_dir):
    """公开下载只发生在准备阶段；回放必须使用同一份缓存。"""
    input_dir = Path(input_dir)
    manifest = json.loads((input_dir / "sources.json").read_text())
    for item in manifest.get("sources", []) + manifest.get("corporate_actions", []):
        path = input_dir / item["file"]
        if _sha256(path) != item["sha256"]:
            raise ValueError("ETF 缓存 SHA-256 不一致: " + str(path))
    return manifest


def align_quotes_to_calendar(bars, calendar, permitted_suspensions=()):
    bars = bars.copy().sort_index()
    if bars.index.has_duplicates:
        raise ValueError("ETF 价格存在重复日期")
    calendar = pd.DatetimeIndex(calendar)
    expected = calendar[(calendar >= bars.index.min()) & (calendar <= bars.index.max())]
    missing = expected.difference(bars.index)
    unexplained = missing.difference(pd.DatetimeIndex(list(permitted_suspensions)))
    if len(unexplained):
        raise ValueError("ETF 存在未解释的行情缺口: " + str(unexplained.tolist()))
    result = bars.reindex(expected)
    previous_close = result["close"].ffill()
    for column in ("open", "close", "high", "low"):
        result.loc[missing, column] = previous_close.loc[missing]
    result.loc[missing, "volume"] = 0.0
    return result


def total_return_from_raw(bars, cash_actions):
    """除息日再投资的理论收盘总收益；实际账户仍应使用 bars/actions 撮合。"""
    bars = bars.sort_index()
    if bars.index.has_duplicates:
        raise ValueError("ETF 价格存在重复日期")
    close = pd.to_numeric(bars["close"], errors="raise")
    if close.isna().any() or (close <= 0).any():
        raise ValueError("ETF 收盘价必须为正")
    split = bars.get("split_multiplier", pd.Series(1.0, index=bars.index))
    cash = pd.Series(0.0, index=bars.index)
    if not cash_actions.empty:
        actions = cash_actions.copy()
        actions["ex_date"] = pd.to_datetime(actions["ex_date"])
        cash = cash.add(
            actions.groupby("ex_date")["cash_per_share"].sum(), fill_value=0
        ).reindex(bars.index, fill_value=0)
    result = (close * split + cash) / close.shift(1) - 1.0
    if not result.empty:
        result.iloc[0] = 0.0
    if result.abs().gt(0.30).any():
        raise ValueError("ETF 总收益存在未解释的单日30%以上变动")
    return result


def _tencent_quotes(input_dir, mode):
    records = []
    for path in sorted(Path(input_dir).glob("tencent-sh512800-*-" + mode + ".json")):
        data = json.loads(path.read_text())["data"]["sh512800"]
        records.extend(data.get("qfqday") or data.get("day") or [])
    if not records:
        raise FileNotFoundError("缺少银行 ETF 公开行情缓存: " + str(input_dir))
    frame = pd.DataFrame(
        [record[:6] for record in records],
        columns=["date", "open", "close", "high", "low", "volume"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"].le(SOURCE_END)]
    if frame["date"].duplicated().any():
        raise ValueError("银行 ETF 原始分段行情日期重复")
    frame = frame.set_index("date").sort_index().astype(float)
    frame["volume"] *= 100.0  # 腾讯接口的手数转换为基金份额。
    return frame


def _source_record(path, root):
    path = Path(path)
    try:
        name = str(path.relative_to(root))
    except ValueError:
        name = str(path)
    return {"file": name, "sha256": _sha256(path)}


def _finish(symbol, frame, start, end, actions, metadata):
    frame = frame.copy()
    frame["adv20"] = frame["volume"].rolling(20).mean().shift(1)
    frame["symbol"] = symbol
    frame["trade_date"] = frame.index
    frame = frame.loc[(frame.index >= start) & (frame.index <= end)].copy()
    actions = actions[
        actions["action_date"].between(start, end)
    ].reset_index(drop=True)
    metadata = {
        **metadata,
        "source_end": SOURCE_END.strftime("%Y-%m-%d"),
        "available_start": frame.index.min().strftime("%Y-%m-%d") if len(frame) else None,
        "available_end": frame.index.max().strftime("%Y-%m-%d") if len(frame) else None,
        "return_costs": "价格总收益未扣投资者交易费用；基金管理托管等费用已体现在净值和价格中",
        "dividend_treatment": "研究截止前无基金层面现金分红；底层股票股息保留在基金净值，不重复计入",
        "execution": "bars为原始价；actions另行调整持有份额，split_multiplier仅作核对，不能重复调整",
    }
    return BenchmarkInput(symbol, frame, actions, metadata)


def load_benchmark_details(start, end, root=None, input_dir=None, dividend_dir=None):
    """返回 DailyBacktester 可使用的原始 bars 与公司行动，整个过程不访问网络。"""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    input_dir = (
        Path(input_dir) if input_dir is not None
        else root / "data/bank-quality-value/benchmark-inputs"
    )
    dividend_dir = Path(dividend_dir) if dividend_dir is not None else root / DIVIDEND_ARCHIVE
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end or end > SOURCE_END:
        raise ValueError("ETF 参照区间无效或超过冻结行情截止日")
    calendar_file = root / "data/qlib/cn_data/calendars/day.txt"
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    calendar = calendar[calendar <= SOURCE_END]
    manifest = validate_source_manifest(input_dir)
    bank = align_quotes_to_calendar(_tencent_quotes(input_dir, "raw"), calendar)
    bank["split_multiplier"] = 1.0
    for action in manifest["corporate_actions"]:
        day = pd.Timestamp(action["action_date"])
        if action["action_type"] != "split" or action["symbol"] != "SH512800":
            raise ValueError("银行 ETF 缓存包含未实现的公司行动")
        bank.loc[day, "split_multiplier"] = float(action["share_multiplier"])
    bank_return = total_return_from_raw(bank, pd.DataFrame())
    qfq = _tencent_quotes(input_dir, "qfq")["close"]
    cross_check = (1.0 + bank_return).cumprod() / (qfq / qfq.iloc[0]) - 1.0
    maximum_difference = float(cross_check.abs().max())
    if not np.isfinite(maximum_difference) or maximum_difference > 0.003:
        raise ValueError("银行 ETF 原始价格/拆分与前复权价格不一致")
    action_columns = ["action_date", "symbol", "action_type", "share_multiplier", "source"]
    bank_actions = pd.DataFrame(manifest["corporate_actions"])[action_columns]
    bank_actions["action_date"] = pd.to_datetime(bank_actions["action_date"])
    bank_files = [input_dir / "sources.json"] + [
        input_dir / item["file"]
        for item in manifest["sources"] + manifest["corporate_actions"]
    ]
    bank_details = _finish(
        "SH512800", bank, start, end, bank_actions,
        {
            "display_name": "华宝中证银行ETF",
            "price_source": "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
            "split_source": BANK_SPLIT_SOURCE,
            "cash_dividend_source": manifest["cash_dividend_source"],
            "qfq_rebased_maximum_relative_difference": maximum_difference,
            "inputs": [_source_record(path, root) for path in bank_files],
        },
    )
    low_file = dividend_dir / "sh512890-execution.csv"
    low = pd.read_csv(low_file, parse_dates=["date"]).set_index("date")
    low = low.loc[low.index <= SOURCE_END]
    low = align_quotes_to_calendar(
        low, calendar, permitted_suspensions={pd.Timestamp("2021-10-22")}
    )
    low_actions_file = dividend_dir / "sh512890-actions.csv"
    cash_actions = pd.read_csv(low_actions_file)
    if not cash_actions.empty:
        raise ValueError("红利低波ETF出现需单独建模的基金现金分红")
    low_actions = pd.DataFrame(
        {
            "action_date": [pd.Timestamp("2021-10-25")],
            "symbol": ["SH512890"],
            "action_type": ["split"],
            "share_multiplier": [2.0],
            "source": ["dividend-low-vol-score-timing 冻结归档"],
        }
    )
    total_return_from_raw(low, cash_actions)
    low_details = _finish(
        "SH512890", low, start, end, low_actions,
        {
            "display_name": "华泰柏瑞红利低波ETF",
            "price_source": "dividend-low-vol-score-timing 冻结归档/腾讯原始日线",
            "inputs": [_source_record(path, root) for path in (low_file, low_actions_file)],
        },
    )
    return {"SH512800": bank_details, "SH512890": low_details}


def load_benchmark_returns(start, end, root=None, **kwargs):
    """宽表：上市前为NaN；每个参照区间首日归零，不能当作可交易账户。"""
    details = load_benchmark_details(start, end, root=root, **kwargs)
    result = pd.DataFrame(
        {
            symbol: total_return_from_raw(item.bars, pd.DataFrame())
            for symbol, item in details.items()
        }
    )
    result.index.name = "trade_date"
    result.attrs["metadata"] = {symbol: item.metadata for symbol, item in details.items()}
    return result
