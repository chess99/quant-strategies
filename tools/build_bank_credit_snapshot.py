"""把标准化银行年报信用记录写入聚宽单文件；不包含股票选择结果。"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


def records_from_frame(frame, as_of):
    frame = frame.copy()
    cutoff = pd.Timestamp(as_of).normalize()
    for name in ("report_date", "notice_date"):
        frame[name] = pd.to_datetime(frame[name], errors="raise").dt.normalize()
        if frame[name].isna().any():
            raise ValueError("报告或公告日期缺失")
    frame = frame[(frame.report_date.dt.month == 12) & (frame.report_date.dt.day == 31)
                  & (frame.report_date.dt.year >= 2024) & (frame.report_date <= cutoff)]
    if frame.duplicated(["symbol", "report_date"]).any():
        raise ValueError("同一银行年报存在重复记录，需先核对修订版本")
    rows = []
    for row in frame.sort_values(["symbol", "report_date"]).to_dict("records"):
        report = row["report_date"]
        published = max(row["notice_date"], pd.Timestamp(report.year + 1, 4, 30))
        if published > cutoff:
            continue
        symbol = row["symbol"]
        if not re.fullmatch(r"(?:SH|SZ)\d{6}", symbol):
            raise ValueError("银行代码格式无效")
        code = symbol[2:] + (".XSHG" if symbol.startswith("SH") else ".XSHE")
        ratios = [float(row[name]) for name in ("npl_ratio", "provision_coverage", "cet1_ratio")]
        if not all(math.isfinite(value) and value >= 0 for value in ratios):
            raise ValueError("银行信用指标缺失或比例无效")
        rows.append([code, report.date().isoformat(), published.date().isoformat()] + ratios)
    return rows


def replace_block(source, records, as_of):
    start, end = "# BEGIN_CREDIT_BACKUP", "# END_CREDIT_BACKUP"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("源码需要且只能包含一对信用记录标记")
    block = (start + "\nCREDIT_BACKUP_ASOF = " + json.dumps(as_of) + "\nCREDIT_BACKUP = "
             + json.dumps(records, ensure_ascii=False, separators=(",", ": "), indent=2)
             + "\n" + end)
    begin, finish = source.index(start), source.index(end) + len(end)
    return source[:begin] + block + source[finish:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="标准化 bank_special.parquet")
    parser.add_argument("--as-of", required=True, help="输入数据获取日期 YYYY-MM-DD")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] /
        "strategies/joinquant/bank-credit-dividend-a-share/baseline.py")
    args = parser.parse_args()
    as_of = pd.Timestamp(args.as_of).date().isoformat()
    records = records_from_frame(pd.read_parquet(args.input), as_of)
    if not records:
        raise ValueError("没有已披露的完整年报记录，不覆盖源码")
    args.source.write_text(replace_block(args.source.read_text(encoding="utf-8"), records, as_of),
                           encoding="utf-8")
    print("已更新 %d 条信用年报记录，%d 家银行" % (len(records), len({row[0] for row in records})))


if __name__ == "__main__":
    main()
