"""PMI与中国10年期国债月末收益率的点时宏观输入。"""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


PMI_SOURCE = "https://data.eastmoney.com/cjsj/pmi.html"
RATE_SOURCE = "https://data.eastmoney.com/cjsj/zmgzsyl.html"
INPUT_DIRECTORY = "data/quant-research/experiments/bank-extended-inputs"


def normalize_macro_data(pmi_raw, rates_raw):
    pmi = pmi_raw[["月份", "制造业-指数"]].copy()
    parts = pmi["月份"].astype(str).str.extract(r"(?P<year>\d{4})年(?P<month>\d{1,2})")
    months = pd.to_datetime(parts.year+"-"+parts.month+"-01", errors="coerce")
    pmi["report_date"] = months+pd.offsets.MonthEnd(0)
    pmi["available_date"] = pmi.report_date+pd.Timedelta(days=7)
    pmi["value"] = pd.to_numeric(pmi["制造业-指数"], errors="coerce")
    pmi = (pmi[["report_date", "available_date", "value"]]
           .dropna(subset=["report_date"]).sort_values("report_date")
           .drop_duplicates("report_date", keep="last").reset_index(drop=True))

    rates = rates_raw[["日期", "中国国债收益率10年"]].copy()
    rates["report_date"] = pd.to_datetime(rates["日期"], errors="coerce").dt.normalize()
    rates["value"] = pd.to_numeric(rates["中国国债收益率10年"], errors="coerce")
    rates = rates.dropna(subset=["report_date", "value"]).sort_values("report_date")
    # 供应商含周末沿用值；不让周末日期遮蔽周五已经可观察的月末记录。
    rates = rates[rates.report_date.dt.weekday.lt(5)]
    rates["month"] = rates.report_date.dt.to_period("M")
    rates = rates.groupby("month", sort=True).tail(1)
    # 不能将当月任意一天的最新收益率当作已经形成的月末观测。
    # 工作日月末若遇中国长假，该可见日会稍晚于实际最后报价日，属于保守近似。
    rates["available_date"] = rates["month"].dt.to_timestamp()+pd.offsets.BMonthEnd(0)
    rates = rates[["report_date", "available_date", "value"]].reset_index(drop=True)
    return {"pmi": pmi, "rates": rates, "metadata": {
        "pmi_source": PMI_SOURCE,
        "rate_source": RATE_SOURCE,
        "quality_grade": "B",
        "pmi_availability": "统计月份最后一天+7自然日；缺少逐月实际发布日期，使用保守近似",
        "rate_availability": "剔除周末沿用行，取月末最后非空工作日收益率，最早在工作日月末可见；长假可能保守滞后",
        "percentile": "最近36个连续月，含最新已公布月，重复值采用中位秩；不足36月为空",
        "limitations": "公开源可能事后修订；不构成严格宏观vintage数据；没有使用未发布月份"}}


def _latest_and_percentile(frame, observation_date):
    observation_date = pd.Timestamp(observation_date).normalize()
    visible = frame[frame.available_date.le(observation_date)
                    & frame.report_date.le(observation_date)].sort_values("report_date")
    if visible.empty:
        return {"value": np.nan, "percentile": np.nan,
                "report_date": pd.NaT, "available_date": pd.NaT}
    latest = visible.iloc[-1]
    periods = visible.report_date.dt.to_period("M")
    latest_period = latest.report_date.to_period("M")
    history = visible[(periods>=latest_period-35) & (periods<=latest_period)]
    values = pd.to_numeric(history.value, errors="coerce")
    percentile = np.nan
    if (len(history)==36 and values.notna().all() and pd.notna(latest.value)
            and history.report_date.dt.to_period("M").nunique()==36):
        percentile = float(((values<latest.value).sum()+.5*(values==latest.value).sum())/36)
    return {"value": float(latest.value), "percentile": percentile,
            "report_date": latest.report_date, "available_date": latest.available_date}


def macro_snapshot(data, observation_date):
    pmi = _latest_and_percentile(data["pmi"], observation_date)
    rate = _latest_and_percentile(data["rates"], observation_date)
    return {"pmi": pmi["value"], "pmi_percentile_36m": pmi["percentile"],
            "pmi_report_date": pmi["report_date"], "pmi_available_date": pmi["available_date"],
            "bond_10y": rate["value"], "bond_10y_percentile_36m": rate["percentile"],
            "bond_10y_report_date": rate["report_date"], "bond_10y_available_date": rate["available_date"]}


def prepare_macro_data(root=None):
    """准备公开宏观缓存；只写独立忽略目录，已有文件直接复用。"""
    import akshare as ak
    import requests

    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    target = root/INPUT_DIRECTORY
    target.mkdir(parents=True, exist_ok=True)
    pmi_file, rate_file = target/"pmi-raw.csv", target/"bond-10y-raw.csv"
    original_get = requests.get

    def bounded_get(*args, **kwargs):
        kwargs.setdefault("timeout", 20)
        return original_get(*args, **kwargs)

    with patch("requests.get", bounded_get):
        if not pmi_file.exists():
            frame = ak.macro_china_pmi()
            if frame.empty:
                raise ValueError("empty PMI input")
            frame.to_csv(pmi_file, index=False)
        if not rate_file.exists():
            frame = ak.bond_zh_us_rate(start_date="20140101")
            if frame.empty:
                raise ValueError("empty bond yield input")
            frame.to_csv(rate_file, index=False)
    manifest = {"sources": [
        {"dataset": "manufacturing_pmi", "source": PMI_SOURCE, "file": pmi_file.name,
         "sha256": hashlib.sha256(pmi_file.read_bytes()).hexdigest()},
        {"dataset": "china_10y_yield", "source": RATE_SOURCE, "file": rate_file.name,
         "sha256": hashlib.sha256(rate_file.read_bytes()).hexdigest()}]}
    (target/"macro-source-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    return target


def load_macro_data(root=None):
    """只读缓存；准备阶段调用prepare_macro_data，回放不访问网络。"""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    target = root/INPUT_DIRECTORY
    manifest = json.loads((target/"macro-source-manifest.json").read_text())
    for source in manifest["sources"]:
        path = target/source["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=source["sha256"]:
            raise ValueError("macro input checksum mismatch: "+source["dataset"])
    result = normalize_macro_data(pd.read_csv(target/"pmi-raw.csv"),
                                  pd.read_csv(target/"bond-10y-raw.csv"))
    result["metadata"]["coverage"] = {
        name: {"start": str(result[name].report_date.min().date()),
               "end": str(result[name].report_date.max().date()), "rows": len(result[name])}
        for name in ["pmi", "rates"]}
    return result
