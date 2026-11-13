"""银行价格、估值与财报变化特征；全部保留观察时点边界。"""

from __future__ import annotations

import numpy as np
import pandas as pd


BANK_METRIC_FIELDS = {
    "NONPERLOAN": "npl_ratio",
    "BLDKBBL": "provision_coverage",
    "HXYJBCZL": "cet1_ratio",
    "NET_INTEREST_MARGIN": "net_interest_margin",
    "LOAN_PROVISION_RATIO": "loan_provision_ratio",
}
BANK_METRICS = tuple(BANK_METRIC_FIELDS.values()) + ("equity_to_assets",)


def _dates(frame, columns):
    frame = frame.copy()
    for name in columns:
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], errors="coerce").dt.normalize()
    return frame


def total_return_panel(bars, actions):
    """原始收盘构造税前理论再投资指数，不认购配股，不补偿除权损失。

    同日现金按旧股数计入，再应用送转倍数。缺价期间沿用最后有效报价，送转
    时同时换算报价单位。指数用于信号，不替代含到账日与持股税的交易账户。
    """
    required = {"symbol", "trade_date", "close"}
    if required.difference(bars.columns):
        raise ValueError("bars require symbol/trade_date/close")
    frame = _dates(bars, ["trade_date"]).sort_values(["symbol", "trade_date"])
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate symbol/date bars")
    prices = pd.to_numeric(frame.close, errors="coerce")
    if (prices.notna() & (~np.isfinite(prices) | prices.le(0))).any():
        raise ValueError("raw prices must be positive when present")
    frame["close"] = prices
    events = _dates(actions, ["action_date"]) if len(actions) else pd.DataFrame()
    if len(events):
        unknown = set(events.action_type) - {
            "cash_dividend", "bonus", "split", "consolidation", "rights_issue"}
        if unknown:
            raise ValueError("unsupported total-return action: " + str(sorted(unknown)))
    action_lookup = {}
    for row in events.to_dict("records"):
        key = (row["symbol"], row["action_date"])
        cash, multiplier = action_lookup.get(key, (0., 1.))
        if row["action_type"] == "cash_dividend":
            value = float(row["cash_per_share"])
            if not np.isfinite(value) or value < 0:
                raise ValueError("cash dividends must be finite and nonnegative")
            cash += value
        elif row["action_type"] in {"bonus", "split", "consolidation"}:
            value = float(row["share_multiplier"])
            if not np.isfinite(value) or value <= 0:
                raise ValueError("share multiplier must be positive")
            multiplier *= value
        action_lookup[key] = cash, multiplier
    result = []
    for symbol, group in frame.groupby("symbol", sort=True):
        previous_mark, level = np.nan, 1.
        records = []
        for row in group.to_dict("records"):
            cash, multiplier = action_lookup.get((symbol, row["trade_date"]), (0., 1.))
            mark = row["close"]
            if pd.isna(mark) and np.isfinite(previous_mark):
                mark = previous_mark / multiplier
            if not np.isfinite(previous_mark):
                daily = 0. if np.isfinite(mark) else np.nan
            else:
                daily = (mark*multiplier+cash)/previous_mark-1
                level *= 1+daily
            row.update(marked_raw_close=mark,
                       total_return_close=level if np.isfinite(mark) else np.nan,
                       daily_total_return=daily)
            previous_mark = mark
            records.append(row)
        result.append(pd.DataFrame(records))
    if not result:
        return frame.assign(marked_raw_close=np.nan, total_return_close=np.nan,
                            daily_total_return=np.nan)
    return pd.concat(result, ignore_index=True)


def price_features(total_returns):
    """观察日收盘特征；调用者必须在下一交易日或更晚执行。

    ``mom252_21`` 为t−21相对t−252收益，``mom126_21``为t−21相对t−126；
    波动率为日收益样本标准差乘sqrt(252)，自身历史不足时保持缺失。
    """
    frame = _dates(total_returns, ["trade_date"]).sort_values(["symbol", "trade_date"])
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate symbol/date total-return rows")
    parts = []
    for _, group in frame.groupby("symbol", sort=True):
        group = group.copy()
        close = pd.to_numeric(group.total_return_close, errors="coerce")
        returns = pd.to_numeric(group.daily_total_return, errors="coerce")
        for window in (60, 120, 200):
            group[f"sma{window}"] = close.rolling(window, min_periods=window).mean()
        for window in (20, 60, 120):
            group[f"vol{window}"] = returns.rolling(window, min_periods=window).std(ddof=1)*np.sqrt(252)
        for horizon in (126, 252):
            group[f"mom{horizon}_21"] = close.shift(21)/close.shift(horizon)-1
        for horizon in (21, 63, 126, 252):
            group[f"mom{horizon}"] = close/close.shift(horizon)-1
        deviation = close.rolling(60, min_periods=60).std(ddof=1).replace(0, np.nan)
        group["zscore60"] = (close-group.sma60)/deviation
        group["drawdown120"] = close/close.rolling(120, min_periods=120).max()-1
        parts.append(group)
    return pd.concat(parts, ignore_index=True) if parts else frame


def normalize_bank_extra_rows(symbol, rows):
    """公开ALL响应的附加字段，百分比保留百分数单位，缺项不补零。"""
    frame = pd.DataFrame(rows).rename(columns={
        "REPORT_DATE":"report_date", "NOTICE_DATE":"notice_date",
        "UPDATE_DATE":"update_date", **BANK_METRIC_FIELDS})
    for name in ["report_date", "notice_date", "update_date", "ZCFZL", *BANK_METRIC_FIELDS.values()]:
        if name not in frame:
            frame[name] = np.nan
    frame = _dates(frame, ["report_date", "notice_date", "update_date"])
    for name in ["ZCFZL", *BANK_METRIC_FIELDS.values()]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame["equity_to_assets"] = 100-frame.ZCFZL
    frame["symbol"] = symbol
    frame = frame[frame.report_date.notna() & frame.notice_date.notna()
                  & frame.notice_date.ge(frame.report_date)]
    return frame[["symbol", "report_date", "notice_date", "update_date", *BANK_METRICS]].sort_values(
        ["symbol", "report_date", "notice_date", "update_date"]).drop_duplicates(
        ["symbol", "report_date", "notice_date"], keep="last").reset_index(drop=True)


def bank_metric_changes(bank_special, observation_date, max_report_age_days=550):
    """最近可见非空指标与同一报告期上一年的百分点差。

    各指标可对应不同最近报告，分别保留两端报告日和公告日。上一年相同报告期
    不可得时差值保留NaN，不用不同季度替代；无法恢复供应商历史修订版本。
    """
    output = ["symbol"]
    for metric in BANK_METRICS:
        output.extend([metric, metric+"_prior_year", metric+"_delta_yoy", metric+"_report_date",
                       metric+"_notice_date", metric+"_prior_report_date", metric+"_prior_notice_date"])
    if bank_special.empty:
        return pd.DataFrame(columns=output)
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(bank_special, ["report_date", "notice_date", "update_date"])
    frame = frame[frame.notice_date.le(date) & frame.report_date.le(date)]
    ordering = [name for name in ["symbol", "report_date", "notice_date", "update_date"] if name in frame]
    frame = frame.sort_values(ordering)
    records = []
    for symbol, history in frame.groupby("symbol", sort=True):
        record = {"symbol":symbol}
        any_current = False
        for metric in BANK_METRICS:
            for name in [metric, metric+"_prior_year", metric+"_delta_yoy"]:
                record[name] = np.nan
            for name in [metric+"_report_date", metric+"_notice_date",
                         metric+"_prior_report_date", metric+"_prior_notice_date"]:
                record[name] = pd.NaT
            if metric not in history:
                continue
            visible = history[history[metric].notna()].drop_duplicates("report_date", keep="last")
            if visible.empty:
                continue
            latest = visible.iloc[-1]
            if latest.report_date < date-pd.Timedelta(days=max_report_age_days):
                continue
            any_current = True
            record[metric] = float(latest[metric])
            record[metric+"_report_date"] = latest.report_date
            record[metric+"_notice_date"] = latest.notice_date
            prior = visible[visible.report_date.eq(latest.report_date-pd.DateOffset(years=1))]
            if not prior.empty:
                previous = prior.iloc[-1]
                record[metric+"_prior_year"] = float(previous[metric])
                record[metric+"_delta_yoy"] = float(latest[metric]-previous[metric])
                record[metric+"_prior_report_date"] = previous.report_date
                record[metric+"_prior_notice_date"] = previous.notice_date
        if any_current:
            records.append(record)
    return pd.DataFrame(records, columns=output)


def roe_pb_residual(frame, roe_column="roe_mean_3y", min_names=8):
    """同一观察日OLS拟合log(PB)~常数+ROE；负残差表示相对便宜。

    这是描述性横截面相对估值，不把回归拟合解释为独立合理价值估计。
    """
    result = pd.Series(np.nan, index=frame.index, name="roe_pb_residual", dtype=float)
    roe = pd.to_numeric(frame[roe_column], errors="coerce")
    pb = pd.to_numeric(frame.pb, errors="coerce")
    valid = np.isfinite(roe) & np.isfinite(pb) & pb.gt(0)
    if valid.sum() < min_names:
        return result
    x = np.column_stack([np.ones(valid.sum()), roe[valid].to_numpy()])
    y = np.log(pb[valid].to_numpy())
    fit = x@np.linalg.lstsq(x, y, rcond=None)[0]
    result.loc[valid] = y-fit
    return result


def valuation_features(valuation, observation_date, min_observations=252, max_age_days=7):
    """PB自身过去三个自然年分位，至少252个有效观测，前期只用已发生历史。

    分位采用经验分布中秩(count小于当前+0.5*count等于当前)/N，平价历史返回0.5。
    报告数少于阈值时保留缺失，不用后来历史填补2018年初信号。
    """
    output = ["symbol", "valuation_date", "pb", "pb_history_count", "pb_percentile_3y"]
    if valuation.empty:
        return pd.DataFrame(columns=output)
    date = pd.Timestamp(observation_date).normalize()
    frame = _dates(valuation, ["trade_date"])
    frame = frame[frame.trade_date.le(date) & frame.trade_date.ge(date-pd.DateOffset(years=3))]
    frame = frame.sort_values(["symbol", "trade_date"]).drop_duplicates(["symbol", "trade_date"], keep="last")
    records = []
    for symbol, history in frame.groupby("symbol", sort=True):
        latest = history.iloc[-1]
        if latest.trade_date < date-pd.Timedelta(days=max_age_days):
            continue
        values = pd.to_numeric(history.pb, errors="coerce")
        values = values[np.isfinite(values) & values.gt(0)]
        current = pd.to_numeric(latest.pb, errors="coerce")
        percentile = np.nan
        if len(values)>=min_observations and np.isfinite(current) and current>0:
            percentile = float(((values<current).sum()+.5*(values==current).sum())/len(values))
        records.append({"symbol":symbol, "valuation_date":latest.trade_date, "pb":current,
                        "pb_history_count":len(values), "pb_percentile_3y":percentile})
    return pd.DataFrame(records, columns=output)
