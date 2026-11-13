"""由已披露每股净资产重建银行PB，避免供应商按报告期提前切换分母。"""

from __future__ import annotations

import numpy as np
import pandas as pd


BPS_COLUMNS = ["symbol", "report_date", "notice_date", "update_date", "reported_bps",
               "source_total_shares", "source_total_equity"]
PANEL_COLUMNS = ["symbol", "trade_date", "raw_close", "pb", "reported_bps", "adjusted_bps",
                 "bps_report_date", "bps_notice_date", "bps_update_date", "bps_available_date",
                 "bps_share_basis_date", "share_basis",
                 "n_share_adjustments", "n_rights_adjustments", "n_cash_adjustments",
                 "cash_policy", "availability_policy"]


def _dates(frame, columns):
    frame = frame.copy()
    for name in columns:
        if name in frame:
            frame[name] = pd.to_datetime(frame[name], errors="coerce").dt.normalize().astype("datetime64[ns]")
    return frame


def normalize_bps_rows(symbol, rows):
    """保留原始BPS与日期；ALL的TOTAL_SHARE仅供诊断，绝不据它重算历史BPS。

    当前公开响应可能把后续修订数放入较早NOTICE_DATE，无法恢复严格历史版本。
    ``deadline``提供完整报告时点的保守门禁，``revision``再等待UPDATE_DATE。
    """
    frame = pd.DataFrame(rows).rename(columns={
        "REPORT_DATE":"report_date", "NOTICE_DATE":"notice_date", "UPDATE_DATE":"update_date",
        "BPS":"reported_bps", "TOTAL_SHARE":"source_total_shares",
        "TOTAL_EQUITY_PK":"source_total_equity"})
    frame["symbol"] = symbol
    for name in BPS_COLUMNS:
        if name not in frame:
            frame[name] = np.nan
    frame = _dates(frame, ["report_date", "notice_date", "update_date"])
    for name in ["reported_bps", "source_total_shares", "source_total_equity"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").replace([np.inf,-np.inf],np.nan)
    frame = frame[frame.report_date.notna() & frame.notice_date.notna()
                  & frame.notice_date.ge(frame.report_date)]
    return frame[BPS_COLUMNS].sort_values(["report_date","notice_date","update_date"]).drop_duplicates(
        ["symbol","report_date","notice_date"],keep="last").reset_index(drop=True)


def disclosure_deadline(report_date):
    """A股银行常规法定完整财报截止日；延期或晚披露由原NOTICE_DATE进一步限制。"""
    date = pd.Timestamp(report_date)
    if date.month == 12:
        return pd.Timestamp(date.year+1,4,30)
    mapping = {3:(4,30), 6:(8,31), 9:(10,31)}
    if date.month not in mapping:
        return pd.NaT
    month,day = mapping[date.month]
    return pd.Timestamp(date.year,month,day)


def availability_dates(bps, policy="deadline"):
    if policy not in {"notice","deadline","revision"}:
        raise ValueError("unknown availability policy")
    notice = pd.to_datetime(bps.notice_date)
    if policy == "notice":
        return notice
    deadlines = pd.to_datetime(bps.report_date.map(disclosure_deadline))
    result = pd.concat([notice,deadlines],axis=1).max(axis=1)
    if policy == "revision":
        result = pd.concat([result,pd.to_datetime(bps.update_date)],axis=1).max(axis=1)
    return result


def normalize_rights_rows(rights):
    """接受已扁平记录、DataFrame或新浪按证券包裹rows的公开配股缓存。"""
    output = ["symbol","action_date","rights_ratio","subscription_price"]
    rows = rights.to_dict("records") if isinstance(rights,pd.DataFrame) else list(rights)
    flattened = []
    for row in rows:
        if "rows" in row:
            flattened.extend(dict(child,symbol=row["symbol"]) for child in row["rows"])
        else:
            flattened.append(row)
    result = []
    for row in flattened:
        date = pd.to_datetime(row.get("action_date",row.get("ex_date")),errors="coerce")
        ratio = pd.to_numeric(row.get("rights_ratio"),errors="coerce")
        if pd.isna(ratio):
            ratio = pd.to_numeric(row.get("ratio_per_10"),errors="coerce")/10
        price = pd.to_numeric(row.get("subscription_price"),errors="coerce")
        if pd.isna(date):
            continue
        if not np.isfinite(ratio) or ratio<=0 or not np.isfinite(price) or price<0:
            raise ValueError("invalid rights terms")
        result.append({"symbol":row["symbol"],"action_date":date.normalize(),
                       "rights_ratio":float(ratio),"subscription_price":float(price)})
    return pd.DataFrame(result,columns=output).drop_duplicates().reset_index(drop=True)


def _book_actions(actions, rights, cash_policy):
    if cash_policy not in {"none","ex_date"}:
        raise ValueError("cash policy must be none or ex_date")
    records = []
    rights_frame = normalize_rights_rows(rights)
    cash = actions.to_dict("records") if len(actions) else []
    for row in cash:
        kind = row["action_type"]
        date = pd.to_datetime(row["action_date"]).normalize()
        if kind == "cash_dividend" and cash_policy == "ex_date":
            amount = float(row["cash_per_share"])
            if not np.isfinite(amount) or amount<0:
                raise ValueError("invalid cash dividend")
            records.append(dict(symbol=row["symbol"],action_date=date,priority=0,
                                a=1.,b=-amount,share=0,rights=0,cash=1))
        elif kind in {"bonus","split","consolidation"}:
            multiplier = float(row["share_multiplier"])
            if not np.isfinite(multiplier) or multiplier<=0:
                raise ValueError("invalid share multiplier")
            records.append(dict(symbol=row["symbol"],action_date=date,priority=1,
                                a=1/multiplier,b=0.,share=1,rights=0,cash=0))
        elif kind == "rights_issue":
            # 显式rights表优先，避免同一事件被规范化表和公开配股表重复计入。
            known = rights_frame[rights_frame.symbol.eq(row["symbol"])
                                 & rights_frame.action_date.eq(date)]
            if known.empty:
                extra = normalize_rights_rows([row])
                rights_frame = pd.concat([rights_frame,extra],ignore_index=True)
        elif kind not in {"cash_dividend"}:
            raise ValueError("unsupported book action: "+kind)
    for row in rights_frame.itertuples(index=False):
        ratio = row.rights_ratio
        records.append(dict(symbol=row.symbol,action_date=row.action_date,priority=2,
                            a=1/(1+ratio),b=ratio*row.subscription_price/(1+ratio),
                            share=0,rights=1,cash=0))
    return pd.DataFrame(records,columns=["symbol","action_date","priority","a","b","share","rights","cash"])


def _report_events(history, availability_policy):
    history = _dates(history,["report_date","notice_date","update_date"])
    history = history.copy()
    history["available_date"] = availability_dates(history,availability_policy)
    history = history[history.available_date.notna()].sort_values(
        ["available_date","report_date","notice_date","update_date"])
    latest_report = pd.Timestamp.min
    rows = []
    for row in history.to_dict("records"):
        if row["report_date"]>=latest_report:
            latest_report = row["report_date"]
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["available_date","report_date","notice_date","update_date","reported_bps"])
    return pd.DataFrame(rows).drop_duplicates("available_date",keep="last")


def _action_states(events):
    """累计仿射变换BPS'=a*BPS+b，可O(N)还原任意报告日到观察日的区间变化。"""
    rows = []
    a,b = 1.,0.
    count_share,count_rights,count_cash = 0,0,0
    for row in events.sort_values(["action_date","priority"]).itertuples(index=False):
        a,b = row.a*a,row.a*b+row.b
        count_share += row.share
        count_rights += row.rights
        count_cash += row.cash
        rows.append(dict(action_date=row.action_date,cum_a=a,cum_b=b,
                         cum_share=count_share,cum_rights=count_rights,cum_cash=count_cash))
    return pd.DataFrame(rows).drop_duplicates("action_date",keep="last") if rows else pd.DataFrame()


def _state_at(states, dates):
    n = len(dates)
    result = {"cum_a":np.ones(n),"cum_b":np.zeros(n),"cum_share":np.zeros(n,dtype=int),
              "cum_rights":np.zeros(n,dtype=int),"cum_cash":np.zeros(n,dtype=int)}
    if states.empty:
        return result
    indices = np.searchsorted(states.action_date.to_numpy(),pd.to_datetime(dates).to_numpy(),side="right")-1
    valid = (indices>=0) & pd.notna(pd.to_datetime(dates)).to_numpy()
    for column in result:
        result[column][valid] = states[column].to_numpy()[indices[valid]]
    return result


def pit_valuation_panel(bps, rawprices, actions, rights, *, availability_policy="deadline",
                        cash_policy="none", share_basis="notice", max_report_age_days=550):
    """按symbol的公告事件asof合并，生成整个日频PB面板。

    主口径不机械减现金：财报权益可能在股东大会批准时已经扣除，晚于报告日的
    除息日不代表尚未入账。``ex_date``仅为敏感性。送转/配股主口径按公告日
    至观察日的股本单位调整，因为已发布报告可能按公告时股数重算每股数据；
    ``share_basis='report'``单列报告日单位桥敏感性。配股BPS使用理想全额
    募资桥，不代表账户实际认购。当前供应商历史单位仍可能修订，未恢复严格版本。
    """
    prices = _dates(rawprices,["trade_date"]).copy()
    if share_basis not in {"notice","report"}:
        raise ValueError("share basis must be notice or report")
    if "close" not in prices and "raw_close" in prices:
        prices["close"] = prices.raw_close
    if prices.duplicated(["symbol","trade_date"]).any():
        raise ValueError("duplicate symbol/date prices")
    events = _book_actions(actions,rights,cash_policy)
    report_groups = {symbol:group for symbol,group in bps.groupby("symbol",sort=False)}
    event_groups = {symbol:group for symbol,group in events.groupby("symbol",sort=False)}
    parts = []
    for symbol, group in prices.groupby("symbol",sort=True):
        group = group[["symbol","trade_date","close"]].sort_values("trade_date").copy()
        group["raw_close"] = pd.to_numeric(group.close,errors="coerce")
        history = report_groups.get(symbol)
        reports = _report_events(history,availability_policy) if history is not None else pd.DataFrame()
        if reports.empty:
            merged = group.copy()
            for name in ["report_date","notice_date","update_date","available_date"]:
                merged[name] = pd.NaT
            merged["reported_bps"] = np.nan
        else:
            merged = pd.merge_asof(group,reports[["available_date","report_date","notice_date",
                "update_date","reported_bps"]],left_on="trade_date",right_on="available_date",
                direction="backward")
        states = _action_states(event_groups.get(symbol,events.iloc[:0]))
        observation_state = _state_at(states,merged.trade_date)
        share_basis_date = merged.notice_date if share_basis=="notice" else merged.report_date
        # 现金ex桥仍按报告日计算；股本单位桥起点可独立选择。
        if cash_policy=="ex_date" and share_basis=="notice":
            share_only = _book_actions(actions,rights,"none")
            share_only = share_only[share_only.symbol.eq(symbol)]
            share_states = _action_states(share_only)
            reference_share = _state_at(share_states,share_basis_date)
            report_share = _state_at(share_states,merged.report_date)
            # 先把报告BPS转回报告日股本单位，再沿完整现金敏感性桥推至观察日。
            report_bps = merged.reported_bps.to_numpy()*(report_share["cum_a"]/reference_share["cum_a"])
            # 权利募集含加法项，完整逆仿射桥需同时撤销报告日至公告日的募资影响。
            report_bps += report_share["cum_b"]-(report_share["cum_a"]/reference_share["cum_a"])*reference_share["cum_b"]
            report_state = _state_at(states,merged.report_date)
        else:
            report_bps = merged.reported_bps.to_numpy()
            report_state = _state_at(states,share_basis_date)
        ratio = observation_state["cum_a"]/report_state["cum_a"]
        adjusted = (ratio*report_bps+observation_state["cum_b"]
                    -ratio*report_state["cum_b"])
        fresh = merged.report_date.ge(merged.trade_date-pd.Timedelta(days=max_report_age_days))
        valid = (fresh & np.isfinite(adjusted) & (adjusted>0)
                 & np.isfinite(merged.raw_close) & merged.raw_close.gt(0))
        merged["adjusted_bps"] = adjusted
        merged["pb"] = np.where(valid,merged.raw_close/adjusted,np.nan)
        merged["n_share_adjustments"] = observation_state["cum_share"]-report_state["cum_share"]
        merged["n_rights_adjustments"] = observation_state["cum_rights"]-report_state["cum_rights"]
        merged["n_cash_adjustments"] = observation_state["cum_cash"]-report_state["cum_cash"]
        merged["cash_policy"] = cash_policy
        merged["share_basis"] = share_basis
        merged["bps_share_basis_date"] = share_basis_date
        merged["availability_policy"] = availability_policy
        merged = merged.rename(columns={name:"bps_"+name for name in
            ["report_date","notice_date","update_date","available_date"]})
        parts.append(merged[PANEL_COLUMNS])
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=PANEL_COLUMNS)


def valuation_asof(bps, rawprices, actions, rights, observation_date, *, availability_policy="deadline",
                   cash_policy="none", share_basis="notice", max_report_age_days=550, max_price_age_days=7):
    """单个观察日快照；只读观察日前最近有效原始报价，缺PB保持NaN。"""
    date = pd.Timestamp(observation_date).normalize()
    prices = _dates(rawprices,["trade_date"])
    prices = prices[prices.trade_date.le(date)
                    & prices.trade_date.ge(date-pd.Timedelta(days=max_price_age_days))]
    prices = prices.sort_values(["symbol","trade_date"]).groupby("symbol",as_index=False).tail(1)
    # 停牌或无报价时仍可保留缺值，不无限延长最后价格。
    if prices.empty:
        return pd.DataFrame(columns=PANEL_COLUMNS)
    prices = prices.copy()
    prices["price_date"] = prices.trade_date
    prices["trade_date"] = date
    result = pit_valuation_panel(bps,prices,actions,rights,availability_policy=availability_policy,
                                 cash_policy=cash_policy,share_basis=share_basis,
                                 max_report_age_days=max_report_age_days)
    dates = prices.set_index("symbol").price_date
    result["valuation_date"] = result.symbol.map(dates)
    return result
