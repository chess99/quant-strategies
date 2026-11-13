"""银行年报信用缓冲×已实施股息，含披露日期信用年报补充。"""
# ruff: noqa: F403, F405
import builtins
import datetime
import math
import pandas as pd
from jqdata import *

STOCK_COUNT = 8
MAX_WEIGHT = 0.20
TARGET_EXPOSURE = 0.98
MAX_REPORT_AGE = 550
MIN_LISTING_DAYS = 365
RETRY_SESSIONS = 5
COMMISSION = 0.0003
MIN_COMMISSION = 5.0
ONE_WAY_SLIPPAGE = 0.0005
BENCHMARK = "512800.XSHG"

# BEGIN_CREDIT_BACKUP
CREDIT_BACKUP_ASOF = "2026-11-12"
CREDIT_BACKUP = [
  [
    "600000.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.36, 
    186.96, 
    8.92
  ], 
  [
    "600000.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.26, 
    200.72, 
    8.99
  ], 
  [
    "600015.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.6, 
    161.89, 
    9.77
  ], 
  [
    "600015.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.55, 
    143.3, 
    9.38
  ], 
  [
    "600016.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.47, 
    141.94, 
    9.36
  ], 
  [
    "600016.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.49, 
    142.04, 
    9.38
  ], 
  [
    "600036.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.95, 
    411.98, 
    14.86
  ], 
  [
    "600036.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.94, 
    391.79, 
    14.16
  ], 
  [
    "600908.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.78, 
    457.6, 
    11.79
  ], 
  [
    "600908.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.77, 
    414.91, 
    11.84
  ], 
  [
    "600919.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.89, 
    350.1, 
    9.12
  ], 
  [
    "600919.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.84, 
    322.98, 
    8.93
  ], 
  [
    "600926.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.76, 
    541.45, 
    8.85
  ], 
  [
    "600926.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.76, 
    502.24, 
    9.59
  ], 
  [
    "600928.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.72, 
    184.06, 
    10.07
  ], 
  [
    "600928.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.65, 
    214.62, 
    9.15
  ], 
  [
    "601009.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.83, 
    335.27, 
    9.36
  ], 
  [
    "601009.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.83, 
    313.62, 
    9.35
  ], 
  [
    "601077.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.18, 
    363.44, 
    14.24
  ], 
  [
    "601077.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.08, 
    367.26, 
    12.67
  ], 
  [
    "601128.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.77, 
    500.51, 
    11.18
  ], 
  [
    "601128.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.76, 
    451.25, 
    11.6
  ], 
  [
    "601166.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.07, 
    237.78, 
    9.75
  ], 
  [
    "601166.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.08, 
    228.41, 
    9.7
  ], 
  [
    "601169.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.31, 
    208.75, 
    8.95
  ], 
  [
    "601169.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.29, 
    200.21, 
    8.37
  ], 
  [
    "601187.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.74, 
    391.95, 
    9.91
  ], 
  [
    "601187.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.77, 
    312.71, 
    8.58
  ], 
  [
    "601229.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.18, 
    269.81, 
    10.35
  ], 
  [
    "601229.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.18, 
    244.94, 
    10.65
  ], 
  [
    "601288.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.3, 
    299.61, 
    11.42
  ], 
  [
    "601288.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.27, 
    292.55, 
    11.08
  ], 
  [
    "601328.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.31, 
    201.94, 
    10.24
  ], 
  [
    "601328.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.28, 
    208.38, 
    11.43
  ], 
  [
    "601398.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.34, 
    214.91, 
    14.1
  ], 
  [
    "601398.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.31, 
    213.6, 
    13.57
  ], 
  [
    "601528.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.97, 
    320.87, 
    13.67
  ], 
  [
    "601528.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.99, 
    326.51, 
    12.65
  ], 
  [
    "601577.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.17, 
    312.8, 
    10.12
  ], 
  [
    "601577.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.15, 
    280.86, 
    10.05
  ], 
  [
    "601658.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.9, 
    286.15, 
    9.56
  ], 
  [
    "601658.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.95, 
    227.94, 
    10.53
  ], 
  [
    "601665.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.19, 
    322.38, 
    10.75
  ], 
  [
    "601665.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.05, 
    355.91, 
    11.61
  ], 
  [
    "601818.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.25, 
    180.59, 
    9.82
  ], 
  [
    "601818.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.27, 
    174.14, 
    9.69
  ], 
  [
    "601825.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.97, 
    352.35, 
    14.73
  ], 
  [
    "601825.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.96, 
    328.87, 
    14.44
  ], 
  [
    "601838.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.66, 
    479.29, 
    9.06
  ], 
  [
    "601838.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.68, 
    426.17, 
    8.91
  ], 
  [
    "601860.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.24, 
    201.44, 
    10.78
  ], 
  [
    "601860.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.35, 
    180.09, 
    10.62
  ], 
  [
    "601916.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.38, 
    178.67, 
    8.38
  ], 
  [
    "601916.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.36, 
    155.37, 
    8.4
  ], 
  [
    "601939.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.34, 
    233.6, 
    14.48
  ], 
  [
    "601939.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.31, 
    233.15, 
    14.63
  ], 
  [
    "601963.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.25, 
    245.08, 
    9.88
  ], 
  [
    "601963.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.14, 
    245.58, 
    8.53
  ], 
  [
    "601988.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.25, 
    200.6, 
    12.2
  ], 
  [
    "601988.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.23, 
    200.37, 
    12.53
  ], 
  [
    "601997.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.58, 
    257.07, 
    12.94
  ], 
  [
    "601997.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.59, 
    235.62, 
    13.11
  ], 
  [
    "601998.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    1.16, 
    209.43, 
    9.72
  ], 
  [
    "601998.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    1.15, 
    203.61, 
    9.48
  ], 
  [
    "603323.XSHG", 
    "2024-12-31", 
    "2025-04-30", 
    0.9, 
    428.96, 
    10.91
  ], 
  [
    "603323.XSHG", 
    "2025-12-31", 
    "2026-04-30", 
    0.88, 
    370.17, 
    10.65
  ], 
  [
    "000001.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    1.06, 
    250.71, 
    9.12
  ], 
  [
    "000001.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    1.05, 
    220.88, 
    9.36
  ], 
  [
    "001227.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    1.83, 
    201.6, 
    8.73
  ], 
  [
    "001227.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    1.82, 
    198.38, 
    8.21
  ], 
  [
    "002142.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    0.76, 
    389.35, 
    9.84
  ], 
  [
    "002142.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    0.76, 
    373.16, 
    9.34
  ], 
  [
    "002807.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    0.86, 
    369.32, 
    14.09
  ], 
  [
    "002807.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    0.82, 
    329.98, 
    13.63
  ], 
  [
    "002839.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    0.94, 
    376.03, 
    11.08
  ], 
  [
    "002839.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    0.94, 
    328.87, 
    10.93
  ], 
  [
    "002936.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    1.79, 
    182.99, 
    8.76
  ], 
  [
    "002936.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    1.71, 
    185.81, 
    8.45
  ], 
  [
    "002948.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    1.14, 
    241.32, 
    9.11
  ], 
  [
    "002948.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    0.97, 
    292.3, 
    8.67
  ], 
  [
    "002958.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    1.79, 
    250.53, 
    10.7
  ], 
  [
    "002958.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    1.75, 
    261.01, 
    10.07
  ], 
  [
    "002966.XSHE", 
    "2024-12-31", 
    "2025-04-30", 
    0.83, 
    483.5, 
    9.77
  ], 
  [
    "002966.XSHE", 
    "2025-12-31", 
    "2026-04-30", 
    0.82, 
    418.6, 
    9.53
  ]
]
# END_CREDIT_BACKUP


def initialize(context):
    set_option("use_real_price", True)
    set_option("avoid_future_data", True)
    set_benchmark(BENCHMARK)
    set_slippage(PriceRelatedSlippage(2 * ONE_WAY_SLIPPAGE), type="stock")
    log.set_level("order", "error")
    g.targets = {}
    g.retry_left = 0
    g.execution_date = None
    g.signal_month = None
    g.signal_failures = 0
    run_daily(prepare, time="before_open")
    run_daily(execute_targets, time="open")
    run_daily(diagnostics, time="after_close")


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def as_date(value):
    if value is None or pd.isnull(value):
        return None
    try:
        return pd.Timestamp(value).date()
    except (TypeError, ValueError):
        return None


def score_row(row, observation_date):
    observation_date = as_date(observation_date)
    report = as_date(row.get("report_date"))
    published = as_date(row.get("pub_date"))
    if observation_date is None or report is None or published is None:
        return None
    if published > observation_date or report > observation_date:
        return None
    if (observation_date - report).days > MAX_REPORT_AGE:
        return None
    required = ["npl", "coverage", "cet1", "annual_roe", "profit_growth", "dividend_yield"]
    if not builtins.all(finite(row.get(key)) for key in required):
        return None
    npl, coverage, cet1, roe, growth, dividend = [float(row[key]) for key in required]
    if not (0 <= npl <= 3 and coverage >= 120 and cet1 >= 8 and roe > 0
            and growth >= -0.30 and dividend >= 0):
        return None
    reserve = row.get("loan_ratio")
    if reserve is None or pd.isnull(reserve):
        reserve = npl * coverage / 100.0
    if not finite(reserve) or float(reserve) < 0:
        return None
    return max(float(reserve) - npl, 0.0) * dividend


def select_codes(rows, incumbents, count=STOCK_COUNT):
    ranked = sorted(rows, key=lambda row: (-row["score"], row["code"]))
    keep = [row["code"] for row in ranked[:int(math.ceil(count * 1.5))]
            if row["code"] in incumbents][:count]
    for row in ranked:
        if len(keep) >= count:
            break
        if row["code"] not in keep:
            keep.append(row["code"])
    return [row["code"] for row in ranked if row["code"] in keep]


def target_weights(codes):
    if not codes:
        return {}
    weight = min(MAX_WEIGHT, TARGET_EXPOSURE / len(codes))
    return dict((code, weight) for code in codes)


def latest_visible(frame, observation_date):
    """每个表独立校验公告日和年报期；未知日期不得进入信号。"""
    required = ("code", "statDate", "pubDate")
    if frame is None or not builtins.all(key in frame.columns for key in required):
        raise ValueError("年报查询缺少 code/statDate/pubDate")
    frame = frame.copy()
    frame["statDate"] = pd.to_datetime(frame["statDate"], errors="coerce")
    frame["pubDate"] = pd.to_datetime(frame["pubDate"], errors="coerce")
    obs = pd.Timestamp(observation_date)
    frame = frame[(frame.pubDate <= obs) & (frame.statDate <= obs)
                  & (frame.statDate >= obs - pd.Timedelta(days=MAX_REPORT_AGE))
                  & (frame.statDate.dt.month == 12) & (frame.statDate.dt.day == 31)]
    return frame.sort_values(["code", "statDate", "pubDate"]).drop_duplicates("code", keep="last")


def annual_data(codes, table, fields, observation_date):
    requested = [table.pubDate] + list(fields)
    frame = get_history_fundamentals(
        codes, fields=requested, watch_date=observation_date,
        count=1, interval="1y", stat_by_year=True)
    if frame is None or frame.empty:
        raise ValueError("历史年报入口返回空表")
    return latest_visible(frame, observation_date)


def credit_data(codes, observation_date):
    parts = []
    metrics = ["Nonperforming_loan_rate", "non_performing_loan_provision_coverage",
               "core_level_capital_adequacy_ratio"]
    try:
        native = annual_data(codes, bank_indicator, [bank_indicator.Nonperforming_loan_rate,
            bank_indicator.non_performing_loan_provision_coverage,
            bank_indicator.core_level_capital_adequacy_ratio], observation_date)
        native = complete_metric_rows(native, metrics, nonnegative=True)
        native["credit_source"] = "joinquant"
        native["source_priority"] = 1
        parts.append(native)
    except Exception as error:
        log.warn("原生银行年报查询不可用，检查已披露补充记录: %s" % error)
    backup = pd.DataFrame(CREDIT_BACKUP, columns=["code", "statDate", "pubDate",
        "Nonperforming_loan_rate", "non_performing_loan_provision_coverage",
        "core_level_capital_adequacy_ratio"])
    backup = latest_visible(backup[backup.code.isin(codes)], observation_date)
    backup = complete_metric_rows(backup, metrics, nonnegative=True)
    backup["credit_source"] = "embedded-annual"
    backup["source_priority"] = 0
    parts.append(backup)
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sort_values(["code", "statDate", "source_priority", "pubDate"])
    result = combined.drop_duplicates("code", keep="last")
    log.info("CREDIT_COVERAGE %s %s" % (observation_date,
        result.credit_source.value_counts().to_dict()))
    return result


def complete_metric_rows(frame, fields, nonnegative=False):
    result = frame.copy()
    valid = pd.Series(True, index=result.index)
    for field in fields:
        result[field] = pd.to_numeric(result[field], errors="coerce")
        valid = valid & result[field].map(finite)
        if nonnegative:
            valid = valid & (result[field] >= 0)
    return result[valid]


def bank_universe(observation_date):
    securities = get_all_securities(types=["stock"], date=observation_date)
    codes = get_industry_stocks("801780", date=observation_date)
    return sorted(code for code in codes if code in securities.index
                  and (observation_date - as_date(securities.loc[code, "start_date"])).days
                  >= MIN_LISTING_DAYS)


def adjusted_cash_dividends(rows, observation_date):
    """每10股方案折算为观察日每股现金，包含同日和后续送转。"""
    start = observation_date - datetime.timedelta(days=365)
    visible = [row for row in rows if as_date(row.get("a_xr_date")) is not None
               and start < as_date(row["a_xr_date"]) <= observation_date]
    scale = 1.0
    cash = 0.0
    daily = {}
    for row in visible:
        ratios = []
        for field in ("dividend_ratio", "transfer_ratio", "bonus_ratio_rmb"):
            value = row.get(field)
            value = 0.0 if value is None or pd.isnull(value) else value
            if not finite(value) or float(value) < 0:
                raise ValueError("实施分红方案包含非法比例")
            ratios.append(float(value))
        day = as_date(row["a_xr_date"])
        existing = daily.get(day, [0.0, 0.0, 0.0])
        daily[day] = [existing[i] + ratios[i] for i in range(3)]
    for day in sorted(daily, reverse=True):
        ratios = daily[day]
        scale *= 1.0 + (ratios[0] + ratios[1]) / 10.0
        cash += ratios[2] / 10.0 / scale
    return cash


def trailing_dividend_yields(codes, observation_date, prices):
    table = finance.STK_XR_XD
    start = observation_date - datetime.timedelta(days=365)
    q = query(table.code, table.a_xr_date, table.bonus_ratio_rmb,
              table.dividend_ratio, table.transfer_ratio).filter(
        table.code.in_(codes), table.a_xr_date > start,
        table.a_xr_date <= observation_date)
    raw = finance.run_query(q)
    if raw is None or raw.empty:
        raise ValueError("银行过去一年实施分红查询为空，停止生成新目标")
    # STK_XR_XD 每份分红报告一行；同日特别派息可能为独立事件，不按日期去重。
    cash = dict((code, adjusted_cash_dividends(part.to_dict("records"), observation_date))
                for code, part in raw.groupby("code"))
    return dict((code, float(cash.get(code, 0.0)) / float(prices[code])) for code in codes
                if finite(prices.get(code)) and float(prices[code]) > 0)


def candidate_rows(observation_date):
    codes = bank_universe(observation_date)
    if len(codes) < 10:
        raise ValueError("历史银行股票池异常少，停止生成新目标")
    banks = credit_data(codes, observation_date)
    financial = annual_data(codes, indicator, [indicator.roe,
        indicator.inc_net_profit_to_shareholders_year_on_year], observation_date)
    financial = complete_metric_rows(financial, ["roe",
        "inc_net_profit_to_shareholders_year_on_year"])
    if len(banks) < max(5, len(codes) // 2) or len(financial) < max(5, len(codes) // 2):
        raise ValueError("银行年报覆盖不足，保留原持仓")
    prices = get_price(codes, end_date=observation_date, count=1, frequency="daily",
                       fields=["close", "paused"], fq=None, panel=False)
    if prices is None or prices.empty or "code" not in prices.columns:
        raise ValueError("观察日行情查询失败")
    prices = prices.set_index("code")
    dividends = trailing_dividend_yields(codes, observation_date, prices.close.to_dict())
    st = get_extras("is_st", codes, end_date=observation_date, count=1, df=True)
    if st is None or st.empty:
        raise ValueError("历史ST状态查询失败")
    finances = financial.set_index("code")
    rows = []
    for bank in banks.to_dict("records"):
        code = bank["code"]
        if code not in finances.index or code not in prices.index or code not in st.columns:
            continue
        if pd.isnull(st[code].iloc[-1]) or bool(st[code].iloc[-1]):
            continue
        if bool(prices.loc[code, "paused"]):
            continue
        fi = finances.loc[code]
        row = dict(code=code, npl=bank["Nonperforming_loan_rate"],
            coverage=bank["non_performing_loan_provision_coverage"],
            cet1=bank["core_level_capital_adequacy_ratio"], annual_roe=fi["roe"],
            profit_growth=(float(fi["inc_net_profit_to_shareholders_year_on_year"]) / 100.0
                if finite(fi["inc_net_profit_to_shareholders_year_on_year"]) else float("nan")),
            dividend_yield=dividends.get(code, float("nan")),
            report_date=bank["statDate"], pub_date=bank["pubDate"],
            financial_report_date=fi["statDate"], financial_pub_date=fi["pubDate"],
            credit_source=bank["credit_source"])
        score = score_row(row, observation_date)
        if score is not None:
            row["score"] = score
            rows.append(row)
    return rows


def prepare(context):
    day = context.current_dt.date()
    stamp = 0.0005 if day >= datetime.date(2023, 8, 28) else 0.001
    set_order_cost(OrderCost(open_tax=0, close_tax=stamp,
        open_commission=COMMISSION, close_commission=COMMISSION,
        min_commission=MIN_COMMISSION), type="stock")
    month = (day.year, day.month)
    if g.signal_month == month:
        return
    previous = get_trade_days(end_date=day - datetime.timedelta(days=1), count=1)
    if not len(previous):
        return
    observation = as_date(previous[-1])
    try:
        rows = candidate_rows(observation)
        selected = select_codes(rows, set(context.portfolio.positions.keys()))
        g.targets = target_weights(selected)
        g.retry_left = RETRY_SESSIONS
        g.signal_month = month
        g.signal_failures = 0
        log.info("SIGNAL %s %s" % (observation, g.targets))
        for row in sorted(rows, key=lambda item: (-item["score"], item["code"])):
            log.info("FACTOR %s" % row)
    except Exception as error:
        g.retry_left = 0
        g.signal_failures = getattr(g, "signal_failures", 0) + 1
        log.error("信号失败，暂停本次调仓并于下一交易日重试: %s" % error)
        if g.signal_failures >= 5:
            raise RuntimeError("连续5个交易日信号数据不合格，停止运行: %s" % error)


def tradable(snapshot, side):
    if snapshot.paused or not finite(snapshot.last_price) or snapshot.last_price <= 0:
        return False
    if side == "buy":
        return (not snapshot.is_st and "退" not in snapshot.name
                and finite(snapshot.high_limit) and snapshot.last_price < snapshot.high_limit)
    return finite(snapshot.low_limit) and snapshot.last_price > snapshot.low_limit


def execute_targets(context):
    day = context.current_dt.date()
    if g.retry_left <= 0 or g.execution_date == day:
        return
    g.execution_date = day
    g.retry_left -= 1
    current_data = get_current_data()
    portfolio = context.portfolio
    nav = float(portfolio.total_value)
    # 本次计划按当日净值计算股数；五日窗口后停止追价。
    for code in sorted(list(portfolio.positions.keys())):
        snapshot = current_data[code]
        if not tradable(snapshot, "sell"):
            continue
        position = portfolio.positions[code]
        weight = g.targets.get(code, 0.0)
        wanted = int(nav * weight / snapshot.last_price / 100) * 100 if weight else 0
        excess = int(position.total_amount) - wanted
        if excess <= 0:
            continue
        amount = min(excess, int(position.closeable_amount))
        # 尾数只在完全退出时卖出，减少持仓仍保持整手。
        if wanted > 0:
            amount = int(amount / 100) * 100
        if amount > 0:
            order(code, -amount)
    # 使用真实可用现金；异步/失败卖单不会被计作新资金。
    reserve_cash = nav * (1.0 - TARGET_EXPOSURE)
    budget = max(float(portfolio.available_cash) - reserve_cash, 0.0)
    for code, weight in sorted(g.targets.items()):
        snapshot = current_data[code]
        if not tradable(snapshot, "buy"):
            continue
        price = float(snapshot.last_price)
        wanted = int(nav * weight / price / 100) * 100
        held = int(portfolio.positions[code].total_amount) if code in portfolio.positions else 0
        missing = int(max(wanted - held, 0) / 100) * 100
        execution_price = price * (1 + ONE_WAY_SLIPPAGE)
        affordable = int(max(budget - MIN_COMMISSION, 0) /
                         (execution_price * (1 + COMMISSION)) / 100) * 100
        amount = min(missing, affordable)
        if amount <= 0:
            continue
        submitted = order(code, amount)
        # 即使平台现金更新滞后，也不让同一轮后续买单重复使用已预留资金。
        if submitted is not None:
            budget -= amount * execution_price + max(MIN_COMMISSION,
                                                      amount * execution_price * COMMISSION)
            budget = min(budget, max(float(portfolio.available_cash) - reserve_cash, 0.0))


def diagnostics(context):
    portfolio = context.portfolio
    exposure = 1.0 - float(portfolio.available_cash) / float(portfolio.total_value)
    record(exposure=exposure, holdings=len(portfolio.positions))
