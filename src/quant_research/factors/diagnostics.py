"""已登记截面的纯信息诊断；不构造特征、不择因子、不生成账户收益。

调用方先完成输入/时间验收，并限定一个预测期、股票范围及试验身份。
本模块保留每个请求日期，等权汇总日期IC；股票行不构成独立市场历史。
行业/市值残差仅用于标签分析，不返回可供预测使用的未来收益残差信号。
"""

import math
from numbers import Integral

import numpy as np
import pandas as pd


TIMEZONE = "Asia/Shanghai"
PER_DATE_COLUMNS = ["forecast_date", "factor_id", "n_requested", "n_pairs", "n_adjusted",
    "ic_raw", "ic_adjusted", "paired_raw_ic", "raw_status", "adjusted_status", "group_status",
    "adjusted_rank", "residual_df"] + [name for i in range(1, 6) for name in (f"q{i}_mean", f"q{i}_n")]


def _integer(value, minimum, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _date(value):
    if isinstance(value, (bool, int, float, np.number)):
        raise ValueError("forecast dates require date-only keys")
    try:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert(TIMEZONE).tz_localize(None)
        if pd.isna(stamp) or stamp != stamp.normalize():
            raise ValueError
        return stamp
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("forecast dates require valid date-only keys") from error


def _numeric(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def _true(value):
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _pearson(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if len(a) < 2:
        return float("nan")
    a, b = a - a.mean(), b - b.mean()
    # rank输入的OLS精确恒等式不能因浮点残差变成伪相关。
    if np.max(np.abs(a)) <= 1e-12 or np.max(np.abs(b)) <= 1e-12:
        return float("nan")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denominator, -1., 1.))


def _rank_ic(left, right):
    if left.nunique() < 2:
        return float("nan"), "constant_signal"
    if right.nunique() < 2:
        return float("nan"), "constant_label"
    return _pearson(left.rank(method="average", pct=True), right.rank(method="average", pct=True)), "ok"


def _industry(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    return None if text.upper() in {"", "UNKNOWN", "NONE", "NAN", "<NA>", "UNAVAILABLE"} else text


def diagnose_frame(frame, factor_id, *, value_col="value", date_col="forecast_date",
                   label_col="gross_return", industry_col="industry", cap_col="total_market_cap",
                   min_pairs=50, min_residual_df=20):
    """每期raw Spearman、同样本partial rank IC和五组毛标签均值。

    一次只分析一个horizon/cohort；选定因子后同symbol/date不得重复。
    可选status/matured/feature_status/feature_eligible参与有限X/Y共同准入；
    absent字段不代表完成了时点验收，调用方仍须使用已经验收的输入和隔离窗口。
    分组使用raw有效样本的ceil(average percentile rank*5)-1，不拆同值。
    小于min_pairs仍保留覆盖与描述组，IC不定义、group_status明示不足。
    调整样本还要求可见行业及正总市值，配对raw只用同一调整样本。
    """
    min_pairs = _integer(min_pairs, 2, "min_pairs")
    min_residual_df = _integer(min_residual_df, 1, "min_residual_df")
    if not isinstance(factor_id, str) or not factor_id.strip():
        raise ValueError("factor_id must be explicit")
    source = pd.DataFrame(frame).copy()
    required = {date_col, "symbol", value_col, label_col}
    if required.difference(source):
        raise ValueError("diagnostic frame is missing required columns")
    source[date_col] = source[date_col].map(_date)
    requested_dates = sorted(source[date_col].unique())
    if "factor_id" in source:
        source = source[source.factor_id.eq(factor_id)].copy()
    if source["symbol"].isna().any() or source["symbol"].astype(str).str.strip().eq("").any():
        raise ValueError("diagnostic security identity is missing")
    source["symbol"] = source.symbol.astype(str).str.strip().str.upper()
    if source.duplicated([date_col, "symbol"]).any():
        raise ValueError("duplicate security/date; select one factor/horizon/cohort first")
    groups = {day: rows for day, rows in source.groupby(date_col, sort=False)}
    output = []
    for day in requested_dates:
        rows = groups.get(day, source.iloc[:0]).copy()
        x, y = _numeric(rows[value_col]), _numeric(rows[label_col])
        usable = x.notna() & y.notna()
        for column in ("status", "feature_status"):
            if column in rows:
                usable &= rows[column].eq("ok")
        for column in ("matured", "feature_eligible"):
            if column in rows:
                usable &= rows[column].map(_true)
        x, y = x.loc[usable], y.loc[usable]
        count = len(x)
        result = dict(forecast_date=pd.Timestamp(day), factor_id=factor_id,
            n_requested=len(rows), n_pairs=count, n_adjusted=0, ic_raw=np.nan,
            ic_adjusted=np.nan, paired_raw_ic=np.nan, raw_status="insufficient_pairs",
            adjusted_status="missing_controls", group_status="ok" if count >= min_pairs else "insufficient_pairs",
            adjusted_rank=np.nan, residual_df=np.nan)
        if count >= min_pairs:
            result["ic_raw"], result["raw_status"] = _rank_ic(x, y)
        assignments = np.ceil(x.rank(method="average", pct=True) * 5).sub(1).clip(0, 4)
        for group in range(5):
            selected = y.loc[assignments.eq(group)]
            result[f"q{group+1}_n"] = len(selected)
            result[f"q{group+1}_mean"] = float(selected.mean()) if len(selected) else np.nan
        if industry_col in rows and cap_col in rows:
            industries = rows[industry_col].map(_industry)
            caps = _numeric(rows[cap_col])
            adjusted = usable & industries.notna() & caps.gt(0)
            a, b = _numeric(rows.loc[adjusted, value_col]), _numeric(rows.loc[adjusted, label_col])
            n = len(a)
            result["n_adjusted"] = n
            result["adjusted_status"] = "insufficient_pairs"
            if n >= min_pairs:
                result["paired_raw_ic"], _ = _rank_ic(a, b)
                industry = industries.loc[adjusted]
                categories = sorted(industry.unique())
                logcap = np.log(caps.loc[adjusted].to_numpy(float))
                scale = logcap.std(ddof=0)
                standardized = (logcap-logcap.mean())/scale if scale > 0 else np.zeros(n)
                controls = np.column_stack([np.ones(n)]
                    + [industry.eq(category).to_numpy(float) for category in categories[1:]]
                    + [standardized])
                ranks = np.column_stack([a.rank(method="average", pct=True), b.rank(method="average", pct=True)])
                coefficients, _, rank, _ = np.linalg.lstsq(controls, ranks, rcond=None)
                dof = n - int(rank)
                result.update(adjusted_rank=int(rank), residual_df=dof)
                if dof < min_residual_df:
                    result["adjusted_status"] = "insufficient_residual_df"
                else:
                    residual = ranks-controls@coefficients
                    correlation = _pearson(residual[:,0], residual[:,1])
                    result.update(ic_adjusted=correlation,
                                  adjusted_status="ok" if np.isfinite(correlation) else "constant_residual")
        output.append(result)
    result = pd.DataFrame(output, columns=PER_DATE_COLUMNS)
    result.attrs.update(factor_id=factor_id, group_basis="raw-finite-accepted-X-Y-cohort",
        temporal_acceptance="caller-responsibility; no independent time validation performed here",
        selection_performed=False, account_returns=False, multiplicity_adjusted=False)
    return result


def summarize_ic(series, *, block=3, replications=2000, seed=20261116):
    """日期等权IC均值及循环时间区块推断；显式NaN位置不压缩。

    block单位是已登记的20交易日观察间隔，3/6分别对应60/120交易日。
    传入序列须保留完整观察网格。每次抽若干循环块，截断到原长度；CI取未中心化
    均值2.5/97.5分位，null使用同一抽块中心化均值，双侧p含有限抽样+1修正。
    这只是一条已给定IC序列的推断，不涵盖选择过程，也未做完整试验家族校正。
    """
    block = _integer(block, 1, "block")
    replications = _integer(replications, 1, "replications")
    seed = _integer(seed, 0, "seed")
    values = pd.Series(series, copy=True)
    if isinstance(values.index, pd.DatetimeIndex) and (
            values.index.has_duplicates or not values.index.is_monotonic_increasing):
        raise ValueError("IC time-series index must be unique and increasing")
    array = _numeric(values).to_numpy(float)
    finite = np.isfinite(array)
    if (np.abs(array[finite]) > 1 + 1e-12).any():
        raise ValueError("IC values must lie in the correlation range [-1, 1]")
    count = int(finite.sum())
    mean = float(array[finite].mean()) if count else None
    result = dict(mean_ic=mean, ci95=[None,None], p_value=None, n_dates=len(array),
        n_finite=count, n_missing=len(array)-count, block_observations=block,
        replications=replications, finite_replications=0, seed=seed,
        status="undefined_inference", warnings=[], multiplicity_adjusted=False)
    if count < 2:
        result["warnings"].append("insufficient_finite_observation_dates")
        return result
    if len(array) < 2*block:
        result["warnings"].append("fewer_than_two_time_blocks")
        return result
    if np.ptp(array[finite]) <= 1e-12:
        result["warnings"].append("constant_ic_series")
        return result
    rng = np.random.default_rng(seed)
    starts = rng.integers(0,len(array),size=(replications, math.ceil(len(array)/block)))
    indices = ((starts[:,:,None]+np.arange(block))%len(array)).reshape(replications,-1)[:,:len(array)]
    samples = array[indices]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.divide(np.nansum(samples,axis=1),counts,
                      out=np.full(replications,np.nan),where=counts>0)
    valid = np.isfinite(means)
    result["finite_replications"] = int(valid.sum())
    if not valid.all():
        # undefined抽样不能按null=0偷偷计入分母，从而制造更小的p值。
        result["warnings"].append("bootstrap_draw_without_finite_ic")
        return result
    result.update(ci95=[float(value) for value in np.quantile(means,[.025,.975])],
        p_value=float((1+np.sum(np.abs(means-mean)>=abs(mean)))/(replications+1)),status="ok")
    return result
