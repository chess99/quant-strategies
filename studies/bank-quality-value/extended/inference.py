"""银行拓展研究的开发期选优、共同区块重采样和多重比较。

这里只处理已通过账户验收的收益序列，不读取输入缓存或输出源码快照。
统计推断是对已观察历史的近似诊断，不恢复真正前瞻样本外。
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd


DEVELOPMENT = ("2019-02-22", "2021-12-31")
EVALUATION_START = "2022-01-01"
BENCHMARKS = ("SH512800__none", "SH512890__none")
BLOCK = 63
RESAMPLES = 2000
SEED = 20261113


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _candidate_reason(name, result):
    if not isinstance(result, Mapping):
        return "not_result_mapping"
    if result.get("error") or result.get("valid") is False:
        return "error_or_invalid_result"
    status = result.get("status")
    if status is not None and status not in {"ok", "valid", "completed", "success"}:
        return "non_success_status"
    scenario = result.get("scenario")
    if not isinstance(scenario, Mapping) or not scenario.get("selector"):
        return "not_bank_selection_experiment"
    if scenario.get("etf") or str(name).startswith(("SH512800__", "SH512890__")):
        return "etf_control"
    if scenario.get("fixed_exposure") is not None:
        return "fixed_exposure_control"
    if scenario.get("robustness") or scenario.get("diagnostic"):
        return "predeclared_robustness_or_diagnostic"
    if scenario.get("selector") == "equal":
        return "equal_weight_control"
    if not isinstance(result.get("development"), Mapping):
        return "missing_development_metrics"
    return None


def _select(results):
    candidates, eligible, exclusions = [], [], {}
    for name, result in sorted(results.items()):
        reason = _candidate_reason(name, result)
        if reason:
            exclusions[name] = reason
            continue
        candidates.append(name)
        dev = result["development"]
        exposure, sharpe = dev.get("average_exposure"), dev.get("sharpe")
        if not _finite(exposure) or float(exposure) < .25:
            exclusions[name] = "development_exposure_below_25_percent_or_missing"
            continue
        if not _finite(sharpe):
            exclusions[name] = "nonfinite_development_sharpe"
            continue
        turnover = dev.get("turnover", 0.)
        turnover = float(turnover) if _finite(turnover) else float("inf")
        eligible.append((-float(sharpe), turnover, name))
    winner = sorted(eligible)[0][2] if eligible else None
    selection = {"winner": winner, "period": list(DEVELOPMENT),
        "criterion": "development Sharpe; mean equity exposure >=25%; ties: lower turnover, then name",
        "eligible_count": len(eligible), "family_candidate_count": len(candidates),
        "development_ranking": [row[2] for row in sorted(eligible)],
        "exclusions": exclusions,
        "locked_after_development": True,
        "history_status": "retrospective historical validation; later history already observed"}
    return candidates, selection


def _validated_returns(name, curve):
    required = {"trade_date", "daily_return", "total_value"}
    if not required.issubset(curve.columns):
        raise ValueError(f"{name}: curve missing columns {sorted(required-set(curve.columns))}")
    data = curve[list(required)].copy()
    data["trade_date"] = pd.to_datetime(data.trade_date, errors="raise").dt.normalize()
    data = data.sort_values("trade_date")
    if data.trade_date.isna().any() or data.trade_date.duplicated().any():
        raise ValueError(f"{name}: invalid or duplicated trade_date")
    nav = pd.to_numeric(data.total_value, errors="raise").to_numpy(dtype=float)
    returns = pd.to_numeric(data.daily_return, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError(f"{name}: total_value must be finite and positive")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError(f"{name}: daily_return must be finite and greater than -1")
    if len(data) > 1 and np.max(np.abs(nav[1:]/nav[:-1]-1-returns[1:])) > 1e-7:
        raise ValueError(f"{name}: daily_return does not reconcile to total_value")
    return pd.Series(returns, index=pd.DatetimeIndex(data.trade_date), name=name)


def _joint_returns(names, curves):
    series = []
    for name in names:
        if name not in curves:
            raise ValueError(f"eligible result lacks account curve: {name}")
        series.append(_validated_returns(name, curves[name]))
    data = pd.concat(series, axis=1, join="inner").dropna()
    return data.loc[EVALUATION_START:]


def _bootstrap_means(values, *, block=BLOCK, samples=RESAMPLES, seed=SEED):
    """共同循环区块索引，用区块累计和计算均值，避免展开B×N×策略数组。"""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n, width = values.shape
    if n < block or block < 1 or samples < 1000:
        raise ValueError("block bootstrap requires enough observations and >=1000 samples")
    complete, remainder = divmod(n, block)
    extended = np.concatenate([values, values[:block]], axis=0)
    cumulative = np.vstack([np.zeros((1, width)), extended.cumsum(axis=0)])
    block_sums = cumulative[block:block+n]-cumulative[:n]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(samples, complete+bool(remainder)))
    totals = block_sums[starts[:, :complete]].sum(axis=1)
    if remainder:
        short_sums = cumulative[remainder:remainder+n]-cumulative[:n]
        totals += short_sums[starts[:, -1]]
    return totals/n


def _family_test(candidates, curves):
    meta = {"benchmark": "SH512890__none", "period": [EVALUATION_START, None],
        "method": "centered circular block bootstrap; fixed bootstrap-SE studentization; single-step max-t",
        "block_trading_days": BLOCK, "bootstrap_samples": RESAMPLES, "seed": SEED,
        "alternative": "candidate daily arithmetic mean return exceeds benchmark",
        "shared_block_indices_for_all_candidates": True,
        "interval_units": "annualized arithmetic mean difference (252 times daily mean), not CAGR difference",
        "approximation": "dependent-return bootstrap approximation; no exact finite-sample or nonstationary guarantee",
        "candidates": {}}
    if not candidates:
        return {**meta, "status": "no_bank_candidates", "observations": 0}
    data = _joint_returns(candidates+["SH512890__none"], curves)
    meta["period"] = [str(data.index.min().date()), str(data.index.max().date())] if len(data) else [EVALUATION_START, None]
    meta["observations"] = len(data)
    if len(data) < 2*BLOCK:
        return {**meta, "status": "insufficient_history"}
    differences = data[candidates].to_numpy()-data[["SH512890__none"]].to_numpy()
    means = differences.mean(axis=0)
    draws = _bootstrap_means(differences)
    standard_errors = draws.std(axis=0, ddof=1)
    nondegenerate = standard_errors > 1e-14
    centered_t = np.zeros_like(draws)
    centered_t[:, nondegenerate] = ((draws[:, nondegenerate]-means[nondegenerate])
                                  /standard_errors[nondegenerate])
    maximum_t = centered_t[:, nondegenerate].max(axis=1) if nondegenerate.any() else np.zeros(RESAMPLES)
    absolute_maximum_t = np.abs(centered_t[:, nondegenerate]).max(axis=1) if nondegenerate.any() else np.zeros(RESAMPLES)
    critical = float(np.quantile(absolute_maximum_t, .95))
    meta["simultaneous_two_sided_95_critical_value"] = critical
    for j, name in enumerate(candidates):
        mean, se = float(means[j]), float(standard_errors[j])
        point = {"annualized_mean_difference": mean*252,
                 "daily_mean_difference": mean, "bootstrap_standard_error_daily": se,
                 "raw_95_interval_annualized_mean_difference": (np.quantile(draws[:, j], [.025, .975])*252).tolist()}
        if nondegenerate[j]:
            observed_t = mean/se
            raw = (1+np.sum(centered_t[:, j] >= observed_t))/(RESAMPLES+1)
            adjusted = (1+np.sum(maximum_t >= observed_t))/(RESAMPLES+1)
            point.update(status="estimated", studentized_statistic=observed_t,
                         raw_p_one_sided=float(raw), adjusted_p_one_sided=float(adjusted),
                         simultaneous_95_interval_annualized_mean_difference=[
                             (mean-critical*se)*252, (mean+critical*se)*252])
        else:
            # 完全相同收益不是显著优势；非零常数差没有可识别的随机标准误。
            zero_difference = abs(mean) <= 1e-14
            point.update(status="identical_returns" if zero_difference else "degenerate_standard_error",
                         studentized_statistic=None,
                         raw_p_one_sided=1. if zero_difference else None,
                         adjusted_p_one_sided=1. if zero_difference else None,
                         simultaneous_95_interval_annualized_mean_difference=[mean*252, mean*252])
        meta["candidates"][name] = point
    return {**meta, "status": "estimated"}


def _hac_alpha(strategy, benchmark):
    if np.std(benchmark) < 1e-14:
        return {"status": "degenerate_benchmark"}
    try:
        import statsmodels.api as sm
    except ImportError:
        return {"status": "statsmodels_unavailable"}
    fit = sm.OLS(strategy, sm.add_constant(benchmark, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": 20})
    interval = np.asarray(fit.conf_int())[0]*252
    return {"status": "estimated", "hac_lags": 20, "risk_free_return": 0.,
            "arithmetic_annualized_alpha": float(fit.params[0]*252),
            "beta": float(fit.params[1]), "alpha_t": float(fit.tvalues[0]),
            "alpha_p_two_sided_unadjusted": float(fit.pvalues[0]),
            "alpha_95_interval_annualized": interval.tolist(),
            "interpretation": "diagnostic linear exposure adjustment; not proof of bank-specific alpha"}


def _locked_winner(winner, curves):
    if winner is None:
        return None
    data = _joint_returns([winner, *BENCHMARKS], curves)
    output = {"winner": winner, "period": [EVALUATION_START, None],
              "block_trading_days": BLOCK, "bootstrap_samples": RESAMPLES,
              "winner_not_reselected_on_evaluation": True,
              "observations": len(data), "comparisons": {}}
    if len(data) < 2*BLOCK:
        return {**output, "status": "insufficient_history"}
    output["period"] = [str(data.index[0].date()), str(data.index[-1].date())]
    years = (data.index[-1]-data.index[0]).days/365.25
    logs = np.log1p(data.to_numpy())
    annualized = np.expm1(logs.sum(axis=0)/years)
    means = _bootstrap_means(logs, seed=SEED+1)
    sampled_cagr = np.expm1(means*len(data)/years)
    for j, benchmark in enumerate(BENCHMARKS, 1):
        delta = sampled_cagr[:, 0]-sampled_cagr[:, j]
        estimate = {"strategy_cagr": float(annualized[0]), "benchmark_cagr": float(annualized[j]),
            "cagr_difference": float(annualized[0]-annualized[j]),
            "cagr_difference_95_interval": np.quantile(delta, [.025, .975]).tolist(),
            "resampled_positive_fraction_diagnostic": float(np.mean(delta > 1e-12)),
            "probability_warning": "resampling diagnostic, not probability of future outperformance",
            "interval_warning": "paired percentile interval for the development-locked rule; not selection-adjusted",
            "hac20_alpha": _hac_alpha(data[winner].to_numpy(), data[benchmark].to_numpy())}
        output["comparisons"][benchmark] = estimate
    return {**output, "status": "estimated"}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def analyze_results(results, curves):
    """对已完成的全部实验统一检验，不读取文件或改变开发期锁定规则。"""
    candidates, selection = _select(results)
    return _json_safe({"selection": selection,
        "family_test": _family_test(candidates, curves),
        "locked_winner": _locked_winner(selection["winner"], curves),
        "scope": "Historical diagnostics: selector and timing remain combined unless separately controlled",
        "limitations": ["Later periods were already observed; this is not untouched out-of-sample evidence.",
                        "Block bootstrap assumes sufficiently stable dependence and is an approximation.",
                        "Max-t family includes all bank selection rules, even low-exposure rules ineligible to win.",
                        "ETF/equal-weight/fixed-exposure controls and program failures are not optimization winners."]})
