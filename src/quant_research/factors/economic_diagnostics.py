"""四项经济输入的条件秩信息诊断；残差仅供标签分析，不能作为预测输入。"""

import numpy as np
import pandas as pd

from .diagnostics import _date, _industry, _integer, _numeric, _pearson, _rank_ic, _true


OLD_FACTORS = ('amount_level_20', 'amount_cv_20', 'turnover_level_20', 'turnover_cv_20',
               'amihud_20', 'return_20', 'return_63', 'return_252', 'momentum_252_skip20',
               'volatility_63', 'earnings_yield_ttm', 'sales_yield_ttm',
               'operating_profit_yield_ttm', 'operating_margin_ttm', 'gross_margin_ttm',
               'net_margin_ttm')
CONDITIONAL_COLUMNS = ['forecast_date', 'factor_id', 'n_requested', 'n_pairs', 'ic_conditional',
    'paired_raw_ic', 'status', 'control_columns', 'control_rank', 'rank_deficient',
    'residual_df', 'signal_residual_norm', 'label_residual_norm']


def conditional_rank_ic(frame, factor_id, *, min_pairs=50, min_residual_df=20):
    """同截面秩对旧16、行业和规模残差化后的Pearson相关。

    所有秩均在同一有限且标签已成熟的配对截面计算，仅用于诊断。OLS采用最小
    二乘投影；系数不唯一时仍报告有效矩阵秩和n-rank，绝不称完整参数可识别。
    X或Y被控制空间解释时保留undefined，不将浮点尾差计算成IC。
    """
    min_pairs = _integer(min_pairs, 2, 'min_pairs')
    min_residual_df = _integer(min_residual_df, 1, 'min_residual_df')
    source = pd.DataFrame(frame).copy()
    required = {'symbol', 'forecast_date', 'value', 'gross_return', 'industry',
                'total_market_cap', *OLD_FACTORS}
    if required.difference(source):
        raise ValueError('conditional diagnostic lacks declared controls')
    source['forecast_date'] = source.forecast_date.map(_date)
    if source.duplicated(['symbol', 'forecast_date']).any():
        raise ValueError('duplicate conditional security/date')
    if source.symbol.isna().any():
        raise ValueError('missing conditional security identity')
    results = []
    for day, rows in source.groupby('forecast_date', sort=True):
        numeric = rows[['value', 'gross_return', 'total_market_cap', *OLD_FACTORS]].apply(_numeric)
        industries = rows.industry.map(_industry)
        usable = numeric.notna().all(axis=1) & numeric.total_market_cap.gt(0) & industries.notna()
        for field in ('status', 'feature_status'):
            if field in rows:
                usable &= rows[field].eq('ok')
        for field in ('matured', 'feature_eligible'):
            if field in rows:
                usable &= rows[field].map(_true)
        selected = numeric.loc[usable]
        count = len(selected)
        result = dict(forecast_date=day, factor_id=factor_id, n_requested=len(rows),
            n_pairs=count, ic_conditional=np.nan, paired_raw_ic=np.nan,
            status='insufficient_pairs', control_columns=np.nan, control_rank=np.nan,
            rank_deficient=False, residual_df=np.nan, signal_residual_norm=np.nan,
            label_residual_norm=np.nan)
        if count >= min_pairs:
            result['paired_raw_ic'], _ = _rank_ic(selected.value, selected.gross_return)
            industry = industries.loc[usable]
            categories = sorted(industry.unique())
            logcap = np.log(selected.total_market_cap.to_numpy(float))
            scale = logcap.std(ddof=0)
            standardized = (logcap - logcap.mean()) / scale if scale > 0 else np.zeros(count)
            old_ranks = selected[list(OLD_FACTORS)].rank(method='average', pct=True).to_numpy(float)
            controls = np.column_stack([np.ones(count)]
                + [industry.eq(c).to_numpy(float) for c in categories[1:]]
                + [standardized, old_ranks])
            ranked = selected[['value', 'gross_return']].rank(method='average', pct=True).to_numpy(float)
            coefficients, _, rank, _ = np.linalg.lstsq(controls, ranked, rcond=None)
            dof = count - int(rank)
            residual = ranked - controls @ coefficients
            signal_norm = float(np.linalg.norm(residual[:, 0]))
            label_norm = float(np.linalg.norm(residual[:, 1]))
            result.update(control_columns=controls.shape[1], control_rank=int(rank),
                rank_deficient=int(rank) < controls.shape[1], residual_df=dof,
                signal_residual_norm=signal_norm, label_residual_norm=label_norm)
            if dof < min_residual_df:
                result['status'] = 'insufficient_residual_df'
            elif np.max(np.abs(residual[:, 0] - residual[:, 0].mean())) <= 1e-12:
                result['status'] = 'signal_spanned_by_controls'
            elif np.max(np.abs(residual[:, 1] - residual[:, 1].mean())) <= 1e-12:
                result['status'] = 'label_spanned_by_controls'
            else:
                value = _pearson(residual[:, 0], residual[:, 1])
                result.update(ic_conditional=value,
                    status='ok' if np.isfinite(value) else 'constant_residual')
        results.append(result)
    output = pd.DataFrame(results, columns=CONDITIONAL_COLUMNS)
    output.attrs.update(prediction_input=False, account_returns=False,
        coefficient_identification='effective rank reported; no full-rank assumption',
        temporal_acceptance='caller supplies accepted prior-X and mature labels')
    return output
