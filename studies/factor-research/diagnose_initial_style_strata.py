"""首批16旧训练期的行业、市值、成交额分层与仅X描述性暴露；不重选模型。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
START = pd.Timestamp('2018-01-02')
END = pd.Timestamp('2020-12-31')
CUTOFF = pd.Timestamp('2021-01-01', tz='Asia/Shanghai')
EXPECTED_RUN = 'ed166ffe4a8b7801b7894e68205854d29cead8fda26b4d505af5c1635379a33d'
KEYS = ['symbol', 'forecast_date']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def training_filter(dataset):
    kind = dataset.schema.field('forecast_date').type
    return ((ds.field('forecast_date') >= pa.scalar(START.to_pydatetime(), type=kind))
            & (ds.field('forecast_date') <= pa.scalar(END.to_pydatetime(), type=kind)))


def read_training(path, columns):
    dataset = ds.dataset(path, format='parquet', partitioning=None)
    return dataset.to_table(columns=columns, filter=training_filter(dataset)).to_pandas()


def read_training_labels(path):
    """先读训练期元数据；gross_return单独严格限定h20与成熟边界。"""
    dataset = ds.dataset(path, format='parquet', partitioning=None)
    base = training_filter(dataset) & (ds.field('horizon') == 20)
    columns = KEYS + ['decision_at', 'label_end', 'matured', 'status']
    metadata = dataset.to_table(columns=columns, filter=base).to_pandas()
    cutoff = pa.scalar(CUTOFF.to_pydatetime(), type=dataset.schema.field('label_end').type)
    values = dataset.to_table(columns=KEYS + ['gross_return'],
        filter=base & (ds.field('label_end') < cutoff)).to_pandas()
    result = metadata.merge(values, on=KEYS, how='left', validate='one_to_one')
    mature_time = pd.to_datetime(result.label_end, utc=True).lt(CUTOFF)
    result['matured'] = result.matured.eq(True) & mature_time
    result.loc[~mature_time, 'status'] = 'not_matured'
    result.loc[~mature_time, 'gross_return'] = np.nan
    return result


def accepted_values(features):
    f = features.copy()
    usable = (f.feature_status.eq('ok') & np.isfinite(pd.to_numeric(f.value, errors='coerce'))
              & pd.to_datetime(f.available_at, utc=True).le(pd.to_datetime(f.decision_at, utc=True)))
    if not f.feature_eligible.eq(usable).all():
        raise ValueError('feature eligibility disagrees with accepted value/time/status')
    f['value'] = pd.to_numeric(f.value, errors='coerce').where(usable)
    return f


def industry_key(values):
    values = values.astype('string').str.strip()
    bad = values.isna() | values.str.upper().isin(['', 'UNKNOWN', 'NONE', 'NAN', '<NA>', 'UNAVAILABLE'])
    return values.where(~bad, 'unknown').astype(str)


def three_bins(values):
    values = pd.to_numeric(values, errors='coerce')
    values = values.where(np.isfinite(values) & values.gt(0))
    ranks = values.rank(method='average', pct=True)
    bins = np.ceil(ranks * 3).sub(1).clip(0, 2)
    return bins.map({0.: 'low', 1.: 'middle', 2.: 'high'}).fillna('unknown')


def make_strata(context, features):
    """全历史普通成员的当期X分层先于common16及Y；同值不拆分。"""
    c = context.loc[context.cohort_eligible.eq(True)].copy()
    if c.duplicated(KEYS).any():
        raise ValueError('duplicate context identity')
    amount = accepted_values(features.loc[features.factor_id.eq('amount_level_20')])
    if amount.duplicated(KEYS).any():
        raise ValueError('duplicate amount identity')
    c = c.merge(amount[KEYS + ['value']].rename(columns={'value':'amount20_value'}),
                on=KEYS, how='left', validate='one_to_one')
    c['industry'] = industry_key(c.industry)
    c['size'] = c.groupby('forecast_date').total_market_cap.transform(three_bins)
    c['amount20'] = c.groupby('forecast_date').amount20_value.transform(three_bins)
    return pd.concat([c[KEYS].assign(partition=name, stratum=c[name])
                      for name in ('industry', 'size', 'amount20')], ignore_index=True)


def rank_corr(left, right):
    a = pd.to_numeric(left, errors='coerce')
    b = pd.to_numeric(right, errors='coerce')
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a.loc[finite], b.loc[finite]
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan, len(a)
    return float(a.rank(method='average').corr(b.rank(method='average'))), len(a)


def raw_stats(rows, min_pairs=50):
    x = pd.to_numeric(rows.value, errors='coerce')
    y = pd.to_numeric(rows.gross_return, errors='coerce')
    visible = rows.feature_eligible.eq(True) & np.isfinite(x)
    usable = visible & np.isfinite(y) & rows.status.eq('ok') & rows.matured.eq(True)
    x, y = x.loc[usable], y.loc[usable]
    result = dict(n_requested=len(rows), n_feature=int(visible.sum()), n_pairs=len(x),
                  ic=np.nan, status='insufficient_pairs')
    if len(x) >= min_pairs:
        if x.nunique() < 2:
            result['status'] = 'constant_signal'
        elif y.nunique() < 2:
            result['status'] = 'constant_label'
        else:
            result.update(ic=rank_corr(x, y)[0], status='ok')
    groups = np.ceil(x.rank(method='average', pct=True) * 5).sub(1).clip(0, 4)
    for group in range(5):
        selected = y.loc[groups.eq(group)]
        result[f'q{group+1}_n'] = len(selected)
        result[f'q{group+1}_mean'] = float(selected.mean()) if len(selected) else np.nan
    result['q5_minus_q1'] = result['q5_mean'] - result['q1_mean']
    return result


def x_exposure(rows):
    """未定向raw因子：规模/成交额秩相关、未调整行业dummy R²，仅用X。"""
    x = rows.value.where(rows.feature_eligible.eq(True))
    cap = pd.to_numeric(rows.total_market_cap, errors='coerce')
    amount = pd.to_numeric(rows.amount20_value, errors='coerce')
    size_corr, size_n = rank_corr(x, cap.where(cap.gt(0)))
    amount_corr, amount_n = rank_corr(x, amount.where(amount.gt(0)))
    industry = industry_key(rows.industry)
    selected = np.isfinite(x) & industry.ne('unknown')
    ranks = x.loc[selected].rank(method='average', pct=True)
    categories = industry.loc[selected]
    n, k = len(ranks), categories.nunique()
    r2, status = np.nan, 'insufficient_pairs'
    if n >= 2:
        if ranks.nunique() < 2:
            status = 'constant_signal'
        elif k < 2:
            status = 'single_industry'
        elif n <= k:
            status = 'no_residual_degrees_of_freedom'
        else:
            fitted = ranks.groupby(categories).transform('mean')
            denominator = float(((ranks-ranks.mean())**2).sum())
            r2 = float(np.clip(1-float(((ranks-fitted)**2).sum())/denominator, 0., 1.))
            status = 'ok'
    return dict(n_feature=int(np.isfinite(x).sum()), size_rank_corr=size_corr, size_n=size_n,
                size_status='ok' if np.isfinite(size_corr) else 'undefined_constant_or_insufficient_pairs',
                amount20_rank_corr=amount_corr, amount20_n=amount_n,
                amount20_status='ok' if np.isfinite(amount_corr) else 'undefined_constant_or_insufficient_pairs',
                industry_r2=r2, industry_n=n, industry_categories=k, industry_status=status)


def diagnose(features, context, labels, strata, *, factor_ids, min_pairs=50):
    f = accepted_values(features)
    if f.duplicated(KEYS + ['factor_id']).any():
        raise ValueError('duplicate factor identity')
    c = context.loc[context.cohort_eligible.eq(True)].copy()
    a = f.loc[f.factor_id.eq('amount_level_20'), KEYS + ['value']].rename(columns={'value':'amount20_value'})
    c = c.merge(a, on=KEYS, how='left', validate='one_to_one')
    joined = f.merge(c, on=KEYS, how='inner', validate='many_to_one', suffixes=('', '_context'))
    if 'decision_at_context' in joined:
        if not joined.decision_at.eq(joined.decision_at_context).all():
            raise ValueError('context and feature decision identities differ')
    # Future labels never participate in stratum assignments or exposure calculations.
    if labels.duplicated(KEYS).any():
        raise ValueError('duplicate training labels')
    y = labels[KEYS + ['gross_return', 'status', 'matured']]
    joined = joined.merge(y, on=KEYS, how='left', validate='many_to_one')
    universe = {'industry': sorted(set(strata.loc[strata.partition.eq('industry'), 'stratum']) | {'unknown'}),
                'size': ['low', 'middle', 'high', 'unknown'],
                'amount20': ['low', 'middle', 'high', 'unknown']}
    dates = sorted(c.forecast_date.unique())
    partitions = {name: rows for name, rows in strata.groupby('partition')}
    output, exposures = [], []
    for cohort in ('own', 'common16'):
        cohort_rows = joined if cohort == 'own' else joined.loc[joined.common16_feature_eligible.eq(True)]
        for factor_id in factor_ids:
            factor = cohort_rows.loc[cohort_rows.factor_id.eq(factor_id)]
            by_date = {day: rows for day, rows in factor.groupby('forecast_date')}
            for day in dates:
                rows = by_date.get(day, factor.iloc[:0])
                exposures.append(dict(forecast_date=pd.Timestamp(day),cohort=cohort,factor_id=factor_id,
                                      **x_exposure(rows)))
            for partition, assignment in partitions.items():
                rows = factor.merge(assignment, on=KEYS, how='left', validate='many_to_one')
                groups = {(day, group): value for (day, group), value
                          in rows.groupby(['forecast_date', 'stratum'], sort=False)}
                for day in dates:
                    for group in universe[partition]:
                        selected = groups.get((day, group), rows.iloc[:0])
                        output.append(dict(forecast_date=pd.Timestamp(day),cohort=cohort,
                            factor_id=factor_id,partition=partition,stratum=group,
                            **raw_stats(selected, min_pairs)))
    return pd.DataFrame(output), pd.DataFrame(exposures)


def load_inputs(input_dir):
    input_dir = Path(input_dir)
    summary = json.loads((input_dir/'summary.json').read_text())
    acceptance = json.loads((input_dir/'acceptance.json').read_text())
    manifest = json.loads((HERE/'results/2026-11-16__initial16-training__historical800/manifest.json').read_text())
    if (summary.get('run_signature') != EXPECTED_RUN or summary.get('requested_symbols') != 1403
            or summary.get('observations') != 107 or acceptance.get('passed') is not True
            or acceptance.get('summary_sha256') != digest(input_dir/'summary.json')
            or acceptance.get('verifier_sha256') != digest(HERE/'verify_initial_panel.py')
            or manifest['input_summary_sha256'] != digest(input_dir/'summary.json')
            or manifest['acceptance_sha256'] != digest(input_dir/'acceptance.json')
            or manifest['evaluation_contract_sha256'] != digest(HERE/'evaluation-contract.json')):
        raise ValueError('old training input identity is not independently accepted')
    features, contexts, labels = [], [], []
    for partition in summary['partitions']:
        paths = {}
        for name in ('features', 'context', 'labels'):
            item = partition['artifacts'][name]
            path = input_dir/item['path']
            if input_dir.resolve() not in path.resolve().parents or digest(path) != item['sha256']:
                raise ValueError('accepted training partition identity changed')
            paths[name] = path
        features.append(read_training(paths['features'], None))
        contexts.append(read_training(paths['context'], KEYS + ['decision_at','cohort_eligible',
            'common16_feature_eligible','industry','total_market_cap']))
        labels.append(read_training_labels(paths['labels']))
    return summary, pd.concat(features,ignore_index=True), pd.concat(contexts,ignore_index=True), pd.concat(labels,ignore_index=True)


def run(input_dir, output):
    summary, features, contexts, labels = load_inputs(input_dir)
    factor_ids = json.loads((HERE/'evaluation-contract.json').read_text())['catalog']['factor_ids']
    if set(features.factor_id) != set(factor_ids):
        raise ValueError('all registered initial factors must remain present')
    strata = make_strata(contexts, features)
    daily, exposures = diagnose(features, contexts, labels, strata, factor_ids=factor_ids)
    keys = ['cohort','factor_id','partition','stratum']
    summaries = daily.groupby(keys, sort=True).agg(
        n_dates=('forecast_date','size'), n_finite_ic=('ic','count'),mean_ic=('ic','mean'),
        mean_gross_q5_minus_q1=('q5_minus_q1','mean'),n_finite_spread=('q5_minus_q1','count'),
        requested=('n_requested','sum'), feature_rows=('n_feature','sum'),pairs=('n_pairs','sum')).reset_index()
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    for name, frame in [('style-strata-per-date.csv',daily),('style-strata-summary.csv',summaries),
                        ('x-style-exposures-per-date.csv',exposures)]:
        frame.to_csv(output/name,index=False)
    result = dict(status='completed-old-training-descriptive-supplement',period=dict(
        start=str(START.date()),end=str(END.date()),label_end_strictly_before=CUTOFF.isoformat()),
        input_run_signature=summary['run_signature'],input_summary_sha256=digest(Path(input_dir)/'summary.json'),
        evaluation_contract_sha256=digest(HERE/'evaluation-contract.json'),
        factor_ids=factor_ids,cohorts=['own','common16'],horizon=20,min_ic_pairs=50,
        dates=daily.forecast_date.nunique(),strata_rows=len(daily),exposure_rows=len(exposures),
        rules=dict(strata='Contemporaneous pre-common16 historical ordinary members; no outcome filter. Industry categories plus unknown; positive market cap and visible positive amount20 use three average-rank bins, preserving ties. All empty/unknown requested groups retained.',
            group_returns='Within each date/cohort/stratum, raw unsigned factor quintiles use average percentile ranks and equal-weight gross labels; no borrow, execution, cost or account claim.',
            exposure='X only: pairwise Spearman rank correlations with positive cap and amount20, and unadjusted R-squared of factor percentile ranks on industry dummies; category count and sample counts retained.',
            maturity='Label metadata retained on training h20; gross_return read only for label_end strictly before cutoff.'),
        restrictions=['Description of already consumed2018-2020 training history; no new factor selection, signs, model or strategy changes.',
            'Amount20 is a liquidity proxy, not spread/depth. Industry R-squared is not adjusted for category count and is not a complete risk model.',
            'No p-values or multiple-comparison search; stratum means do not establish conditional alpha.',
            'Historical CSI800/B-grade vintage limits remain; no full-A or final funding conclusion.'],
        new_economic_y_read=False,outer_y_read=False,selection_performed=False,
        source=dict(kind='local-reference',files=['studies/factor-research/diagnose_initial_style_strata.py']),
        artifacts_sha256={name:digest(output/name) for name in [
            'style-strata-per-date.csv','style-strata-summary.csv','x-style-exposures-per-date.csv']})
    (output/'style-strata-diagnostics.json').write_text(json.dumps(plain(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','dates','strata_rows','exposure_rows','new_economic_y_read','outer_y_read']}))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'data/quant-research/experiments/factor-research/initial-panel')
    parser.add_argument('--output',type=Path,default=ROOT/'data/quant-research/experiments/factor-research/initial-training-style-strata')
    args=parser.parse_args();run(args.input,args.output)


if __name__ == '__main__':
    main()
