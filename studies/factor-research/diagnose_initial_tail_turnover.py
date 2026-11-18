"""首批16旧训练X的原方向双尾目标变化；不读Y、不计算交易成本或收益。"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
START,END=pd.Timestamp('2018-01-02'),pd.Timestamp('2020-12-31')
EXPECTED_RUN='ed166ffe4a8b7801b7894e68205854d29cead8fda26b4d505af5c1635379a33d'
KEYS=['forecast_date','symbol']
FORBIDDEN={'gross_return','label_start','label_end','matured','horizon'}
COLUMNS={'features':KEYS+['factor_id','value','feature_status','feature_eligible','available_at','decision_at'],
         'context':KEYS+['ordinary_a_share','historical_member','cohort_eligible','common16_feature_eligible']}
PARTS=('half_l1_pool_boundary','half_l1_eligibility_boundary','half_l1_common_visible')


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def tail_snapshot(values,base,visible,tail,*,observation_present=True):
    require(tail in {'Q1','Q5'},'raw tail must be Q1 or Q5')
    values=pd.Series(values,copy=True,dtype=float)
    require(not values.index.has_duplicates,'duplicate security in tail snapshot')
    base=set(base);eligible=base & set(visible)
    selected=values.reindex(sorted(eligible))
    require(np.isfinite(selected).all(),'visible X contains a nonfinite/missing value')
    status='ok'
    if not observation_present:status='observation_missing'
    elif len(selected)<2:status='insufficient_visible'
    elif selected.nunique()<2:status='constant_signal'
    weights=None;n_tail=0
    if status=='ok':
        # average rank is an integer/half-integer. Integer ceiling implements
        # ceil(average_percentile_rank*5)-1 without splitting ties at boundaries.
        twice_rank=(selected.rank(method='average')*2).astype('int64')
        group=((twice_rank*5+2*len(selected)-1)//(2*len(selected))-1).clip(0,4)
        names=list(selected.index[group.eq(0 if tail=='Q1' else 4)])
        n_tail=len(names)
        if not names:status='empty_tail'
        else:weights={symbol:Fraction(1,n_tail) for symbol in names}
    return dict(status=status,n_base=len(base),n_visible=len(eligible),n_unique=int(selected.nunique()),n_tail=n_tail,
        weights=weights,base=base,eligible=eligible,values=selected,observation_present=observation_present)


def _distance(left,right):
    return sum((abs(right.get(s,Fraction(0))-left.get(s,Fraction(0))) for s in set(left)|set(right)),Fraction(0))/2


def transition(previous,current,tail):
    result=dict(status='ok',half_l1=None,half_l1_exact=None,entries=None,exits=None,overlap=None,
        n_base_previous=None,n_base_current=current['n_base'],n_visible_previous=None,n_visible_current=current['n_visible'],
        n_common_visible=None,common_restricted_half_l1=None,common_restricted_half_l1_exact=None,
        common_restricted_status='not_evaluated',common_restricted_entries=None,common_restricted_exits=None,common_restricted_overlap=None)
    for part in PARTS:result[part]=None;result[part+'_exact']=None
    if previous is None:result['status']='first_observation';return result
    result.update(n_base_previous=previous['n_base'],n_visible_previous=previous['n_visible'])
    if not current['observation_present']:result['status']='current_observation_missing';return result
    if not previous['observation_present']:result['status']='previous_observation_missing';return result
    common=previous['eligible'] & current['eligible'];result['n_common_visible']=len(common)
    if current['status']!='ok':result['status']='current_'+current['status'];return result
    if previous['status']!='ok':result['status']='previous_'+previous['status'];return result
    before,after=previous['weights'],current['weights']
    parts={key:Fraction(0) for key in PARTS}
    for symbol in set(before)|set(after):
        change=abs(after.get(symbol,Fraction(0))-before.get(symbol,Fraction(0)))/2
        if (symbol in previous['base']) != (symbol in current['base']):category=PARTS[0]
        elif (symbol in previous['eligible']) != (symbol in current['eligible']):category=PARTS[1]
        else:
            require(symbol in common,'tail member lacks both eligibility and boundary attribution');category=PARTS[2]
        parts[category]+=change
    total=_distance(before,after)
    require(sum(parts.values(),Fraction(0))==total,'exact half-L1 decomposition failed')
    result.update(half_l1=float(total),half_l1_exact=str(total),entries=len(set(after)-set(before)),
        exits=len(set(before)-set(after)),overlap=len(set(before)&set(after)),n_common_visible=len(common))
    for key,value in parts.items():result[key]=float(value);result[key+'_exact']=str(value)
    restricted_before=tail_snapshot(previous['values'],common,common,tail)
    restricted_after=tail_snapshot(current['values'],common,common,tail)
    if restricted_before['status']!='ok':result['common_restricted_status']='previous_'+restricted_before['status']
    elif restricted_after['status']!='ok':result['common_restricted_status']='current_'+restricted_after['status']
    else:
        a,b=restricted_before['weights'],restricted_after['weights'];distance=_distance(a,b)
        result.update(common_restricted_status='ok',common_restricted_half_l1=float(distance),common_restricted_half_l1_exact=str(distance),
            common_restricted_entries=len(set(b)-set(a)),common_restricted_exits=len(set(a)-set(b)),common_restricted_overlap=len(set(a)&set(b)))
    return result


def analyze(features,context,factor_ids,dates):
    f,c=features.copy(),context.copy();dates=pd.DatetimeIndex(dates)
    require(not FORBIDDEN.intersection(f) and not FORBIDDEN.intersection(c),'tail diagnostics accept X only')
    require(dates.is_monotonic_increasing and not dates.has_duplicates and dates.tz is None
        and len(dates)>0 and dates.min()>=START and dates.max()<=END,'registered old-training observation grid required')
    require(not f.duplicated(KEYS+['factor_id']).any() and not c.duplicated(KEYS).any(),'duplicate X identity')
    require(set(f.factor_id)==set(factor_ids) and set(f.forecast_date)<=set(dates) and set(c.forecast_date)<=set(dates),
        'unregistered factor or observation in old-training X')
    finite=np.isfinite(pd.to_numeric(f.value,errors='coerce'))
    eligible=f.feature_status.eq('ok') & finite & pd.to_datetime(f.available_at,utc=True).le(pd.to_datetime(f.decision_at,utc=True))
    require(f.feature_eligible.eq(eligible).all(),'X feature eligibility differs from value/status/visibility')
    require(c.cohort_eligible.eq(c.ordinary_a_share & c.historical_member).all(),'historical ordinary base mismatch')
    values=f.pivot(index=KEYS,columns='factor_id',values='value').reindex(columns=factor_ids)
    visible=f.assign(_visible=eligible).pivot(index=KEYS,columns='factor_id',values='_visible').reindex(columns=factor_ids)
    context_index=c.set_index(KEYS)
    require(values.index.equals(context_index.sort_index().index),'feature/context identity grid mismatch')
    complete=visible.eq(True).all(axis=1)
    require(context_index.common16_feature_eligible.reindex(complete.index).eq(complete).all(),'common16 pure-X eligibility mismatch')
    snapshots,changes=[],[]
    for cohort in ('own','common16'):
        for factor in factor_ids:
            previous={tail:None for tail in ('Q1','Q5')}
            for i,day in enumerate(dates):
                present=day in c.forecast_date.values
                day_c=c.loc[c.forecast_date.eq(day)].set_index('symbol')
                base=set(day_c.index[day_c.cohort_eligible.eq(True)])
                day_values=values.xs(day,level='forecast_date')[factor] if present else pd.Series(dtype=float)
                mask=(visible.xs(day,level='forecast_date')[factor].eq(True) if cohort=='own' else
                    complete.xs(day,level='forecast_date')) if present else pd.Series(dtype=bool)
                available=set(mask.index[mask])
                for tail in ('Q1','Q5'):
                    snap=tail_snapshot(day_values,base,available,tail,observation_present=present)
                    identity=dict(forecast_date=day,cohort=cohort,factor_id=factor,tail=tail)
                    snapshots.append(dict(identity,**{key:snap[key] for key in ['status','n_base','n_visible','n_unique','n_tail']}))
                    result=transition(previous[tail],snap,tail)
                    changes.append(dict(identity,previous_forecast_date=dates[i-1] if i else pd.NaT,**result))
                    previous[tail]=snap
    return pd.DataFrame(snapshots),pd.DataFrame(changes)


def read_training_x(directory,item,name):
    require(name in COLUMNS,'only features/context X artifacts may be read')
    directory=Path(directory).resolve();path=(directory/item['path']).resolve()
    require(path.is_relative_to(directory) and path.name==name+'.parquet','X artifact path is not canonical')
    require(sha(path)==item['sha256'] and pq.ParquetFile(path).metadata.num_rows==item['rows'],'accepted X partition identity mismatch')
    dataset=ds.dataset(path,format='parquet',partitioning=None);kind=dataset.schema.field('forecast_date').type
    where=(ds.field('forecast_date')>=pa.scalar(START.to_pydatetime(),type=kind)) & (ds.field('forecast_date')<=pa.scalar(END.to_pydatetime(),type=kind))
    frame=dataset.to_table(columns=COLUMNS[name],filter=where).to_pandas()
    require(sha(path)==item['sha256'],'X partition changed during old-training read')
    return frame


def load_training_x(directory):
    directory=Path(directory);summary_path=directory/'summary.json';acceptance_path=directory/'acceptance.json'
    summary=json.loads(summary_path.read_text());accepted=json.loads(acceptance_path.read_text());contract=json.loads((HERE/'evaluation-contract.json').read_text())
    hashes=dict(summary_sha256=sha(summary_path),acceptance_sha256=sha(acceptance_path),
        verifier_sha256=sha(HERE/'verify_initial_panel.py'),contract_sha256=sha(HERE/'evaluation-contract.json'))
    require(summary.get('run_signature')==EXPECTED_RUN and accepted.get('run_signature')==EXPECTED_RUN
        and accepted.get('passed') is True and accepted.get('summary_sha256')==hashes['summary_sha256']
        and accepted.get('verifier_sha256')==hashes['verifier_sha256']
        and summary['versions']['evaluation_contract_sha256']==hashes['contract_sha256'],
        'immutable independently accepted initial X required')
    names=contract['catalog']['factor_ids']
    require(summary['requested_symbols']==1403 and summary['observations']==107
        and len(summary['partitions'])==1403 and len(set(summary['factors']))==16
        and summary['factors']==names,'complete initial16 input identity required')
    features,contexts=[],[];symbols=set();dates=None
    for part in summary['partitions']:
        require(part['symbol'] not in symbols,'duplicate initial symbol partition');symbols.add(part['symbol'])
        f=read_training_x(directory,part['artifacts']['features'],'features')
        c=read_training_x(directory,part['artifacts']['context'],'context')
        actual=pd.DatetimeIndex(sorted(c.forecast_date.unique()))
        require((dates is None or actual.equals(dates)) and f.symbol.eq(part['symbol']).all()
            and c.symbol.eq(part['symbol']).all() and len(c)==len(actual)
            and len(f)==len(actual)*16,'old-training X partition grid mismatch')
        dates=actual;features.append(f);contexts.append(c)
    require(sha(summary_path)==hashes['summary_sha256'] and sha(acceptance_path)==hashes['acceptance_sha256'],
        'initial proof/header changed during X read')
    return names,dates,pd.concat(features,ignore_index=True),pd.concat(contexts,ignore_index=True),hashes


def run(directory,output):
    directory,output=Path(directory),Path(output)
    require(not (output.resolve().is_relative_to(directory.resolve()) or directory.resolve().is_relative_to(output.resolve())),
        'diagnostic output overlaps immutable X input')
    names,dates,features,context,bindings=load_training_x(directory)
    snapshots,changes=analyze(features,context,names,dates)
    require(len(snapshots)==len(changes)==len(names)*2*2*len(dates),'all factor/cohort/tail/date cells must remain')
    for row in changes.loc[changes.status.eq('ok')].to_dict('records'):
        require(sum((Fraction(row[key+'_exact']) for key in PARTS),Fraction(0))==Fraction(row['half_l1_exact']),
            'published exact half-L1 terms do not close')
    summaries=[]
    for (cohort,factor,tail),rows in changes.groupby(['cohort','factor_id','tail']):
        valid=rows.loc[rows.status.eq('ok')];restricted=rows.loc[rows.common_restricted_status.eq('ok')]
        summaries.append(dict(cohort=cohort,factor_id=factor,tail=tail,requested_dates=len(rows),
            finite_transitions=len(valid),undefined_transitions=len(rows)-len(valid),
            mean_half_l1=float(valid.half_l1.mean()) if len(valid) else None,
            median_half_l1=float(valid.half_l1.median()) if len(valid) else None,
            mean_entries=float(valid.entries.mean()) if len(valid) else None,
            mean_exits=float(valid.exits.mean()) if len(valid) else None,
            finite_common_restricted_transitions=len(restricted),
            mean_common_restricted_half_l1=float(restricted.common_restricted_half_l1.mean()) if len(restricted) else None))
    output.mkdir(parents=True,exist_ok=True)
    tables={'tail-snapshots.csv':snapshots,'tail-transitions.csv':changes,'tail-turnover-summary.csv':pd.DataFrame(summaries)}
    for name,frame in tables.items():frame.to_csv(output/name,index=False)
    result=dict(status='completed-old-training-X-only-target-change-description',input_run_signature=EXPECTED_RUN,input_bindings=bindings,
        period=dict(start=str(START.date()),end=str(END.date())),observation_dates=len(dates),factor_ids=names,
        snapshot_cells=len(snapshots),transition_cells=len(changes),transition_status_counts=changes.status.value_counts().to_dict(),
        snapshot_status_counts=snapshots.status.value_counts().to_dict(),all_exact_decompositions_closed=True,
        read_label_tables=False,new_economic_y_read=False,changed_signs_representatives_or_models=False,
        previous_partial_evidence='Existing initial16 inner-validation comparison fit_audit retains sign-oriented own top20 average turnover/transition counts; not overwritten or used for new selection.',
        rules=dict(tails='Raw unsigned X only; average-rank ties preserved; ceil(rank percentile*5)-1, Q1/Q5 separately equal weighted.',
            changes='Adjacent registered20-session observation targets; half-L1 with exact rational decomposition into pool-boundary, eligibility-boundary and common-visible-symbol weight changes.',
            common_view='Independently rerank each date on the two-date visible intersection and reconstruct each tail. Separate descriptive view; not additive to full-target changes and not causal attribution.',
            undefined='First observation, missing date, insufficient/constant X or empty tail is undefined; no bridging, no empty-tail cash liquidation.'),
        limitations=['Pure-X tail groups differ from prior valid-Y-conditioned gross-return groups.',
            'Target changes contain no price drift, orders, execution or fees; neither actual turnover nor a transaction-cost lower bound.',
            'Common-visible weight changes in the additive partition include normalization/cutpoint effects; they are not pure ranking changes.',
            'Own and common16 feature coverage can change. Historical800 and input-vintage limitations remain; no capital admission filter.',
            'All16/each cohort/both raw tails retained. No p-value search, annualization, return or investment adoption conclusion.'],
        source=dict(kind='local-reference',files=['studies/factor-research/diagnose_initial_tail_turnover.py']),
        artifacts_sha256={name:sha(output/name) for name in tables})
    (output/'tail-turnover-diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ['status','observation_dates','snapshot_cells','transition_cells','transition_status_counts','read_label_tables']}))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'data/quant-research/experiments/factor-research'
    parser.add_argument('--input',type=Path,default=base/'initial-panel')
    parser.add_argument('--output',type=Path,default=base/'initial-training-tail-turnover')
    args=parser.parse_args();run(args.input,args.output)


if __name__=='__main__':main()
