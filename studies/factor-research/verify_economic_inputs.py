"""独立验收已生成的经济输入：完整网格、分区SHA、组件、四公式与实际依赖时点。

只读取显式面板、已接受income的financial/financial_lineage/context和更正时间表。
不导入经济builder或因子计算函数，不读取labels/Y，不认证发行人vintage及完整采集。
"""

import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parents[2]
TZ='Asia/Shanghai'
FIELDS=('total_assets','total_assets_lag4q','average_total_assets','operating_cashflow_ttm',
    'net_income_ttm','gross_profit_ttm','net_income_minus_cashflow_ttm','total_market_cap')
FACTORS={'asset_growth_yoy':('total_assets','total_assets_lag4q'),
    'gross_profit_to_assets':('gross_profit_ttm','total_assets'),
    'cashflow_yield_ttm':('operating_cashflow_ttm','total_market_cap'),
    'accruals_to_assets':('net_income_minus_cashflow_ttm','average_total_assets')}
ARTIFACTS={'inputs','factors','lineage','periods','context','raw_balancesheet','raw_cashflow'}
FAILURES=('unsupported_company_type','unrecoverable_disclosed_period','inconsistent_report_periods',
    'conflicting_versions','invalid_field','invalid_market_cap','missing_financial_metadata',
    'missing_statement_history','missing_income_history','missing_component','missing_field','missing_market_cap','not_available')


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):result.update(block)
    return result.hexdigest()


def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def row_id(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text())


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def inside(base,relative):
    path=(Path(base)/relative).resolve();require(path.is_relative_to(Path(base).resolve()),'artifact path escapes source');return path


@lru_cache(maxsize=65536)
def day(value):
    if value is None or pd.isna(value):return pd.NaT
    stamp=pd.Timestamp(str(value)) if isinstance(value,(int,np.integer)) else pd.Timestamp(value)
    if stamp.tzinfo is not None:stamp=stamp.tz_convert(TZ).tz_localize(None)
    return stamp.normalize()


@lru_cache(maxsize=65536)
def stamp(value):
    if value is None or pd.isna(value):return pd.NaT
    result=pd.Timestamp(value);return result.tz_localize(TZ) if result.tzinfo is None else result.tz_convert(TZ)


@lru_cache(maxsize=65536)
def eod(value):return day(value).tz_localize(TZ)+pd.Timedelta(days=1)-pd.Timedelta(nanoseconds=1)
def equal_time(a,b):return pd.isna(a) and pd.isna(b) or pd.notna(a) and pd.notna(b) and a==b
def same_time(a,b,message):require(equal_time(stamp(a),stamp(b)),message)
def same_day(a,b,message):require(equal_time(day(a),day(b)),message)
@lru_cache(maxsize=65536)
def parsed(value):return json.loads(value)
def sequence(value):return parsed(value) if isinstance(value,str) else list(value)


def numeric(value):
    if value is None or pd.isna(value) or isinstance(value,str) and not value.strip():return 'missing_field',None
    try:
        n=Decimal(str(value))
        return ('ok',n) if not isinstance(value,(bool,np.bool_)) and n.is_finite() and math.isfinite(float(n)) else ('invalid_field',None)
    except (InvalidOperation,ValueError,TypeError,OverflowError):return 'invalid_field',None


@lru_cache(maxsize=1024)
def code(value):
    s,n=numeric(value);return str(int(n)) if s=='ok' and n==n.to_integral_value() else ''


def near(actual,expected,message,*,scale=None):
    a=float(actual);b=float(expected);bound=max(abs(b),abs(float(scale or 0)))
    require(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-8+1e-10*bound,message)


def failure(statuses):
    bad=set(statuses)-{'ok'};return next((s for s in FAILURES if s in bad),sorted(bad)[0] if bad else 'ok')


def read_artifact(directory,artifact):
    path=inside(directory,artifact['path']);require(sha(path)==artifact['sha256'],'partition SHA mismatch')
    frame=pd.read_parquet(path)
    require(len(frame)==artifact['rows'] and sha(path)==artifact['sha256'],'partition rows/SHA changed during read')
    return frame


def grid(frame,symbol,days,date='observation_date',categories=None):
    keys=[date]+([] if categories is None else [categories[0]])
    require(frame.symbol.eq(symbol).all() and not frame.duplicated(keys).any(),'partition symbol/duplicate grid mismatch')
    require(set(pd.to_datetime(frame[date]))==set(days),'partition observation grid mismatch')
    require(len(frame)==len(days)*(1 if categories is None else len(categories[1])),'partition grid size mismatch')
    if categories:require(set(frame[categories[0]])==set(categories[1]),'partition factor identity mismatch')


def raw_identity_candidates(row,amount_fields):
    # Parquet may coerce JSON null/integral amounts to NaN/float. Enumerate only
    # those lossless scalar spellings; identities, dates and source refs stay exact.
    choices=[]
    for field in amount_fields:
        value=row[field]
        choices.append([None,float('nan')] if pd.isna(value) else [float(value),int(value)]
            if isinstance(value,(float,int)) and float(value).is_integer() else [value])
    return {row_id(dict(row,**dict(zip(amount_fields,values)))) for values in product(*choices)}


def raw_table(frame,table,symbol):
    field='total_assets' if table=='balancesheet' else 'n_cashflow_act';amounts=[field]+(['net_profit'] if table=='cashflow' else [])
    require(not frame.source_record_id.duplicated().any(),'duplicate raw source identity')
    rows=[];versions=defaultdict(list);notices=defaultdict(list)
    for raw in frame.to_dict('records'):
        require(raw['ts_code']==symbol[2:]+'.'+symbol[:2],'raw statement security mismatch')
        require(re.fullmatch('[0-9a-f]{64}:[0-9]+',raw['source_record_id']) is not None,'raw source record identity malformed')
        request=raw['source_record_id'].split(':')[0];ref=raw['source_ref']
        require(isinstance(ref,str) and re.fullmatch(
            '(?:cached-tushare-compatible|observed-default-page|observed-research-ann-window)/'+table+'/'+request+'(?:/[0-9a-f]{64})?',ref) is not None,
            'raw source reference/request identity mismatch')
        period=day(raw['end_date']);ann=day(raw['ann_date']);actual=day(raw['f_ann_date'])
        public=max(ann,actual) if pd.notna(actual) else ann;kind=code(raw['report_type'])
        require(kind in {'1','4','5'} and pd.notna(period) and pd.notna(ann) and period<=ann and period<=public,'raw statement timing/type invalid')
        row=dict(raw=raw,period=period,ann=ann,public=public,kind=kind,ids=raw_identity_candidates(raw,amounts),
            standard=period.strftime('%m%d') in {'0331','0630','0930','1231'})
        rows.append(row)
        if not row['standard']:continue
        versions[(period,public)].append(row)
        if kind=='1':notices[(period,ann)].append(row)
    grouped=defaultdict(list)
    for (period,public),items in versions.items():
        chosen=[r for r in items if r['kind']=='4'] or items
        values=[numeric(r['raw'][field]) for r in chosen]
        keys={(s,str(n.normalize()) if n is not None else '') for s,n in values}
        status=('unsupported_company_type' if any(code(r['raw']['comp_type'])!='1' for r in chosen) else
            'conflicting_versions' if len(keys)!=1 else values[0][0])
        value=float(values[0][1]) if status=='ok' else np.nan
        if status=='ok' and table=='balancesheet' and value<=0:status='invalid_field';value=np.nan
        grouped[period].append(dict(public=public,kind='+'.join(sorted({r['kind'] for r in chosen})),
            chosen=chosen,status=status,value=value))
    return dict(rows=rows,versions=grouped,notices=notices)


def statement_component(table,metadata,trace,period,current,observed,corrections):
    local=[v for v in metadata['versions'].get(period,[]) if v['public']<=observed]
    events=[e for e in corrections if e['statement']==table and day(e['end_date'])==period and day(e['ann_date'])<=observed]
    floors=[v['public'] for v in local if v['kind']=='4']+[day(e['ann_date']) for e in events]
    floor=max(floors) if floors else pd.NaT
    notice_dates=[ann for p,ann in metadata['notices'] if p==period and ann<=observed]
    notice=max(notice_dates) if notice_dates else pd.NaT
    eligible=[v for v in local if (pd.isna(notice) or v['public']>=notice)
        and (pd.isna(floor) or v['public']>=floor and v['kind']!='5')]
    selected=max(eligible,key=lambda v:v['public']) if eligible else None
    status=(selected['status'] if selected else 'missing_statement_history' if pd.isna(period) else
        'unrecoverable_disclosed_period' if pd.notna(floor) or pd.notna(notice) or period==current else 'missing_component')
    public=selected['public'] if selected else max([d for d in (floor,notice) if pd.notna(d)],default=pd.NaT)
    kind=selected['kind'] if selected else 'timing-only' if pd.notna(notice) or events else None
    require(trace.status==status,'statement component status mismatch')
    require((pd.isna(trace.selected_report_type) and kind is None) or trace.selected_report_type==kind,'statement selected version mismatch')
    same_day(trace.report_period,period,'statement component report period mismatch')
    same_day(trace.selected_public_date,public,'statement selected publication mismatch')
    require(sequence(trace.correction_sources)==[e['source_ref'] for e in events],'statement correction lineage mismatch')
    ids=set(sequence(trace.source_row_ids));refs=set(sequence(trace.source_refs))
    if selected:
        chosen=selected['chosen'];all_ids=set().union(*(r['ids'] for r in chosen))
        require(ids and ids<=all_ids and all(ids&r['ids'] for r in chosen),'statement lineage/raw row identity mismatch')
        require(refs=={r['raw']['source_ref'] for r in chosen},'statement lineage/raw source mismatch')
        require(period<=public<=observed,'future statement dependency')
    else:
        expected_ids={e.get('source_row_id') or row_id(e) for e in events};expected_refs={e['source_ref'] for e in events}
        if pd.notna(notice):
            for row in metadata['notices'][(period,notice)]:
                identity_row=dict(symbol=trace.symbol,end_date=period.strftime('%Y-%m-%d'),ann_date=notice.strftime('%Y-%m-%d'),
                    report_type='1',comp_type=code(row['raw']['comp_type']) or None)
                expected_ids.add(row_id(identity_row));expected_refs.add(row['raw']['source_ref'])
        require(ids==expected_ids and refs==expected_refs,'timing-only/missing lineage identity mismatch')
    return (selected['value'] if selected and status=='ok' else np.nan,status,eod(public) if selected else pd.NaT)


def verify_income(fin,rows,observed):
    """用已接受income组件独立重算本次实际会使用的净利/毛利及市值。"""
    components={r.component:r for r in rows};period=day(fin['known_disclosed_period']);checks=0
    roles=['current'] if pd.isna(period) or period.month==12 else ['current','prior_annual','prior_same_quarter']
    for field,needed in [('net_income_ttm',['net_income_ttm']),('gross_profit_ttm',['revenue_ttm','cogs_ttm'])]:
        if fin[field+'__status']!='ok':continue
        require(pd.notna(period) and all(role in components for role in roles),'income component grid missing')
        terms={name:[] for name in needed};times=[]
        for role in roles:
            row=components[role];p=period if role=='current' else pd.Timestamp(period.year-1,12,31) if role=='prior_annual' else period-pd.DateOffset(years=1)
            same_day(row.report_period,p,'income report component mismatch')
            states=read_json_value(row.field_statuses);values=read_json_value(row.field_values)
            require(row.evidence_kind=='recovered-income-version' and all(states.get(name)=='ok' for name in needed),'income dependency is not usable')
            require(sequence(row.source_row_ids) and sequence(row.source_refs),'income dependency lacks source identity')
            dates=[day(d) for d in sequence(row.source_ann_dates)+sequence(row.source_f_ann_dates)]
            require(dates and all(pd.notna(d) for d in dates),'income publication identity missing')
            public=max(dates);require(p<=public<=observed,'future income component dependency')
            same_day(row.selected_public_date,public,'income selected publication mismatch')
            same_time(row.selected_available_at,eod(public),'income component availability mismatch');times.append(eod(public))
            for name in needed:
                status,value=numeric(values.get(name));require(status=='ok','income component amount invalid');terms[name].append(value)
        calculated={name:(v[0] if len(v)==1 else v[0]+v[1]-v[2]) for name,v in terms.items()}
        value=calculated['net_income_ttm'] if field=='net_income_ttm' else calculated['revenue_ttm']-calculated['cogs_ttm']
        near(fin[field],value,'income component arithmetic mismatch',scale=max(abs(n) for v in terms.values() for n in v))
        same_time(fin[field+'__available_at'],max(times),'income actual dependency time mismatch');checks+=1
    if fin['total_market_cap__status']=='ok':
        require('market_cap' in components,'income market cap lineage missing');row=components['market_cap']
        values=read_json_value(row.field_values);states=read_json_value(row.field_statuses)
        require(row.evidence_kind=='market-cap' and states.get('total_market_cap')=='ok' and sequence(row.source_row_ids) and sequence(row.source_refs),'income market cap identity mismatch')
        near(fin['total_market_cap'],values['total_market_cap'],'income market cap amount mismatch')
        same_time(fin['total_market_cap__available_at'],row.selected_available_at,'income market cap dependency time mismatch')
        require(observed.tz_localize(TZ)+pd.Timedelta(hours=15)<=stamp(row.selected_available_at)<=eod(observed),'income market cap outside dated close batch');checks+=1
    return checks


def read_json_value(value):return parsed(value) if isinstance(value,str) else value


def derived(parts,operation):
    status=failure([r[1] for r in parts]);times=[r[2] for r in parts]
    at=max(times) if all(pd.notna(t) for t in times) else pd.NaT
    value=operation(*[r[0] for r in parts]) if status=='ok' else np.nan
    if status=='ok' and not math.isfinite(value):status='invalid_field';value=np.nan
    return value,status,at


def verify_partition(symbol,frames,source,financial_sha,notices,observations):
    inputs=frames['inputs'];days=pd.DatetimeIndex(inputs.observation_date)
    require(len(days)==observations and not days.hasnans and not days.has_duplicates and days.is_monotonic_increasing and days.equals(days.normalize()),'invalid observation grid')
    for name,date in [('inputs','observation_date'),('periods','observation_date'),('context','forecast_date')]:grid(frames[name],symbol,days,date)
    grid(frames['factors'],symbol,days,'forecast_date',('factor_id',FACTORS))
    for name,date in [('financial','observation_date'),('context','forecast_date')]:grid(source[name],symbol,days,date)
    require(frames['context'].equals(source['context'][frames['context'].columns].reset_index(drop=True)),'source context differs')
    lineage=frames['lineage'];require(lineage.symbol.eq(symbol).all() and not lineage.duplicated(['observation_date','statement','component']).any()
        and set(pd.to_datetime(lineage.observation_date))==set(days),'economic lineage grid mismatch')
    initial_lineage=source['financial_lineage'];require(initial_lineage.symbol.eq(symbol).all() and not initial_lineage.duplicated(['observation_date','component']).any()
        and set(pd.to_datetime(initial_lineage.observation_date))==set(days),'income lineage grid mismatch')
    raw={table:raw_table(frames['raw_'+table],table,symbol) for table in ('balancesheet','cashflow')}
    traces={d:g for d,g in lineage.groupby('observation_date',sort=False)}
    income_traces={d:list(g.itertuples(index=False)) for d,g in initial_lineage.groupby('observation_date',sort=False)}
    financings=source['financial'].set_index('observation_date');periods=frames['periods'].set_index('observation_date')
    contexts=frames['context'].set_index('forecast_date');factors=frames['factors'].set_index(['forecast_date','factor_id'])
    counts=Counter();field_counts={f:Counter() for f in FIELDS};factor_counts={f:Counter() for f in FACTORS}
    for r in inputs.to_dict('records'):
        observed=r['observation_date'];fin=financings.loc[observed].to_dict();fin['observation_date']=observed
        decision=observed.tz_localize(TZ)+pd.Timedelta(days=1);same_time(r['decision_at'],decision,'input decision time mismatch')
        known=[day(fin['known_disclosed_period'])]
        for table in raw.values():
            known += [x['period'] for x in table['rows'] if x['standard']
                and (x['public']<=observed or x['kind']=='1' and x['ann']<=observed)]
        known += [day(e['end_date']) for e in notices if day(e['ann_date'])<=observed]
        current=max([p for p in known if pd.notna(p)],default=pd.NaT)
        require(pd.isna(current) or current<=observed,'future known fiscal period')
        same_day(r['known_disclosed_period'],current,'stale known economic period')
        same_day(periods.loc[observed,'known_disclosed_period'],current,'period partition known fiscal mismatch')
        same_day(periods.loc[observed,'income_disclosed_period'],fin['known_disclosed_period'],'income disclosed period mismatch')
        prior=current-pd.DateOffset(years=1) if pd.notna(current) else pd.NaT
        cash_periods=[('current',current)]+([('prior_annual',pd.Timestamp(current.year-1,12,31)),('prior_same_quarter',prior)] if pd.notna(current) and current.month!=12 else [])
        local={(t.statement,t.component):t for t in traces[observed].itertuples(index=False)}
        expected_roles={('balancesheet','current'),('balancesheet','lag4q')}|{('cashflow',name) for name,_ in cash_periods}|{('income',f) for f in ('net_income_ttm','gross_profit_ttm','total_market_cap')}
        require(set(local)==expected_roles,'economic component role grid mismatch')
        components={}
        for table,role,p in [('balancesheet','current',current),('balancesheet','lag4q',prior)]+[('cashflow',role,p) for role,p in cash_periods]:
            components[(table,role)]=statement_component(table,raw[table],local[(table,role)],p,current,observed,notices);counts['statement_components']+=1
        expected={'total_assets':components[('balancesheet','current')],'total_assets_lag4q':components[('balancesheet','lag4q')]}
        expected['average_total_assets']=derived([expected['total_assets'],expected['total_assets_lag4q']],lambda a,b:a/2+b/2)
        expected['operating_cashflow_ttm']=derived([components[('cashflow',role)] for role,_ in cash_periods],lambda *v:v[0] if len(v)==1 else v[0]+v[1]-v[2])
        counts['income_dependency_checks']+=verify_income(fin,income_traces[observed],observed)
        ir=dict(fin,symbol=symbol,source_ref='accepted-initial-income/'+financial_sha)
        for field in ('net_income_ttm','gross_profit_ttm','total_market_cap'):
            state=fin[field+'__status'];at=stamp(fin[field+'__available_at']);status,value=numeric(fin[field])
            if state=='ok' and field!='total_market_cap' and day(fin['known_disclosed_period'])!=current:state='inconsistent_report_periods'
            if state=='ok' and (pd.isna(at) or at>eod(observed)):state='not_available';at=pd.NaT
            if state=='ok' and field=='total_market_cap' and at<observed.tz_localize(TZ)+pd.Timedelta(hours=15):state='invalid_market_cap'
            if state=='ok' and (status!='ok' or field=='total_market_cap' and value<=0):state='invalid_field'
            expected[field]=(float(value) if state=='ok' else np.nan,state,at)
            trace=local[('income',field)];require(trace.status==state and sequence(trace.source_refs)==[ir['source_ref']]
                and sequence(trace.source_row_ids)==[row_id(ir)] and not sequence(trace.correction_sources),'economic accepted income identity mismatch')
            same_day(trace.report_period,None if field=='total_market_cap' else fin['known_disclosed_period'],'economic income report period mismatch')
            # Mixed date-only/tz-aware lineage is encoded by Arrow as naive UTC
            # microseconds for income; the authoritative input times retain ns.
            stored=pd.Timestamp(trace.selected_public_date) if pd.notna(trace.selected_public_date) else pd.NaT
            dtype=lineage.selected_public_date.dtype
            unit=dtype.unit if isinstance(dtype,pd.DatetimeTZDtype) else np.datetime_data(dtype)[0]
            require(unit in {'ns','us'},'unsupported lineage timestamp precision')
            expected_stored=(at.floor(unit) if isinstance(dtype,pd.DatetimeTZDtype)
                else at.tz_convert('UTC').tz_localize(None).floor(unit)) if pd.notna(at) else pd.NaT
            require(equal_time(stored,expected_stored),'economic income lineage publication codec mismatch')
        expected['net_income_minus_cashflow_ttm']=derived([expected['net_income_ttm'],expected['operating_cashflow_ttm']],lambda a,b:a-b)
        for field,(value,state,at) in expected.items():
            require(r[field+'__status']==state,'economic input status mismatch');field_counts[field][state]+=1
            same_time(r[field+'__available_at'],at,'economic actual dependency time mismatch')
            if state=='ok':near(r[field],value,'economic input component arithmetic mismatch');require(pd.notna(at) and at<=eod(observed),'future economic input dependency')
            else:require(pd.isna(r[field]),'unusable economic input retains value')
        for factor,(a,b) in FACTORS.items():
            f=factors.loc[(observed,factor)];left,right=expected[a],expected[b]
            state=failure([left[1],right[1]]);at=max(left[2],right[2]) if pd.notna(left[2]) and pd.notna(right[2]) else pd.NaT
            value=left[0]/right[0]-(1 if factor=='asset_growth_yoy' else 0) if state=='ok' and right[0]>0 else np.nan
            if state=='ok' and not math.isfinite(value):state='invalid_field'
            if state=='ok' and (pd.isna(at) or at>decision):state='not_available'
            if not bool(contexts.loc[observed,'ordinary_a_share']):state='unsupported_instrument_units';at=pd.NaT
            require(f.status==state,'factor status differs from actual dependencies');factor_counts[factor][state]+=1
            same_time(f.decision_at,decision,'factor decision time mismatch');same_time(f.available_at,at,'factor actual dependency time mismatch')
            if state=='ok':near(f.value,value,'independent economic formula mismatch');counts['ok_factor_cells']+=1
            else:require(pd.isna(f.value),'unusable factor retains value')
    return days,counts,field_counts,factor_counts


def verify(directory,*,initial,acceptance,corrections):
    directory,initial,acceptance,corrections=map(Path,(directory,initial,acceptance,corrections))
    summary_path=directory/'summary.json';summary_sha=sha(summary_path);summary=read_json(summary_path)
    binding_path=directory/'input-binding.json';binding_sha=sha(binding_path);binding=read_json(binding_path)
    initial_sha=sha(initial/'summary.json');accepted_sha=sha(acceptance);original=read_json(initial/'summary.json');accepted=read_json(acceptance)
    versions=summary['versions'];verifier_sha=sha(Path(__file__));correction_sha=sha(corrections);notices=read_json(corrections)['notices']
    require(summary['status']=='complete-full-request-grid-source-diagnostic','economic input source is not terminal-complete')
    require(summary['run_signature']==identity(versions) and binding==dict(run_signature=summary['run_signature'],versions=versions),'economic input binding mismatch')
    require(initial_sha==versions['initial_summary_sha256'] and accepted_sha==versions['initial_acceptance_sha256']
        and accepted['passed'] is True and accepted['summary_sha256']==initial_sha
        and original['run_signature']==accepted['run_signature']==versions['initial_run_signature'],'accepted initial source summary mismatch')
    require(identity(notices)==versions['correction_notices_sha256'],'correction source binding mismatch')
    partitions=summary['partitions'];symbols=[p['symbol'] for p in partitions];source={p['symbol']:p for p in original['partitions']}
    require(len(symbols)==len(set(symbols))==summary['requested_symbols'] and set(symbols)==set(source)
        and len(source)==original['requested_symbols'],'full requested symbol grid mismatch')
    require(summary['observations']==original['observations']==accepted['scope']['observations']
        and len(symbols)==accepted['scope']['requested_symbols'] and summary['observation_grid']==original['observation_grid'],'source observation grid mismatch')
    totals=Counter(ok_factor_cells=0);field_counts={f:Counter() for f in FIELDS};factor_counts={f:Counter() for f in FACTORS};days=None
    for number,p in enumerate(partitions,1):
        symbol=p['symbol'];require(set(p['artifacts'])==ARTIFACTS,'economic partition artifact set mismatch')
        frames={k:read_artifact(directory,a) for k,a in p['artifacts'].items()}
        source_artifacts=source[symbol]['artifacts']
        finance={k:read_artifact(initial,source_artifacts[k]) for k in ('financial','financial_lineage','context')}
        try:
            observed,counts,fields,factors=verify_partition(symbol,frames,finance,source_artifacts['financial']['sha256'],
                [n for n in notices if n.get('symbol',n.get('ts_code','')) in {symbol,symbol[2:]+'.'+symbol[:2]}],summary['observations'])
        except ValueError as error:raise ValueError(symbol+': '+str(error)) from error
        require(days is None or observed.equals(days),'cross-symbol observation grid mismatch');days=observed
        totals.update(counts);totals.update(checked_partition_files=len(frames),checked_source_partition_files=3,
            input_rows=len(frames['inputs']),factor_cells=len(frames['factors']),lineage_rows=len(frames['lineage']),
            retained_raw_statement_rows=len(frames['raw_balancesheet'])+len(frames['raw_cashflow']))
        for f,c in fields.items():field_counts[f].update(c)
        for f,c in factors.items():factor_counts[f].update(c)
        if number%100==0:print(json.dumps(dict(status='verifying-economic-inputs',completed_symbols=number,total_symbols=len(symbols))),flush=True)
    require(days is not None and days[0]==pd.Timestamp(summary['observation_grid']['first']) and days[-1]==pd.Timestamp(summary['observation_grid']['last']), 'declared observation endpoints mismatch')
    require(totals['input_rows']==summary['input_rows']==len(symbols)*len(days) and totals['factor_cells']==summary['factor_rows']==len(symbols)*len(days)*4
        and totals['lineage_rows']==summary['lineage_rows'],'economic total request grid mismatch')
    require({k:dict(v) for k,v in field_counts.items()}==summary['input_field_status_counts'],'input field status census mismatch')
    require({k:dict(v) for k,v in factor_counts.items()}==summary['factor_status_counts'],'factor status census mismatch')
    require(sha(summary_path)==summary_sha and sha(binding_path)==binding_sha and sha(initial/'summary.json')==initial_sha
        and sha(acceptance)==accepted_sha and sha(corrections)==correction_sha and sha(Path(__file__))==verifier_sha,'source changed during independent verification')
    return dict(passed=True,status='passed-input-arithmetic-time-and-grid',run_signature=summary['run_signature'],summary_sha256=summary_sha,
        input_binding_sha256=binding_sha,verifier_sha256=verifier_sha,finished_at_utc=datetime.now(timezone.utc).isoformat(),
        requested_symbols=len(symbols),observations=len(days),**totals,ok_by_factor={k:v['ok'] for k,v in factor_counts.items()},
        source_summaries=dict(initial_summary_sha256=initial_sha,initial_acceptance_sha256=accepted_sha,correction_source_sha256=correction_sha),
        read_label_tables=False,computed_ic=False,computed_models=False,computed_strategy_returns=False,
        complete_financial_versions_certified=False,full_financial_history_certified=False,
        scope='given generated grid, retained raw identity, supplied component versions, arithmetic and causal dependency times only',
        limitations=['不认证发行人首版、完整更正历史或采集完整性；income依赖复核以已接受的组件lineage为来源。',
            '原始JSON金额经Parquet发生的null/NaN与整值float编码差异仅作有限等价身份匹配；不变更金额或日期。'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--input',type=Path)
    parser.add_argument('--initial',type=Path);parser.add_argument('--acceptance',type=Path)
    parser.add_argument('--corrections',type=Path,default=Path(__file__).parent/'inputs/economic-correction-notices.json')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='independent-economic-input-verification-plan',read_label_tables=False,network_performed=False)));return 0
    if any(p is None for p in (args.input,args.initial,args.acceptance,args.output)):raise ValueError('explicit frozen input/source/acceptance/output paths required')
    output=args.output.resolve()
    require(not any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in (args.input,args.initial)), 'verification output overlaps frozen input')
    output.mkdir(parents=True,exist_ok=True)
    try:result=verify(args.input,initial=args.initial,acceptance=args.acceptance,corrections=args.corrections)
    except (ValueError,KeyError,TypeError,OSError,AttributeError,IndexError,InvalidOperation) as error:
        write_json(output/'acceptance.json',dict(passed=False,status='failed-independent-economic-input-verification',
            reason=str(error),read_label_tables=False,computed_ic=False,computed_models=False,computed_strategy_returns=False))
        raise
    write_json(output/'acceptance.json',result)
    print(json.dumps(result,ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
