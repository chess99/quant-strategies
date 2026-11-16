"""资产/现金流的因果快照及四个经济公式；不改写已冻结的income或首批16输入。

正式合并三表按同一最新已知标准报告期对齐；资产为时点数，现金流为累计数。
原报恢复与已知更正分开：更正后的金额缺失时不继续使用已失效的原值。
本模块验证给定版本的时间选择与算术，不认证供应商完整vintage，不释放收益统计。
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
import pandas as pd

from . import financial as fin
from .features import FactorPanel


TABLE_FIELDS={'balancesheet':'total_assets','cashflow':'n_cashflow_act'}
INCOME_FIELDS=('net_income_ttm','gross_profit_ttm','total_market_cap')
FIELDS=('total_assets','total_assets_lag4q','average_total_assets','operating_cashflow_ttm',
        'net_income_ttm','gross_profit_ttm','net_income_minus_cashflow_ttm','total_market_cap')
FACTOR_INPUTS={'asset_growth_yoy':('total_assets','total_assets_lag4q'),
    'gross_profit_to_assets':('gross_profit_ttm','total_assets'),
    'cashflow_yield_ttm':('operating_cashflow_ttm','total_market_cap'),
    'accruals_to_assets':('net_income_minus_cashflow_ttm','average_total_assets')}
FAILURES=('unsupported_company_type','unrecoverable_disclosed_period','inconsistent_report_periods',
    'conflicting_versions','invalid_field','invalid_market_cap','missing_financial_metadata',
    'missing_statement_history','missing_income_history','missing_component','missing_field',
    'missing_market_cap','not_available')


def failure(statuses):
    bad={s for s in statuses if s!='ok'}
    return next((s for s in FAILURES if s in bad),sorted(bad)[0] if bad else 'ok')


@dataclass(frozen=True)
class Version:
    period: pd.Timestamp
    public: pd.Timestamp
    kind: str
    value: object
    status: str
    row_ids: tuple
    source_refs: tuple

    @property
    def available_at(self):return fin._end_of_day(self.public)


def statement_versions(rows,table,symbols):
    field=TABLE_FIELDS[table];groups=defaultdict(list);ignored=Counter();outside=[]
    for raw in rows:
        symbol=fin._symbol(raw.get('ts_code',raw.get('symbol')))
        if raw.get('ts_code') is not None and raw.get('symbol') is not None and fin._symbol(raw['symbol'])!=symbol:
            raise ValueError('statement security identities disagree')
        if symbol not in symbols:ignored['outside_requested_symbols']+=1;continue
        kind=fin._type_code(raw.get('report_type'))
        if kind not in {'1','4','5'}:ignored['unsupported_report_type']+=1;continue
        try:
            ann=fin._day(raw.get('ann_date'),'ann_date',raw_api_date=True)
            period=fin._day(raw.get('end_date'),'end_date',raw_api_date=True)
            f_ann=raw.get('f_ann_date')
            absent=f_ann is None or f_ann is pd.NA or isinstance(f_ann,str) and f_ann=='' or pd.isna(f_ann)
            actual=ann if absent else fin._day(f_ann,'f_ann_date',raw_api_date=True)
        except ValueError as error:raise ValueError('unresolved statement timing requires input repair') from error
        public=max(ann,actual)
        if period>ann or period>public:raise ValueError('statement timing precedes completed fiscal period')
        if not fin._standard_period(period):
            outside.append(fin._out_of_scope_identity(raw,symbol,period,ann,actual=actual,public=public));continue
        groups[(symbol,period,public)].append(raw)
    output=defaultdict(list)
    for (symbol,period,public),group in groups.items():
        # 同日明确调整版优先；同优先原版金额冲突按字段阻断。
        best=max(2 if fin._type_code(r['report_type'])=='4' else 1 for r in group)
        chosen=[r for r in group if (2 if fin._type_code(r['report_type'])=='4' else 1)==best]
        if any(fin._type_code(r.get('comp_type'))!='1' for r in chosen):status,value='unsupported_company_type',None
        elif len({fin._numeric_key(r.get(field)) for r in chosen})!=1:status,value='conflicting_versions',None
        else:status,value=fin._numeric(chosen[0].get(field))
        if status=='ok' and table=='balancesheet' and value<=0:status,value='invalid_field',None
        output[symbol].append(Version(period,public,'+'.join(sorted({fin._type_code(r['report_type']) for r in chosen})),
            value,status,tuple(sorted({fin._row_id(r) for r in chosen})),fin._sources(chosen,'source_ref')))
    for versions in output.values():versions.sort(key=lambda r:(r.public,r.period))
    return output,dict(ignored),outside


def correction_records(rows,symbols):
    allowed={'statement','symbol','ts_code','end_date','ann_date','fields','source_ref','source_row_id'}
    output=defaultdict(list)
    for raw in fin._records(rows):
        if set(raw)-allowed:raise ValueError('correction notice must be timing-only, with no amounts or recovery dates')
        table=raw.get('statement')
        if table not in TABLE_FIELDS or raw.get('fields')!=[TABLE_FIELDS[table]] or not raw.get('source_ref'):
            raise ValueError('correction notice requires an explicit statement field and source')
        symbol=fin._symbol(raw.get('symbol',raw.get('ts_code')))
        if raw.get('ts_code') is not None and raw.get('symbol') is not None and fin._symbol(raw['ts_code'])!=symbol:
            raise ValueError('correction security identities disagree')
        if symbol not in symbols:continue
        period=fin._day(raw.get('end_date'),'correction period',raw_api_date=True)
        public=fin._day(raw.get('ann_date'),'correction publication',raw_api_date=True)
        if not fin._standard_period(period) or period>public:raise ValueError('invalid correction period/timing')
        identity=raw.get('source_row_id')
        if identity is not None and (not isinstance(identity,str) or not identity.strip()):
            raise ValueError('correction source identity must be explicit metadata')
        output[(table,symbol,period)].append(dict(public=public,source_ref=raw['source_ref'],
            source_row_id=identity or fin._row_id(raw)))
    return output


def income_frame(frame,requested,observed):
    frame=pd.DataFrame(frame).copy()
    if frame.empty:return {}
    if {'symbol','observation_date','known_disclosed_period'}-set(frame):
        raise ValueError('income snapshots require observation and known fiscal period metadata')
    frame['symbol']=frame.symbol.map(fin._symbol)
    if 'ts_code' in frame and any(fin._symbol(code)!=symbol for code,symbol in zip(frame.ts_code,frame.symbol)
                                if code is not None and code is not pd.NA and not pd.isna(code)):
        raise ValueError('income snapshot security identities disagree')
    frame['observation_date']=frame.observation_date.map(lambda d:fin._observation_dates([d])[0])
    if frame.duplicated(['symbol','observation_date']).any():raise ValueError('duplicate income snapshots')
    return {(r['symbol'],r['observation_date']):r for r in frame.to_dict('records')
            if r['symbol'] in requested and r['observation_date'] in observed}


@dataclass(frozen=True)
class EconomicSnapshots:
    values: pd.DataFrame
    available_at: pd.DataFrame
    status: pd.DataFrame
    decision_at: pd.Series
    lineage: pd.DataFrame
    periods: pd.DataFrame
    audit: dict

    def for_symbol(self,symbol):
        symbol=fin._symbol(symbol);values=self.values.xs(symbol,level='symbol').copy()
        for field in FIELDS:
            values[field+'__status']=self.status.xs(symbol,level='symbol')[field]
            values[field+'__available_at']=self.available_at.xs(symbol,level='symbol')[field]
        values['known_disclosed_period']=self.periods.xs(symbol,level='symbol').known_disclosed_period
        values['decision_at']=self.decision_at.xs(symbol,level='symbol')
        values=values.reset_index();values.insert(0,'symbol',symbol);return values


def build_economic_snapshots(balancesheet_records,cashflow_records,observations,symbols,*,income_snapshots,
                             disclosure_barriers=None,correction_notices=None):
    days=fin._observation_dates(observations);requested=[fin._symbol(s) for s in symbols]
    if not requested or len(set(requested))!=len(requested):raise ValueError('explicit unique symbols required')
    raw={'balancesheet':fin._records(balancesheet_records),'cashflow':fin._records(cashflow_records)}
    reports={};notices={};audit={}
    for table,rows in raw.items():
        reports[table],ignored,outside=statement_versions(rows,table,set(requested))
        notices[table],invalid,notice_outside=fin._disclosure_notices(rows,
            fin._records((disclosure_barriers or {}).get(table)),set(requested))
        audit[table]=dict(input_rows=len(rows),ignored_rows=ignored,out_of_scope_records=outside,
            invalid_original_timing=invalid,out_of_scope_disclosure_notices=notice_outside)
    amendments=correction_records(correction_notices,set(requested))
    income=income_frame(income_snapshots,set(requested),set(days))
    index=pd.MultiIndex.from_tuples(list(product(requested,days)),names=['symbol','observation_date'])
    value_rows=[];status_rows=[];time_rows=[];period_rows=[];traces=[]
    for symbol in requested:
        for observed in days:
            states={t:defaultdict(list) for t in raw};known=set();visible_notices={t:{} for t in raw}
            for table in raw:
                for report in reports[table].get(symbol,[]):
                    if report.public<=observed:states[table][report.period].append(report);known.add(report.period)
                for n in notices[table].get(symbol,[]):
                    if n.ann_day<=observed:known.add(n.period);visible_notices[table][n.period]=n
            for (table,issuer,period),events in amendments.items():
                if issuer==symbol and any(e['public']<=observed for e in events):known.add(period)
            ir=income.get((symbol,observed),{})
            ip=ir.get('known_disclosed_period')
            ip=None if ip is None or pd.isna(ip) else fin._day(ip,'income known period')
            if ip is not None:
                if not fin._standard_period(ip) or ip>observed:raise ValueError('income fiscal period outside causal scope')
                known.add(ip)
            current=max(known) if known else None
            values={f:np.nan for f in FIELDS};statuses={f:'missing_statement_history' for f in FIELDS}
            times={f:pd.NaT for f in FIELDS}

            def component(table,period,role):
                local=states[table].get(period,[]) if period is not None else []
                revisions=[r.public for r in local if r.kind=='4']
                events=[e for e in amendments.get((table,symbol,period),[]) if e['public']<=observed]
                revisions += [e['public'] for e in events]
                floor=max(revisions) if revisions else None
                notice=visible_notices[table].get(period)
                eligible=[r for r in local if (notice is None or r.public>=notice.ann_day)
                    and (floor is None or r.public>=floor and r.kind!='5')]
                report=max(eligible,key=lambda r:r.public) if eligible else None
                status=(report.status if report else 'unrecoverable_disclosed_period' if floor is not None or notice is not None or period==current and current is not None
                        else 'missing_component' if period is not None else 'missing_statement_history')
                value=float(report.value) if report and status=='ok' else np.nan
                if status=='ok' and not math.isfinite(value):status,value='invalid_field',np.nan
                stamp=report.available_at if report else pd.NaT
                public=report.public if report else max([n for n in [floor,notice.ann_day if notice else None] if n is not None],default=pd.NaT)
                row_ids=report.row_ids if report else tuple(sorted(set(
                    list(notice.source_row_ids if notice else ())+[e['source_row_id'] for e in events])))
                refs=report.source_refs if report else tuple(sorted(set(
                    list(notice.source_refs if notice else ())+[e['source_ref'] for e in events])))
                traces.append(dict(symbol=symbol,observation_date=observed,statement=table,component=role,
                    report_period=period,selected_public_date=public,
                    selected_report_type=report.kind if report else 'timing-only' if notice or events else None,status=status,
                    source_row_ids=row_ids,source_refs=refs,
                    correction_sources=tuple(e['source_ref'] for e in events)))
                return value,status,stamp

            def assign(field,result):values[field],statuses[field],times[field]=result
            def derive(field,fields,operation):
                status=failure([statuses[f] for f in fields]);stamp=fin._latest_timestamp([times[f] for f in fields])
                if any(pd.isna(times[f]) for f in fields):stamp=pd.NaT
                value=np.nan
                if status=='ok':
                    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):value=operation(*[values[f] for f in fields])
                    if not math.isfinite(value):status,value='invalid_field',np.nan
                assign(field,(value,status,stamp))

            prior=pd.Timestamp(current.year-1,current.month,current.day) if current is not None else None
            assign('total_assets',component('balancesheet',current,'current'))
            assign('total_assets_lag4q',component('balancesheet',prior,'lag4q'))
            derive('average_total_assets',['total_assets','total_assets_lag4q'],lambda a,b:a/2+b/2)
            periods=[('current',current)]
            if current is not None and current.month!=12:
                periods += [('prior_annual',pd.Timestamp(current.year-1,12,31)),('prior_same_quarter',prior)]
            cash=[component('cashflow',period,role) for role,period in periods]
            cs=failure([r[1] for r in cash]);ct=fin._latest_timestamp([r[2] for r in cash]) if all(pd.notna(r[2]) for r in cash) else pd.NaT
            cv=cash[0][0] if len(cash)==1 else cash[0][0]+cash[1][0]-cash[2][0]
            if cs=='ok' and not math.isfinite(cv):cs='invalid_field'
            assign('operating_cashflow_ttm',(cv if cs=='ok' else np.nan,cs,ct))
            for field in INCOME_FIELDS:
                sk,tk=field+'__status',field+'__available_at'
                status=ir.get(sk,'missing_market_cap' if field=='total_market_cap' else 'missing_income_history')
                stamp=fin._timestamp(ir.get(tk));numeric,value=fin._numeric(ir.get(field))
                if field in ir and (sk not in ir or tk not in ir):status='missing_financial_metadata'
                if status=='ok' and field!='total_market_cap' and ip!=current:status='inconsistent_report_periods'
                if status=='ok' and (pd.isna(stamp) or stamp>fin._end_of_day(observed)):status,stamp='not_available',pd.NaT
                if status=='ok' and field=='total_market_cap' and stamp<observed.tz_localize(fin.TIMEZONE)+pd.Timedelta(hours=15):status='invalid_market_cap'
                if status=='ok' and (numeric!='ok' or field=='total_market_cap' and value<=0):status='invalid_field'
                assign(field,(float(value) if status=='ok' else np.nan,status,stamp))
                traces.append(dict(symbol=symbol,observation_date=observed,statement='income',component=field,
                    report_period=ip if field!='total_market_cap' else None,selected_public_date=stamp,
                    selected_report_type=None,status=status,source_row_ids=(fin._row_id(ir),) if ir else (),
                    source_refs=(ir['source_ref'],) if ir.get('source_ref') else (),correction_sources=()))
            derive('net_income_minus_cashflow_ttm',['net_income_ttm','operating_cashflow_ttm'],lambda a,b:a-b)
            value_rows.append(values);status_rows.append(statuses);time_rows.append(times)
            period_rows.append(dict(known_disclosed_period=current,income_disclosed_period=ip))
    values=pd.DataFrame(value_rows,index=index,columns=FIELDS,dtype=float)
    status=pd.DataFrame(status_rows,index=index,columns=FIELDS)
    available=pd.DataFrame(index=index)
    for field in FIELDS:available[field]=pd.Series(pd.to_datetime([r[field] for r in time_rows],utc=True).tz_convert(fin.TIMEZONE),index=index)
    decision=pd.Series([fin._end_of_day(day)+pd.Timedelta(nanoseconds=1) for _,day in index],index=index,name='decision_at')
    audit.update(scope='supplied versions/time/arithmetic only; not global original-vintage certification',
        requested_grid_rows=len(index),field_status_counts={f:status[f].value_counts().to_dict() for f in FIELDS})
    periods=pd.DataFrame(period_rows,index=index)
    for field in periods:periods[field]=pd.to_datetime(periods[field])
    return EconomicSnapshots(values,available,status,decision,pd.DataFrame(traces),periods,audit)


def compute_economic_factors(snapshot,symbol):
    """四个既有目录公式的纯计算；不解除真实数据验收或统计释放门。"""
    symbol=fin._symbol(symbol);x=snapshot.values.xs(symbol,level='symbol')
    states=snapshot.status.xs(symbol,level='symbol');at=snapshot.available_at.xs(symbol,level='symbol')
    values={};status={};times={}
    for name,(numerator,denominator) in FACTOR_INPUTS.items():
        v=x[numerator]/x[denominator].where(x[denominator].gt(0))
        if name=='asset_growth_yoy':v=v-1
        local=pd.Series([failure(pair) for pair in zip(states[numerator],states[denominator])],index=x.index)
        local=local.mask(local.eq('ok') & ~np.isfinite(v),'invalid_field')
        times[name]=[max(a,b) if pd.notna(a) and pd.notna(b) else pd.NaT for a,b in zip(at[numerator],at[denominator])]
        decision=snapshot.decision_at.xs(symbol,level='symbol')
        visible=pd.Series([pd.notna(t) and t<=d for t,d in zip(times[name],decision)],index=x.index)
        local=local.mask(local.eq('ok') & ~visible,'not_available')
        values[name]=v.where(local.eq('ok'));status[name]=local
    v=pd.DataFrame(values);s=pd.DataFrame(status);t=pd.DataFrame(times,index=x.index)
    for frame in (v,s,t):frame.index.name='forecast_date'
    return FactorPanel(symbol,v,t,s,snapshot.decision_at.xs(symbol,level='symbol').rename_axis('forecast_date'))
