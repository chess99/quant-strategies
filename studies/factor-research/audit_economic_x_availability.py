"""20因子X覆盖与当前选中财报版本依赖；不读标签，不估计反事实收益。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
INITIAL_RUN='ed166ffe4a8b7801b7894e68205854d29cead8fda26b4d505af5c1635379a33d'
CALIBRATION_RUN='bf710ae1f639f89b86c2003f9ac70f6b8e40098291c1e7eea1c4075033bf3b57'
X_ARTIFACTS={'features','context','financial','financial_lineage','factors','inputs','lineage','periods'}
X_FILENAMES={name:name.replace('_','-')+'.parquet' for name in X_ARTIFACTS}
FACTOR_FIELDS={
    'earnings_yield_ttm':('parent_profit_ttm','total_market_cap'),
    'sales_yield_ttm':('revenue_ttm','total_market_cap'),
    'operating_profit_yield_ttm':('operating_profit_ttm','total_market_cap'),
    'operating_margin_ttm':('operating_profit_ttm','revenue_ttm'),
    'gross_margin_ttm':('gross_profit_ttm','revenue_ttm'),
    'net_margin_ttm':('net_income_ttm','revenue_ttm'),
    'asset_growth_yoy':('total_assets','total_assets_lag4q'),
    'gross_profit_to_assets':('gross_profit_ttm','total_assets'),
    'cashflow_yield_ttm':('operating_cashflow_ttm','total_market_cap'),
    'accruals_to_assets':('net_income_minus_cashflow_ttm','average_total_assets')}
ECONOMIC_FACTORS=tuple(FACTOR_FIELDS)[-4:]
SCOPES=('all-requested','ordinary-base','factor-own','old16','common20')
TIMING_KIND='terminal-cap-timing-extension'
TIMING_EVIDENCE='cap-timing-evidence.json'


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read_json(path):return json.loads(Path(path).read_text())
def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def report_tokens(value):
    if not isinstance(value,str):return set()
    parts=value.split('+')
    return set(parts) if parts and all(p in {'1','4','5'} for p in parts) and len(parts)==len(set(parts)) else set()


def dependency(statement,component,kind,status,evidence,fields):
    tokens=report_tokens(kind)
    amount_selected=(status=='ok' and bool(tokens) and evidence in {
        'recovered-income-version','selected-statement-version'})
    return dict(statement=statement,component=component,selected_report_type=str(kind) if kind is not None else 'unknown',
        status=status,evidence_kind=evidence,fields='+'.join(sorted(set(fields))),amount_selected=amount_selected)


def income_dependencies(fields,financial,rows,required_period=None):
    fields=sorted(set(fields))
    bad=sorted({financial.get(f+'__status','missing_financial_metadata') for f in fields}-{'ok'})
    period=financial.get('known_disclosed_period')
    if bad:
        return [dependency('income','aggregate-blocked',None,'+'.join(bad),'aggregate-input-status',fields)]
    if period is None or pd.isna(period):
        return [dependency('income','aggregate-blocked',None,'missing_income_history','aggregate-input-status',fields)]
    if required_period is not None and (pd.isna(required_period) or pd.Timestamp(period)!=pd.Timestamp(required_period)):
        return [dependency('income','aggregate-blocked',None,'inconsistent_report_periods','aggregate-input-status',fields)]
    used=set(fields)
    if 'gross_profit_ttm' in used:used.remove('gross_profit_ttm');used.update(['revenue_ttm','cogs_ttm'])
    roles=['current'] if pd.Timestamp(period).month==12 else ['current','prior_annual','prior_same_quarter']
    by_component={r['component']:r for r in rows}
    require(len(by_component)==len(rows),'duplicate income lineage component')
    output=[]
    for role in roles:
        row=by_component.get(role)
        if row is None:
            output.append(dependency('income',role,None,'missing_component','missing-lineage',used));continue
        statuses=json.loads(row['field_statuses']) if isinstance(row['field_statuses'],str) else row['field_statuses']
        bad=sorted({statuses.get(f,'lineage_field_not_recorded') for f in used}-{'ok'})
        output.append(dependency('income',role,row.get('selected_report_type'),'+'.join(bad) if bad else 'ok',
            row.get('evidence_kind','unknown'),used))
    return output


def factor_dependencies(factor,parts):
    if factor not in FACTOR_FIELDS:return []  # 量价因子不伪造财报lineage。
    if factor not in ECONOMIC_FACTORS:
        fields=[f for f in FACTOR_FIELDS[factor] if f!='total_market_cap']
        return income_dependencies(fields,parts['financial'],parts['income_lineage'])
    period=parts['economic_period'];rows=parts['economic_lineage'];output=[]
    roles={}
    if factor in {'asset_growth_yoy','accruals_to_assets'}:roles['balancesheet']=['current','lag4q']
    elif factor=='gross_profit_to_assets':roles['balancesheet']=['current']
    if factor in {'cashflow_yield_ttm','accruals_to_assets'}:
        roles['cashflow']=['current'] if pd.isna(period) or pd.Timestamp(period).month==12 else ['current','prior_annual','prior_same_quarter']
    indexed={(r['statement'],r['component']):r for r in rows if r['statement']!='income'}
    require(len(indexed)==sum(r['statement']!='income' for r in rows),'duplicate statement lineage component')
    for statement,components in roles.items():
        for component in components:
            row=indexed.get((statement,component))
            if row is None:
                output.append(dependency(statement,component,None,'missing_component','missing-lineage',[]));continue
            output.append(dependency(statement,component,row.get('selected_report_type'),row['status'],
                'selected-statement-version' if report_tokens(row.get('selected_report_type')) else 'timing-only-or-missing',[]))
    if factor in {'gross_profit_to_assets','accruals_to_assets'}:
        field='gross_profit_ttm' if factor=='gross_profit_to_assets' else 'net_income_ttm'
        fin=dict(parts['financial'])
        fin[field+'__status']=parts['economic_inputs'][field+'__status']
        output+=income_dependencies([field],fin,parts['income_lineage'],required_period=period)
    return output


def dependency_flags(deps):
    tokens=set().union(*(report_tokens(d['selected_report_type']) for d in deps if d['amount_selected']))
    return dict(any_type1='1' in tokens,any_type4='4' in tokens,any_type5='5' in tokens,
        mixed_selected_type=any(len(report_tokens(d['selected_report_type']))>1 for d in deps if d['amount_selected']),
        unresolved_dependency=any(not d['amount_selected'] for d in deps))


def local_times(values):
    def local(value):
        if value is None or pd.isna(value):return pd.NaT
        stamp=pd.Timestamp(value)
        return stamp.tz_localize('Asia/Shanghai') if stamp.tzinfo is None else stamp.tz_convert('Asia/Shanghai')
    return pd.to_datetime(values.map(local),utc=True)


def eligibility(frame,status_column):
    value=pd.to_numeric(frame.value,errors='coerce');status=frame[status_column].astype(str).copy()
    finite=np.isfinite(value);visible=local_times(frame.available_at).le(local_times(frame.decision_at))
    status=status.mask(status.eq('ok') & ~finite,'nonfinite_value')
    status=status.mask(status.eq('ok') & ~visible,'not_available')
    return status.eq('ok'),status


def loss_patterns(old16,eligible,states):
    patterns=Counter()
    for key in old16.index[old16]:
        missing=[[factor,str(states[factor].loc[key])] for factor in eligible if not eligible.loc[key,factor]]
        patterns[json.dumps(missing,ensure_ascii=False,separators=(',',':'))]+=1
    return patterns


def proof_kind(proof):
    if 'verifier_kind' not in proof:return 'legacy-base-verifier'
    require(proof['verifier_kind']==TIMING_KIND,'economic verifier kind is not registered')
    return TIMING_KIND


def economic_proof_paths(directory,proof):
    if proof_kind(proof)=='legacy-base-verifier':
        return dict(economic_verifier=HERE/'verify_economic_inputs.py')
    directory=Path(directory).resolve();evidence=directory/TIMING_EVIDENCE
    require(evidence.resolve()==evidence,'cap timing evidence is not the canonical file')
    return dict(economic_verifier=HERE/'verify_economic_terminal_timing.py',
        economic_base_verifier=HERE/'verify_economic_inputs.py',
        economic_timing_builder=HERE/'build_economic_terminal_timing_panel.py',cap_timing_evidence=evidence)


def check_timing_evidence(economic,proof,hashes,evidence):
    require(proof.get('base_verifier_sha256')==hashes.get('economic_base_verifier')
        and bool(hashes.get('economic_base_verifier')),'terminal timing base verifier mismatch')
    require(proof.get('source_coverage_unchanged') is True and proof.get('cap_amounts_read_as_inputs') is False,
        'terminal timing source coverage/amount isolation mismatch')
    require(proof.get('cap_source_consistency_checked') is True
        and type(proof.get('cap_qualified_common_domain_checks')) is int
        and proof['cap_qualified_common_domain_checks']>=0,
        'terminal timing cap/qualified source consistency check is missing or invalid')
    require(isinstance(evidence,dict) and type(evidence.get('schema_version')) is int
        and evidence['schema_version']==1 and evidence.get('scope')=='terminal-cap-positive-timing-only'
        and isinstance(evidence.get('entries'),list),'terminal timing evidence schema mismatch')
    entries=evidence['entries']
    require(all(isinstance(e,dict) and type(e.get('used_for_timing')) is bool for e in entries),
        'terminal timing entry use flags must be explicit booleans')
    entry_sha=identity(entries)
    artifact=dict(path=TIMING_EVIDENCE,sha256=hashes.get('cap_timing_evidence'),entries_sha256=entry_sha,schema_version=1)
    require(bool(artifact['sha256']) and isinstance(economic.get('cap_timing_evidence'),dict)
        and isinstance(proof.get('cap_timing_evidence'),dict)
        and identity(economic['cap_timing_evidence'])==identity(artifact)
        and identity(proof['cap_timing_evidence'])==identity(artifact),
        'terminal timing summary/proof/actual evidence mismatch')
    require(type(proof.get('cap_timing_entries')) is int and proof['cap_timing_entries']==len(entries)
        and type(proof.get('used_cap_timing_entries')) is int
        and proof['used_cap_timing_entries']==sum(e['used_for_timing'] for e in entries),
        'terminal timing proof entry count mismatch')
    complement=economic['versions'].get('complement')
    require(isinstance(complement,dict),'terminal timing source complement missing')
    baseline=dict(complement);tag=baseline.pop('terminal_cap_timing',None)
    expected_tag=dict(schema_version=1,entries_sha256=entry_sha,entry_count=len(entries),
        builder_sha256=hashes.get('economic_timing_builder'))
    require(isinstance(tag,dict) and type(tag.get('schema_version')) is int
        and type(tag.get('entry_count')) is int and bool(expected_tag['builder_sha256']) and tag==expected_tag,
        'terminal timing summary tag/current builder mismatch')
    require(isinstance(evidence.get('baseline_source_fingerprints'),dict)
        and identity(evidence['baseline_source_fingerprints'])==identity(baseline)
        and proof.get('terminal_source_fingerprints_sha256')==identity(baseline),
        'terminal timing baseline source fingerprint mismatch')


def check_proofs(initial,accepted,economic,proof,hashes,*,expected_initial,expected_economic,cap_timing_evidence=None):
    kind=proof_kind(proof)
    require(initial['run_signature']==expected_initial and economic['run_signature']==expected_economic,'expected input run mismatch')
    require(accepted.get('passed') is True and accepted.get('run_signature')==initial['run_signature']
        and accepted.get('summary_sha256')==hashes['initial_summary']
        and accepted.get('verifier_sha256')==hashes['initial_verifier'],'initial independent acceptance mismatch')
    versions=economic['versions']
    require(versions.get('initial_summary_sha256')==hashes['initial_summary']
        and versions.get('initial_acceptance_sha256')==hashes['initial_acceptance']
        and versions.get('initial_run_signature')==initial['run_signature'],'economic initial source binding mismatch')
    require(proof.get('passed') is True and proof.get('status')=='passed-input-arithmetic-time-and-grid'
        and proof.get('summary_sha256')==hashes['economic_summary'] and proof.get('run_signature')==economic['run_signature']
        and proof.get('input_binding_sha256')==hashes['economic_binding']
        and proof.get('verifier_sha256')==hashes['economic_verifier'],'economic independent acceptance mismatch')
    require(proof.get('source_summaries',{}).get('initial_summary_sha256')==hashes['initial_summary']
        and proof.get('source_summaries',{}).get('initial_acceptance_sha256')==hashes['initial_acceptance'],
        'economic proof initial source binding mismatch')
    require(proof.get('read_label_tables') is False and proof.get('computed_strategy_returns') is False,
        'economic acceptance must be an X-only independent proof')
    if kind==TIMING_KIND:
        check_timing_evidence(economic,proof,hashes,cap_timing_evidence)
    else:
        extension_fields={'base_verifier_sha256','cap_timing_evidence','cap_timing_entries','used_cap_timing_entries',
            'terminal_source_fingerprints_sha256','source_coverage_unchanged','cap_amounts_read_as_inputs',
            'cap_source_consistency_checked','cap_qualified_common_domain_checks'}
        require(not (extension_fields & set(proof)) and 'cap_timing_evidence' not in economic
            and 'terminal_cap_timing' not in versions.get('complement',{}),
            'legacy proof cannot stand in for terminal timing evidence')
    require(initial['requested_symbols']==economic['requested_symbols']==1403
        and initial['observations']==economic['observations']==107,'full registered X grid required')


def read_x(directory,item,name):
    require(name in X_ARTIFACTS,'artifact outside X allowlist')
    directory=Path(directory).resolve();path=(directory/item['path']).resolve()
    require(path.is_relative_to(directory) and path.name==X_FILENAMES[name],'X artifact path escapes source or has wrong canonical filename')
    require(sha(path)==item['sha256'],'X partition SHA mismatch')
    frame=pq.ParquetFile(path).read().to_pandas()
    require(len(frame)==item['rows'] and sha(path)==item['sha256'],'X partition row count/SHA changed')
    return frame


def keyed(frame,symbol,dates,date_column='observation_date'):
    f=frame.rename(columns={date_column:'forecast_date'}).copy()
    require(f.symbol.eq(symbol).all() and not f.forecast_date.duplicated().any(),'X identity/duplicate mismatch')
    require(set(f.forecast_date)==set(dates) and len(f)==len(dates),'X date grid mismatch')
    return f.set_index('forecast_date').reindex(dates)


def reject_output_overlap(initial_dir,economic_dir,proof_path,output):
    destination=Path(output).resolve()
    for source in (Path(initial_dir).resolve(),Path(economic_dir).resolve(),Path(proof_path).resolve().parent):
        require(not (destination.is_relative_to(source) or source.is_relative_to(destination)),
            'audit output overlaps protected input/proof directory')


def run(initial_dir,economic_dir,proof_path,output,*,expected_initial=INITIAL_RUN,expected_economic=CALIBRATION_RUN):
    reject_output_overlap(initial_dir,economic_dir,proof_path,output)
    initial_dir,economic_dir=Path(initial_dir),Path(economic_dir)
    proof=read_json(proof_path)
    paths=dict(initial_summary=initial_dir/'summary.json',initial_acceptance=initial_dir/'acceptance.json',
        initial_verifier=HERE/'verify_initial_panel.py',economic_summary=economic_dir/'summary.json',
        economic_binding=economic_dir/'input-binding.json',economic_proof=Path(proof_path))
    paths.update(economic_proof_paths(economic_dir,proof))
    hashes={name:sha(path) for name,path in paths.items()}
    require(read_json(paths['economic_proof'])==proof,'economic proof changed during header binding')
    initial,accepted,economic=(read_json(paths[k]) for k in ['initial_summary','initial_acceptance','economic_summary'])
    timing_evidence=read_json(paths['cap_timing_evidence']) if proof_kind(proof)==TIMING_KIND else None
    check_proofs(initial,accepted,economic,proof,hashes,expected_initial=expected_initial,
        expected_economic=expected_economic,cap_timing_evidence=timing_evidence)
    require(read_json(paths['economic_binding'])==dict(run_signature=economic['run_signature'],versions=economic['versions'])
        and identity(economic['versions'])==economic['run_signature'],'economic input binding identity mismatch')
    old_factors=initial['factors'];factor_ids=old_factors+list(ECONOMIC_FACTORS)
    require(len(set(factor_ids))==20 and len(old_factors)==16,'20 distinct factor definitions required')
    old_parts={p['symbol']:p for p in initial['partitions']};new_parts={p['symbol']:p for p in economic['partitions']}
    require(len(old_parts)==len(initial['partitions'])==1403 and set(old_parts)==set(new_parts)
        and len(new_parts)==len(economic['partitions']),'X symbol partition grid mismatch')
    statuses,versions,exposures,coverage,patterns=Counter(),Counter(),Counter(),Counter(),Counter()
    files_checked=0;date_grid=None
    for symbol in sorted(old_parts):
        a={k:read_x(initial_dir,old_parts[symbol]['artifacts'][k],k) for k in ['features','context','financial','financial_lineage']}
        b={k:read_x(economic_dir,new_parts[symbol]['artifacts'][k],k) for k in ['factors','inputs','lineage','periods','context']}
        files_checked+=9
        c=a['context'];dates=sorted(c.forecast_date.unique())
        require(len(dates)==107 and (date_grid is None or dates==date_grid),'full observation date grid mismatch');date_grid=dates
        c=keyed(c,symbol,dates,'forecast_date');nc=keyed(b['context'],symbol,dates,'forecast_date')
        require(c[['ordinary_a_share','historical_member','cohort_eligible']].equals(nc[['ordinary_a_share','historical_member','cohort_eligible']]),'source context cohort mismatch')
        fin=keyed(a['financial'],symbol,dates);inp=keyed(b['inputs'],symbol,dates);periods=keyed(b['periods'],symbol,dates)
        require(c.cohort_eligible.eq(c.ordinary_a_share & c.historical_member).all(),'ordinary historical base identity mismatch')
        frames,flags,reasons={},{},{}
        for source,names,column in [(a['features'],old_factors,'feature_status'),(b['factors'],ECONOMIC_FACTORS,'status')]:
            require(not source.duplicated(['forecast_date','factor_id']).any()
                and set(source.factor_id)==set(names) and len(source)==107*len(names),'factor grid identity mismatch')
            for name in names:
                frame=keyed(source.loc[source.factor_id.eq(name)],symbol,dates,'forecast_date')
                flag,reason=eligibility(frame,column)
                if column=='feature_status':require(frame.feature_eligible.eq(flag).all(),'initial feature eligibility mismatch')
                frames[name]=frame;flags[name]=flag;reasons[name]=reason
        eligible=pd.DataFrame(flags,index=dates);old_complete=eligible[old_factors].all(axis=1)
        require(c.common16_feature_eligible.eq(old_complete).all(),'old16 complete-X identity mismatch')
        base=c.cohort_eligible;old16=base & old_complete;common20=old16 & eligible[list(ECONOMIC_FACTORS)].all(axis=1)
        for date in dates:
            day=pd.Timestamp(date).strftime('%Y-%m-%d')
            for label,value in [('all-requested',True),('ordinary-base',base.loc[date]),('old16',old16.loc[date]),('common20',common20.loc[date])]:
                coverage[(day,label)]+=int(value)
        for date in dates:
            if old16.loc[date]:
                missing=[[name,str(reasons[name].loc[date])] for name in ECONOMIC_FACTORS if not eligible.loc[date,name]]
                patterns[(pd.Timestamp(date).strftime('%Y-%m-%d'),json.dumps(missing,ensure_ascii=False,separators=(',',':')))]+=1
        il={date:rows.to_dict('records') for date,rows in a['financial_lineage'].groupby('observation_date')}
        el={date:rows.to_dict('records') for date,rows in b['lineage'].groupby('observation_date')}
        require(a['financial_lineage'].symbol.eq(symbol).all() and b['lineage'].symbol.eq(symbol).all()
            and set(il)<=set(dates) and set(el)<=set(dates),'lineage identity/date mismatch')
        for rows in il.values():
            for row in rows:
                if isinstance(row['field_statuses'],str):row['field_statuses']=json.loads(row['field_statuses'])
        # 同一观察格的只读X依赖供20定义共用，不反复构造整行金融字段字典。
        parts_by_date={date:dict(financial=fin.loc[date].to_dict(),income_lineage=il.get(date,[]),
            economic_period=periods.loc[date,'known_disclosed_period'],economic_inputs=inp.loc[date].to_dict(),
            economic_lineage=el.get(date,[])) for date in dates}
        for name in factor_ids:
            frame=frames[name];status_col='feature_status' if name in old_factors else 'status'
            raw_statuses=frame[status_col].to_dict()
            for date in dates:
                day=pd.Timestamp(date).strftime('%Y-%m-%d')
                scopes=[label for label,mask in [('all-requested',True),('ordinary-base',base.loc[date]),
                    ('factor-own',base.loc[date] and eligible.loc[date,name]),('old16',old16.loc[date]),('common20',common20.loc[date])] if mask]
                parts=parts_by_date[date];source=parts['financial'] if name in old_factors else parts['economic_inputs']
                deps=factor_dependencies(name,parts);dflags=dependency_flags(deps)
                for scope in scopes:
                    statuses[(day,scope,name,'feature-status','',str(raw_statuses[date]))]+=1
                    statuses[(day,scope,name,'eligibility-reason','',str(reasons[name].loc[date]))]+=1
                    for field in FACTOR_FIELDS.get(name,()):
                        statuses[(day,scope,name,'input-field-status',field,str(source[field+'__status']))]+=1
                    # 保存复合字段的各条实际输入原因，避免优先失败码掩盖另一缺失依赖。
                    extra=[]
                    if name=='gross_margin_ttm':extra=['revenue_ttm','cogs_ttm']
                    if name=='accruals_to_assets':extra=['net_income_ttm','operating_cashflow_ttm','total_assets','total_assets_lag4q']
                    for field in extra:
                        statuses[(day,scope,name,'underlying-field-status',field,str(source[field+'__status']))]+=1
                    for dep in deps:
                        versions[(scope,name,dep['statement'],dep['component'],dep['fields'],dep['selected_report_type'],
                            dep['evidence_kind'],dep['status'],dep['amount_selected'])]+=1
                    if eligible.loc[date,name]:
                        exposures[(scope,name,'available-factor-cells')]+=1
                        if name not in FACTOR_FIELDS:exposures[(scope,name,'financial-lineage-not-applicable')]+=1
                        for key,flag in dflags.items():exposures[(scope,name,key)]+=int(flag)
    cov=pd.DataFrame([dict(forecast_date=day,scope=scope,n_cells=n) for (day,scope),n in sorted(coverage.items())])
    loss=pd.DataFrame([dict(forecast_date=day,missing_new_factor_status_pattern=pattern,n_cells=n)
        for (day,pattern),n in sorted(patterns.items())],columns=['forecast_date','missing_new_factor_status_pattern','n_cells'])
    for day in sorted({d for d,_ in coverage}):
        require(int(loss.loc[loss.forecast_date.eq(day),'n_cells'].sum())==coverage[(day,'old16')],'mutually exclusive loss patterns do not close old16 grid')
        require(int(loss.loc[loss.forecast_date.eq(day)&loss.missing_new_factor_status_pattern.eq('[]'),'n_cells'].sum())==coverage[(day,'common20')],'common20 pattern count mismatch')
    require(sum(n for (day,scope),n in coverage.items() if scope=='all-requested')==1403*107,'all requested grid count mismatch')
    for key,path in paths.items():require(sha(path)==hashes[key],'source header/proof changed during X audit')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tables={'x-grid-coverage-per-date.csv':cov,'grid-loss-per-date.csv':loss,
        'factor-status.csv':pd.DataFrame([dict(zip(['forecast_date','scope','factor_id','record_kind','input_field','status'],key),n_cells=n) for key,n in sorted(statuses.items())]),
        'selected-vintage-exposure.csv':pd.DataFrame([dict(zip(['scope','factor_id','statement','component','fields','selected_report_type','evidence_kind','component_status','amount_selected'],key),n_factor_cells=n) for key,n in sorted(versions.items())]),
        'selected-vintage-cell-exposure.csv':pd.DataFrame([dict(scope=scope,factor_id=factor,exposure=label,n_cells=n) for (scope,factor,label),n in sorted(exposures.items())])}
    for name,table in tables.items():table.to_csv(output/name,index=False)
    result=dict(status='completed-x-availability-description',initial_run_signature=initial['run_signature'],economic_run_signature=economic['run_signature'],
        source_proof_sha256=hashes,checked_x_partition_files=files_checked,requested_symbols=1403,observations=107,
        economic_verifier_kind=proof_kind(proof),
        grid_counts={scope:sum(n for (day,label),n in coverage.items() if label==scope) for scope in ['all-requested','ordinary-base','old16','common20']},
        factor_ids=factor_ids,scopes=list(SCOPES),source_collection_completeness='not-evaluated-by-this-audit',
        supplied_full_financial_history_certified=economic.get('full_financial_history_certified') is True,
        financial_version_certification=False,read_label_tables=False,computed_ic=False,computed_models=False,computed_strategy_returns=False,
        alternative_version_recoverability='not-evaluated',counterfactual_values_or_returns='not-evaluated',
        rules=dict(base='Observation-date historical ordinary members; no capital or outcome admission filter.',
            own='Base plus that factor finite/status/time-eligible X. old16 and common20 are complete visible-X sets, determined without Y.',
            versions='Actual required annual/interim components; report_type tokens parsed exactly. Income aggregate lineage is expanded only through accepted initial income components and compatible periods.',
            exposure='Among currently available factor X, counts describe use of currently selected versions. Loss of that selection is not proof that no alternative can be recovered.'),
        limitations=['Arithmetic/grid acceptance is not source completeness or issuer-original vintage certification.',
            'recovered-income-version is an evidence-kind label, not report_type5 or original-document certification.',
            'Unavailable aggregate income and incompatible periods retain blocking reasons without invented version dependencies.',
            'Input statuses and version component counts can overlap; only grid-loss patterns are mutually exclusive.',
            'No financial lineage is fabricated for nonfinancial factors; no missing amounts, fallback versions or financial values are imputed.',
            'This X-only audit does not release target statistics or account execution; source-scope acceptance is a separate decision.'],
        source=dict(kind='local-reference',files=['studies/factor-research/audit_economic_x_availability.py']),
        artifacts_sha256={name:sha(output/name) for name in tables})
    (output/'x-coverage-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','grid_counts','checked_x_partition_files','read_label_tables']}))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    base=ROOT/'data/quant-research/experiments/factor-research'
    parser.add_argument('--initial-input',type=Path,default=base/'initial-panel')
    parser.add_argument('--economic-input',type=Path,default=base/'economic-full-panel')
    parser.add_argument('--economic-proof',type=Path,default=base/'economic-input-verification-bf710/acceptance.json')
    parser.add_argument('--expected-economic-run',default=CALIBRATION_RUN)
    parser.add_argument('--output',type=Path,default=base/'economic-x-availability-bf710')
    args=parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status='interface-only-no-input-read',read_label_tables=False,
            required=['accepted initial/economic summaries, independent proofs and matching full X partition grids'],
            outputs=['x-coverage-summary.json','x-grid-coverage-per-date.csv','grid-loss-per-date.csv','factor-status.csv',
                'selected-vintage-exposure.csv','selected-vintage-cell-exposure.csv'])));return
    run(args.initial_input,args.economic_input,args.economic_proof,args.output,expected_economic=args.expected_economic_run)


if __name__=='__main__':main()
