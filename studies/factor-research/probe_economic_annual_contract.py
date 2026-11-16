"""Datahubco基础财报契约：七个公告年度样例，默认只列计划，不联网。

每个固定选择器一次HTTP；串行且前一响应读取、关闭完成后至少8秒再发起。
默认任何错误、pending/partial或已知未闭合页面立即停止，不重试、不翻页。
显式观察续接仅用于已保存首条上游count=0矛盾：不重发首条、不认证页面完整。
同一首条原件绑定唯一观察目录；仅允许一次显式无HTTP响应的transport恢复。
本样例独立保存私有脱敏诊断；不改旧宽查询、成熟采集器或研究请求图。
"""

import argparse
from datetime import datetime,timezone
from decimal import Decimal,InvalidOperation
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
from quant_research.paths import data_path


ENDPOINT='https://datahubco.com/api/tushare'
MIN_COMPLETION_GAP_SECONDS=8.
MAX_RESPONSE_BYTES=2_000_000
IDENTITY=('ts_code','ann_date','f_ann_date','end_date','report_type','comp_type','update_flag')
FIELDS={'balancesheet':IDENTITY+('total_assets',),'cashflow':IDENTITY+('n_cashflow_act','net_profit')}
OBSERVED={'observed-page','observed-empty-page'}
HEADER_ALLOWLIST={
    'x-data-source','x-cache','x-data-fetched-at','x-data-snapshot','x-datahub-trace-id',
    'x-request-id','x-response-time-ms','retry-after','x-sdk-business-status',
    'x-ratelimit-limit','x-ratelimit-remaining','x-ratelimit-reset',
    'x-ratelimit-ip-limit','x-ratelimit-ip-remaining','x-ratelimit-ip-reset',
}
FLAG_KEYS=('partial','pending','backfill_pending')
META_KEYS=('count','has_more','snapshot_id')+FLAG_KEYS


def now():return datetime.now(timezone.utc).isoformat()


def fixed_requests():
    cases=[('000651.SZ','balancesheet','1',2018),('000651.SZ','cashflow','1',2018),
        ('601985.SH','balancesheet','5',2018),('601985.SH','cashflow','5',2018),
        ('601985.SH','cashflow','4',2019),('600519.SH','balancesheet','1',2018),
        ('600519.SH','cashflow','1',2018)]
    return [dict(api_name=api,params=dict(ts_code=symbol,start_date=str(year)+'0101',
        end_date=str(year)+'1231',report_type=kind,limit=1000),fields=','.join(FIELDS[api]))
        for symbol,api,kind,year in cases]


def canonical(public):return json.dumps(public,sort_keys=True,ensure_ascii=False,allow_nan=False)


def request_id(public):return hashlib.sha256(canonical(public).encode()).hexdigest()


def validate_request(public):
    try:
        if canonical(public) not in {canonical(row) for row in fixed_requests()}:raise ValueError()
    except (TypeError,ValueError) as error:
        raise ValueError('only the seven fixed annual announcement requests are registered') from error


def write_private(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    descriptor=os.open(temporary,os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600)
    with os.fdopen(descriptor,'w') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')
    temporary.replace(path)


def explicit_day(value):
    if isinstance(value,bool) or not re.fullmatch(r'\d{8}',str(value)):raise ValueError('date must be YYYYMMDD')
    return datetime.strptime(str(value),'%Y%m%d').date()


def strict_json(body):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('duplicate JSON key')
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite JSON constant')
    def finite(value):
        number=float(value)
        if not math.isfinite(number):raise ValueError('nonfinite JSON number')
        return number
    return json.loads(body,object_pairs_hook=unique,parse_constant=invalid,parse_float=finite)


def body_metadata(payload):
    result={}
    for location,value in [('top',payload),('meta',payload.get('meta')),('data',payload.get('data'))]:
        if isinstance(value,dict):result[location]={k:value[k] for k in META_KEYS if k in value}
    return result


def diagnostic_category(http,message):
    text=message.lower()
    if re.search(r'活跃.{0,12}ip|ip.{0,12}(?:数量|上限|限制)|active.{0,12}ip|too many.{0,12}ip',text):return 'active-ip-restriction'
    if re.search(r'上游.{0,20}(?:限|频)|upstream.{0,30}(?:rate|limit)|每分钟.{0,20}次|访问频率',text):return 'upstream-or-frequency-limit'
    if re.search(r'余额|配额|额度|quota|balance|到期|过期|expir',text):return 'subscription-or-quota'
    if http in {401,403}:return 'authentication-or-permission-unclassified'
    if http==429:return 'rate-limit-unclassified'
    return 'unclassified'


def assess(public,http,payload,headers):
    if http!=200:return ('pending' if http==202 else 'http_error'),'unknown-no-closed-page-proof'
    if not isinstance(payload,dict) or type(payload.get('code')) is not int or payload['code']!=0:
        return 'provider_or_protocol_error','unknown-no-closed-page-proof'
    if payload.get('meta') is not None and not isinstance(payload['meta'],dict):
        return 'malformed_metadata','unknown-no-closed-page-proof'
    groups=body_metadata(payload)
    for values in groups.values():
        for key,value in values.items():
            if key in FLAG_KEYS or key=='has_more':
                if type(value) is not bool:return 'malformed_metadata','unknown-no-closed-page-proof'
            if key=='count' and (type(value) is not int or value<0):return 'malformed_metadata','unknown-no-closed-page-proof'
            if key=='snapshot_id' and (not isinstance(value,str) or not value):return 'malformed_metadata','unknown-no-closed-page-proof'
        if values.get('pending') or values.get('backfill_pending'):return 'pending','unknown-no-closed-page-proof'
        if values.get('partial'):return 'partial','unknown-no-closed-page-proof'
    data=payload.get('data')
    if not isinstance(data,dict):return 'response_schema_mismatch','unknown-no-closed-page-proof'
    names,items=data.get('fields'),data.get('items')
    if (not isinstance(names,list) or any(not isinstance(n,str) for n in names) or len(names)!=len(set(names))
            or not isinstance(items,list) or any(not isinstance(row,list) or len(row)!=len(names) for row in items)):
        return 'response_schema_mismatch','unknown-no-closed-page-proof'
    if items and set(names)!=set(public['fields'].split(',')):return 'response_schema_mismatch','unknown-no-closed-page-proof'
    requested=public['params']
    for values in items:
        row=dict(zip(names,values))
        try:
            if row['ts_code']!=requested['ts_code'] or Decimal(str(row['report_type']))!=Decimal(requested['report_type']):
                return 'response_identity_mismatch','unknown-no-closed-page-proof'
            announced=explicit_day(row['ann_date'])
            if not explicit_day(requested['start_date'])<=announced<=explicit_day(requested['end_date']):
                return 'announcement_range_mismatch','unknown-no-closed-page-proof'
            if explicit_day(row['end_date'])>announced:return 'financial_date_mismatch','unknown-no-closed-page-proof'
            if row['f_ann_date'] is not None and row['f_ann_date']!='':explicit_day(row['f_ann_date'])
        except (ValueError,KeyError,InvalidOperation):return 'unresolved_financial_metadata','unknown-no-closed-page-proof'
    header_snapshot=headers.get('x-data-snapshot')
    snapshots=[values['snapshot_id'] for values in groups.values() if 'snapshot_id' in values]
    if header_snapshot:snapshots.append(header_snapshot)
    if len(set(snapshots))>1:return 'snapshot_conflict','unknown-no-closed-page-proof'
    counts=[values['count'] for values in groups.values() if 'count' in values]
    mores=[values['has_more'] for values in groups.values() if 'has_more' in values]
    if len(set(counts))>1 or len(set(mores))>1:return 'page_metadata_conflict','unknown-no-closed-page-proof'
    if counts and counts[0]<len(items):return 'page_metadata_conflict','unknown-no-closed-page-proof'
    if True in mores or counts and counts[0]>len(items) or len(items)>=requested['limit']:
        return 'open_or_capped_page','known-unclosed-page'
    closure=bool(counts and counts[0]==len(items) and mores and mores[0] is False and snapshots)
    return ('observed-page' if items else 'observed-empty-page'),('observed-consistent-page-closure' if closure else 'unknown-no-closed-page-proof')


class AnnualProbeClient:
    def __init__(self,token,*,endpoint=ENDPOINT,transport=None,monotonic=time.monotonic,sleep=time.sleep,
                 request_validator=validate_request,response_assessor=assess,max_requests=7):
        if endpoint!=ENDPOINT:raise ValueError('only the registered Datahubco HTTPS endpoint is allowed')
        if not isinstance(token,str) or not token or re.search(r'\s',token):raise ValueError('invalid credential')
        if type(max_requests) is not int or not 1<=max_requests<=7 or not callable(request_validator) or not callable(response_assessor):
            raise ValueError('fixed probe callbacks and an integer budget from1 to7 are required')
        self._token=token;self.endpoint=endpoint;self.transport=transport;self.clock=monotonic;self.sleep=sleep
        self.request_validator=request_validator;self.response_assessor=response_assessor;self.max_requests=max_requests
        self._last_end=None;self._seen=set();self._lock=threading.Lock();self.http_attempts=0

    def redact(self,value):
        if isinstance(value,str):return re.sub(re.escape(self._token),'[REDACTED]',value,flags=re.IGNORECASE)
        if isinstance(value,list):return [self.redact(item) for item in value]
        if isinstance(value,dict):return {self.redact(k):self.redact(v) for k,v in value.items()}
        return value

    def fetch(self,public):
        self.request_validator(public);key=request_id(public)
        if self._token.lower() in (canonical(public)+self.endpoint).lower():raise ValueError('credential in public identity')
        with self._lock:
            if key in self._seen:raise ValueError('fixed request already attempted; no implicit retry')
            if self.http_attempts>=self.max_requests:raise ValueError('fixed probe request budget exhausted')
            if self._last_end is not None:self.sleep(max(0.,MIN_COMPLETION_GAP_SECONDS-(self.clock()-self._last_end)))
            self._seen.add(key);self.http_attempts+=1
            result=dict(schema_version=1,request_id=key,request=public,request_started_at_utc=now(),
                http_attempts=1,response_headers={},body_metadata={},response_fields=[],items=[],row_count=None,
                status='network_error',completeness='unknown-no-closed-page-proof',full_financial_history_certified=False)
            reply=session=None;started=self.clock();body=bytearray();complete=True
            try:
                if self.transport is None:
                    import requests
                    session=requests.Session();session.trust_env=False;transport=session.post
                else:transport=self.transport
                reply=transport(self.endpoint,json=dict(public,token=self._token),headers={'Accept':'application/json'},
                    timeout=(10,45),allow_redirects=False,verify=True,stream=True)
                result['http_status']=reply.status_code
                result['response_headers']={str(k).lower():self.redact(str(v))[:2048] for k,v in getattr(reply,'headers',{}).items()
                    if str(k).lower() in HEADER_ALLOWLIST}
                for chunk in reply.iter_content(chunk_size=65536):
                    body.extend(chunk)
                    if len(body)>MAX_RESPONSE_BYTES:complete=False;break
                result.update(observed_body_bytes=len(body),observed_body_sha256=hashlib.sha256(body).hexdigest(),body_read_complete=complete)
                if not complete:result['status']='response_too_large'
                else:
                    try:value=strict_json(body)
                    except (ValueError,TypeError,UnicodeDecodeError):
                        result['status']='nonjson_or_invalid_json'
                        message=self.redact(body.decode('utf-8',errors='replace'))
                        result['private_diagnostic']=dict(msg=message[:4096],body_kind='non-json',
                            category=diagnostic_category(reply.status_code,message))
                    else:
                        if isinstance(value,dict):
                            result['provider_code']=value.get('code')
                            result['body_metadata']=body_metadata(value)
                            result['metadata_container_types']={k:type(value[k]).__name__ for k in ('data','meta') if k in value}
                            data=value.get('data')
                            if isinstance(data,dict):
                                result['response_fields']=data.get('fields');result['items']=data.get('items')
                                if isinstance(data.get('items'),list):result['row_count']=len(data['items'])
                            message=self.redact(str(value.get('msg','')));error=self.redact(str(value.get('error','')))
                            result['private_diagnostic']=dict(msg=message[:4096],error=error[:4096],
                                category=diagnostic_category(reply.status_code,message+' '+error))
                        result['status'],result['completeness']=self.response_assessor(public,reply.status_code,value,result['response_headers'])
            except Exception as error:
                result['status']='network_or_transport_error';result['exception_type']=type(error).__name__
            finally:
                for handle in (reply,session):
                    if handle is not None:
                        try:handle.close()
                        except Exception as error:
                            result['status']='transport_close_error';result['close_exception_type']=type(error).__name__
                self._last_end=self.clock()
                result['response_closed_at_utc']=now();result['elapsed_through_close_seconds']=self.clock()-started
            return self.redact(result)


def upstream_count_conflict(result):
    """Narrow observation permission; the contradictory status remains unchanged."""
    try:
        groups=result['body_metadata'];data=dict(groups.get('data',{}),
            fields=result['response_fields'],items=result['items'])
        payload=dict(groups.get('top',{}),code=result['provider_code'],data=data)
        if 'meta' in groups:payload['meta']=groups['meta']
        status,_=assess(result['request'],result['http_status'],payload,result['response_headers'])
        shapes=result.get('metadata_container_types',{})
        return bool(result['status']=='page_metadata_conflict' and status=='page_metadata_conflict'
            and shapes.get('meta','dict') in {'dict','NoneType'}
            and result.get('body_read_complete') is True and result.get('http_attempts')==1
            and result['response_headers'].get('x-data-source')=='upstream'
            and result['row_count']==len(result['items']) and 0<len(result['items'])<1000
            and not result['response_headers'].get('x-data-snapshot')
            and all('snapshot_id' not in values for values in groups.values())
            and groups.get('data',{}).get('count')==0
            and groups.get('data',{}).get('has_more') is False
            and all(values.get('count',0)==0 and values.get('has_more',False) is False
                for values in groups.values()))
    except (KeyError,TypeError,ValueError,AttributeError):return False


def load_observation_prefix(directory):
    """Only the reviewed single failed first request can seed the remaining six."""
    directory=Path(directory);message='expected specific first-page upstream count conflict'
    try:
        receipt=strict_json((directory/'receipt.json').read_bytes())
        files=list((directory/'raw').glob('*.json'))
        if (receipt['status']!='stopped-on-unqualified-response' or receipt['http_attempts']!=1
                or receipt['attempted_requests']!=1 or receipt['unattempted_requests']!=6
                or receipt['request_plan_finished'] is not False or receipt['full_financial_history_certified'] is not False
                or len(files)!=1):raise ValueError(message)
        raw=files[0].read_bytes();first=strict_json(raw);request=fixed_requests()[0]
        if (first['request']!=request or first['request_id']!=request_id(request)
                or first['full_financial_history_certified'] is not False
                or first['completeness']!='unknown-no-closed-page-proof' or not upstream_count_conflict(first)):raise ValueError(message)
        outcome=dict(request_id=request_id(request),status=first['status'],row_count=first['row_count'],
            completeness=first['completeness'],http_status=first['http_status'])
        if receipt['outcomes']!=[outcome]:raise ValueError(message)
        plan=strict_json((directory/'plan.json').read_bytes())
        if plan['endpoint']!=ENDPOINT or plan['requests']!=fixed_requests():raise ValueError(message)
    except (OSError,KeyError,TypeError,ValueError) as error:raise ValueError(message) from error
    return [outcome],dict(request_id=first['request_id'],raw_sha256=hashlib.sha256(raw).hexdigest(),
        original_status=first['status'],original_modified=False)


def ancestry_claim_path(directory,prior):
    return Path(directory).resolve().parent/'.economic-annual-observation-claims'/(prior['raw_sha256']+'.json')


def exclusive_record(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(descriptor,'w') as handle:
        json.dump(value,handle,ensure_ascii=False,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())


def bind_observation_output(directory,prior,output):
    """同一首条原件只能消费到一个目录；识别本护栏建立前已存在的观察目录。"""
    directory=Path(directory).resolve();output=Path(output).resolve();claim=ancestry_claim_path(directory,prior)
    if not claim.exists():
        existing=[]
        for sibling in directory.parent.iterdir():
            plan=sibling/'plan.json'
            if sibling.is_dir() and sibling!=directory and plan.is_file():
                try:saved=strict_json(plan.read_bytes())
                except (OSError,ValueError):continue
                if saved.get('observation_only') is True and saved.get('prior_evidence',{}).get('raw_sha256')==prior['raw_sha256']:
                    existing.append(sibling.resolve())
        if existing and set(existing)!={output}:raise ValueError('existing observation already bound to this ancestry')
        try:exclusive_record(claim,dict(schema_version=1,ancestry_raw_sha256=prior['raw_sha256'],
            observation_output=str(output),bound_at_utc=now()))
        except FileExistsError:pass
    try:saved=strict_json(claim.read_bytes())
    except (OSError,ValueError) as error:raise ValueError('unreadable observation ancestry claim') from error
    if saved.get('ancestry_raw_sha256')!=prior['raw_sha256'] or saved.get('observation_output')!=str(output):
        raise ValueError('observation ancestry is already bound to another output')
    return claim


def outcome_for(result):
    return dict(request_id=result['request_id'],status=result['status'],row_count=result.get('row_count'),
        completeness=result.get('completeness'),http_status=result.get('http_status'))


def no_response_transport_failure(result):
    absent={'http_status','provider_code','observed_body_bytes','observed_body_sha256','body_read_complete',
        'metadata_container_types','private_diagnostic'}
    return bool(result.get('status')=='network_or_transport_error' and type(result.get('http_attempts')) is int
        and result['http_attempts']==1 and not absent.intersection(result)
        and result.get('response_headers')=={} and result.get('body_metadata')=={}
        and result.get('response_fields')==[] and result.get('items')==[] and result.get('row_count') is None
        and result.get('full_financial_history_certified') is False)


def accepted_observation(result):
    if upstream_count_conflict(result):return True
    try:
        groups=result['body_metadata'];data=dict(groups.get('data',{}),fields=result['response_fields'],items=result['items'])
        payload=dict(groups.get('top',{}),code=result['provider_code'],data=data)
        if 'meta' in groups:payload['meta']=groups['meta']
        status,completeness=assess(result['request'],result['http_status'],payload,result['response_headers'])
        return bool(result.get('metadata_container_types',{}).get('meta','dict') in {'dict','NoneType'}
            and result['status'] in OBSERVED and status==result['status'] and result['completeness']==completeness
            and result.get('body_read_complete') is True and result.get('http_attempts')==1
            and result.get('row_count')==len(result['items']) and result.get('full_financial_history_certified') is False)
    except (KeyError,ValueError,TypeError,AttributeError):return False


def load_transport_resume(output,prefix,prior):
    """只恢复唯一末尾无HTTP响应的transport失败；成功页面与严格首条不重发。"""
    output=Path(output);message='only one explicit terminal no-response transport recovery is allowed'
    if (output/'transport-resume-claim.json').exists():raise ValueError(message)
    try:
        receipt=strict_json((output/'receipt.json').read_bytes());plan=strict_json((output/'plan.json').read_bytes())
        outcomes=receipt['outcomes'];files=sorted((output/'raw').glob('*.json'));requests=fixed_requests()
        if (receipt['status']!='stopped-on-unqualified-response' or receipt['observation_only'] is not True
                or receipt['request_plan_finished'] is not False or receipt['full_financial_history_certified'] is not False
                or receipt.get('transport_failure_retry_used',False) is not False or outcomes[:1]!=prefix
                or not 2<=len(outcomes)<=7 or receipt['attempted_requests']!=len(outcomes)
                or receipt['unattempted_requests']!=7-len(outcomes) or len(files)!=len(outcomes)-1
                or type(receipt['http_attempts']) is not int or receipt['http_attempts']!=len(files)
                or receipt['total_http_attempts']!=len(outcomes) or receipt['prior_evidence']!=prior
                or plan['endpoint']!=ENDPOINT or plan['requests']!=requests
                or plan['observation_only'] is not True or plan['prior_evidence']!=prior):raise ValueError(message)
        for number,(path,outcome) in enumerate(zip(files,outcomes[1:]),2):
            raw=strict_json(path.read_bytes());request=requests[number-1]
            if (path.name!='{:02d}__{}.json'.format(number,request_id(request)) or raw['request']!=request
                    or raw['request_id']!=request_id(request) or outcome_for(raw)!=outcome):raise ValueError(message)
            if number==len(outcomes):
                if not no_response_transport_failure(raw):raise ValueError(message)
            elif not accepted_observation(raw):raise ValueError(message)
    except (OSError,KeyError,ValueError,TypeError) as error:raise ValueError(message) from error
    return outcomes[:-1],receipt,files[-1]


def archive_transport_failure(output,failed_path,previous):
    output=Path(output);digest=hashlib.sha256(failed_path.read_bytes()).hexdigest()
    directory=output/'history'/('transport-failure-'+digest)
    for source in (failed_path,output/'receipt.json',output/'plan.json',output/'controller.json',output/'execution-claim.json'):
        if source.is_file():
            target=directory/source.name;target.parent.mkdir(parents=True,exist_ok=True)
            descriptor=os.open(target,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            with os.fdopen(descriptor,'wb') as handle:handle.write(source.read_bytes());handle.flush();os.fsync(handle.fileno())
    record=dict(failed_request_id=strict_json(failed_path.read_bytes())['request_id'],status='network_or_transport_error',
        failed_response_sha256=digest,failed_response_archive=(directory/failed_path.name).relative_to(output).as_posix(),
        prior_observation_http_attempts=previous['http_attempts'],prior_total_http_attempts=previous['total_http_attempts'])
    write_private(directory/'history.json',record)
    return record


def run_probe(client,output,*,continue_observation_from=None,resume_transport_failure=False):
    output=Path(output)
    if resume_transport_failure and not continue_observation_from:
        raise ValueError('transport recovery requires original strict observation ancestry')
    if not resume_transport_failure and output.exists() and any(output.iterdir()):
        raise ValueError('existing evidence must be reviewed, not implicitly repeated')
    prefix,prior=load_observation_prefix(continue_observation_from) if continue_observation_from else ([],None)
    observation=prior is not None;previous_attempts=0;history=None;previous=None;failed_path=None
    if resume_transport_failure:
        prefix,previous,failed_path=load_transport_resume(output,prefix,prior)
        previous_attempts=previous['http_attempts']
    if observation:bind_observation_output(continue_observation_from,prior,output)
    output.mkdir(parents=True,exist_ok=True);os.chmod(output,0o700)
    lock=output/'run-active.lock'
    try:exclusive_record(lock,dict(pid=os.getpid(),started_at_utc=now()))
    except FileExistsError as error:raise ValueError('probe output already has an active run claim') from error
    try:
        if resume_transport_failure:
            exclusive_record(output/'transport-resume-claim.json',dict(pid=os.getpid(),started_at_utc=now(),
                original_ancestry=prior,failed_request_id=previous['outcomes'][-1]['request_id'],
                recovery_budget=1,previous_total_http_attempts=previous['total_http_attempts']))
            history=archive_transport_failure(output,failed_path,previous)
        else:exclusive_record(output/'execution-claim.json',dict(pid=os.getpid(),started_at_utc=now()))
        return _execute_probe(client,output,prefix=prefix,prior=prior,previous_attempts=previous_attempts,history=history,
            resumed=resume_transport_failure)
    finally:
        if lock.is_file():lock.unlink()


def _execute_probe(client,output,*,prefix,prior,previous_attempts,history,resumed):
    observation=prior is not None
    requests=fixed_requests();outcomes=list(prefix)
    write_private(output/'plan.json',dict(endpoint=ENDPOINT,requests=requests,registered_requests=7,
        timing='at least8 seconds after previous response read/close completion',automatic_retries=False,automatic_pagination=False,
        old_collection_modified=False,computed_ic=False,computed_strategy_returns=False,
        observation_only=observation,prior_evidence=prior,transport_failure_retry_used=resumed))
    for number,public in enumerate(requests[len(prefix):],len(prefix)+1):
        write_private(output/'controller.json',dict(status='probing',pid=os.getpid(),updated_at_utc=now(),
            attempted_requests=len(outcomes),registered_requests=7,current_request_id=request_id(public)))
        try:result=client.fetch(public)
        except Exception as error:
            result=dict(request_id=request_id(public),request=public,status='client_exception',exception_type=type(error).__name__)
        write_private(output/'raw'/('{:02d}__{}.json'.format(number,request_id(public))),result)
        outcomes.append(dict(request_id=request_id(public),status=result['status'],row_count=result.get('row_count'),
            completeness=result.get('completeness'),http_status=result.get('http_status')))
        if result['status'] not in OBSERVED and not (observation and upstream_count_conflict(result)):break
    finished=len(outcomes)==7 and (result['status'] in OBSERVED or observation and upstream_count_conflict(result))
    status='seven-fixed-pages-observed' if finished else 'stopped-on-unqualified-response'
    conflicts=sum(item['status']=='page_metadata_conflict' for item in outcomes)
    if finished and conflicts:status='seven-fixed-selectors-observed-with-unresolved-metadata'
    receipt=dict(status=status,
        updated_at_utc=now(),registered_requests=7,http_attempts=client.http_attempts,attempted_requests=len(outcomes),
        unattempted_requests=7-len(outcomes),request_plan_finished=finished,full_financial_history_certified=False,
        total_http_attempts=client.http_attempts+previous_attempts+(1 if observation else 0),
        prior_observation_http_attempts=previous_attempts,transport_failure_retry_used=resumed,
        transport_retry_history=history,prior_evidence=prior,observation_only=observation,
        unresolved_metadata_pages=conflicts,
        automatic_retries=False,automatic_pagination=False,old_collection_modified=False,
        computed_ic=False,computed_strategy_returns=False,outcomes=outcomes)
    write_private(output/'receipt.json',receipt);write_private(output/'controller.json',dict(receipt,pid=os.getpid()))
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=data_path('quant-research/experiments/factor-research/economic-annual-contract-probe'))
    parser.add_argument('--endpoint',default=ENDPOINT)
    parser.add_argument('--continue-observation-from',type=Path,
        help='reviewed failed first-page evidence; observe remaining six without certifying completeness')
    parser.add_argument('--resume-transport-failure',action='store_true',
        help='one explicit recovery in the uniquely bound observation output, only after terminal no-response transport failure')
    args=parser.parse_args()
    if args.endpoint!=ENDPOINT:raise ValueError('only the registered Datahubco HTTPS endpoint is allowed')
    if not args.execute:
        print(json.dumps(dict(status='fixed-contract-probe-plan',registered_requests=7,network_performed=False,
            requests=fixed_requests()),ensure_ascii=False));return
    if not args.output.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
        raise ValueError('diagnostics must stay in the private research experiments directory')
    if not args.resume_transport_failure and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('existing evidence must not be overwritten')
    if args.resume_transport_failure and not args.continue_observation_from:
        raise ValueError('transport recovery requires original strict observation ancestry')
    if args.continue_observation_from:
        if not args.continue_observation_from.resolve().is_relative_to(data_path('quant-research/experiments').resolve()):
            raise ValueError('prior evidence must stay in the private research experiments directory')
        prefix,prior=load_observation_prefix(args.continue_observation_from)
        if args.resume_transport_failure:load_transport_resume(args.output,prefix,prior)
    token=os.environ.get('PERSONAL_QUANT_TUSHARE_TOKEN')
    if not token:
        if not sys.stdin.isatty():raise ValueError('existing credential environment or hidden terminal required')
        token=getpass.getpass('既有Datahubco凭据（不回显、不保存）：')
    result=run_probe(AnnualProbeClient(token,endpoint=args.endpoint),args.output,
        continue_observation_from=args.continue_observation_from,resume_transport_failure=args.resume_transport_failure)
    print(json.dumps({key:result[key] for key in ('status','registered_requests','http_attempts','unattempted_requests',
        'request_plan_finished','full_financial_history_certified')},ensure_ascii=False))
    if not result['request_plan_finished']:raise SystemExit(1)


if __name__=='__main__':main()
