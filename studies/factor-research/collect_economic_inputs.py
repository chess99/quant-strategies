"""固定历史800两表原始版本收集；独立缓存、可续接请求图，不计算因子或收益。

默认仅检查登记；--execute使用既有订阅。重用旧安全客户端的HTTPS、脱敏、
有限HTTP重试和原子缓存，只在本进程独立导入的模块中扩展两表请求验证。
失败节点须显式--resume；可降低并发或延长间隔，不改冻结请求图。默认首个429即停；
显式合作限流模式用单worker，前两次429尊重服务器等待且至少退避30/60秒，整轮
第三次429停止。保留白名单证据与等待历史，不记录原始错误消息。
"""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
import getpass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.store import sha256_file
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
IDENTITY = ("ts_code", "ann_date", "f_ann_date", "end_date", "report_type", "comp_type", "update_flag")
FIELDS = dict(balancesheet=IDENTITY+("total_assets",), cashflow=IDENTITY+("n_cashflow_act", "net_profit"))
REPORT_TYPES = ("1", "4", "5")
SUCCESS = {"success", "empty", "potential_truncation"}
MAX_RATE_LIMIT_WAIT_SECONDS=900.
ACCESS_FAILURES={'subscription-expired','quota-or-balance','permission-denied','http-authentication','http-forbidden'}


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def day(value, *, nullable=False):
    if value is None or value == "":
        if nullable:return None
        raise ValueError("missing explicit API date")
    if isinstance(value, bool) or not re.fullmatch(r"\d{8}", str(value)):
        raise ValueError("date is not YYYYMMDD")
    return datetime.strptime(str(value), "%Y%m%d").date()


def statement_request(api, params, fields):
    if api not in FIELDS or not isinstance(params, dict) or set(params) != {"ts_code", "start_date", "end_date", "report_type"}:
        raise ValueError("unregistered economic statement request")
    if (not re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", str(params["ts_code"]))
            or params["report_type"] not in REPORT_TYPES or fields != ",".join(FIELDS[api])
            or day(params["start_date"]) > day(params["end_date"])):
        raise ValueError("invalid statement identity/date/type/fields")
    return dict(api_name=api, params=dict(params), fields=fields)


def request_id(public):
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()


def root_requests(symbols, start, end, *, apis=tuple(FIELDS), report_types=REPORT_TYPES):
    result=[]
    for symbol in symbols:
        for api in apis:
            for kind in report_types:
                result.append(statement_request(api, dict(ts_code=symbol, start_date=start, end_date=end,
                    report_type=kind), ",".join(FIELDS[api])))
    return result


def validate_response(response, public):
    status = response.get("status", "missing-status")
    warnings = Counter()
    if status not in SUCCESS:return status, dict(warnings)
    names, items = response.get("response_fields"), response.get("items")
    if not isinstance(names,list) or not isinstance(items,list) or len(set(names)) != len(names):
        return "response-schema-mismatch", dict(warnings)
    if items and set(FIELDS[public["api_name"]]).difference(names):
        return "response-schema-mismatch", dict(warnings)
    for values in items:
        if not isinstance(values,list) or len(values) != len(names):
            return "response-schema-mismatch", dict(warnings)
        row = dict(zip(names,values))
        try:
            if row["ts_code"] != public["params"]["ts_code"] or Decimal(str(row["report_type"])) != Decimal(public["params"]["report_type"]):
                return "response-identity-mismatch", dict(warnings)
            period = day(row["end_date"], nullable=True)
            announced = day(row["ann_date"], nullable=True)
            actual = day(row["f_ann_date"], nullable=True)
            if period is not None and any(value is not None and value < period for value in (announced,actual)):
                return "response-date-mismatch", dict(warnings)
            warnings["unknown_report_period_rows"] += period is None
            warnings["unknown_ann_date_rows"] += announced is None
            warnings["unknown_f_ann_date_rows"] += actual is None
            warnings["publication_after_requested_end_rows"] += any(value is not None and value > day(public["params"]["end_date"]) for value in (announced,actual))
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return "response-date-mismatch", dict(warnings)
    return status, dict(warnings)


class CollectionStopped(RuntimeError):
    pass


def operating_limits(plan, *, effective_workers=None, request_interval=None,cooperative_rate_limit=False):
    workers=(1 if cooperative_rate_limit else plan['workers']) if effective_workers is None else effective_workers
    interval=(8. if cooperative_rate_limit else plan['minimum_http_interval_seconds']) if request_interval is None else request_interval
    if (type(workers) is not int or not 1<=workers<=plan['workers']
            or type(cooperative_rate_limit) is not bool or cooperative_rate_limit and workers!=1
            or isinstance(interval,bool) or not isinstance(interval,(int,float))
            or not math.isfinite(interval) or interval<plan['minimum_http_interval_seconds']):
        raise ValueError('operating limits may only lower concurrency or increase the finite request interval')
    return dict(effective_workers=workers,request_interval_seconds=float(interval),cooperative_rate_limit=cooperative_rate_limit)


def http_failure_evidence(status,headers,body):
    """只保存标准等待时间、整数业务码与已识别类别；不保存消息或任意headers。"""
    evidence=dict(http_status=status)
    retry=next((v for k,v in (headers or {}).items() if str(k).lower()=='retry-after'),None)
    if retry is not None:
        evidence['retry_after_present']=True
        text=str(retry).strip()
        if re.fullmatch(r'\d{1,9}',text):evidence['retry_after_seconds']=int(text)
        else:
            try:
                stamp=parsedate_to_datetime(text)
                if stamp.tzinfo is not None:evidence['retry_after_utc']=stamp.astimezone(timezone.utc).isoformat()
            except (TypeError,ValueError,OverflowError):pass
    category=('http-rate-limit-unclassified' if status==429 else 'http-authentication' if status==401
              else 'http-forbidden' if status==403 else 'provider-error-unclassified' if status==200 else 'http-error')
    try:
        value=json.loads(body)
        if isinstance(value,dict):
            code=value.get('code')
            if type(code) is int and abs(code)<=1000000:evidence['provider_code']=code
            message=' '.join(str(value.get(k,'')) for k in ('msg','message','error')).lower()
            for candidate,pattern in (
                ('subscription-expired',r'到期|过期|expir'),
                ('quota-or-balance',r'余额|配额|额度|quota|insufficient\s+(?:balance|credit)|credits?\s+exhaust'),
                ('permission-denied',r'权限|permission|forbidden|unauthori[sz]ed|invalid\s+token|积分不足'),
                ('rate-limit',r'频率|频次|限流|限速|请求过多|too many requests|rate.?limit|requests per')):
                if status not in {401,403} and re.search(pattern,message):category=candidate;break
    except (ValueError,TypeError,UnicodeDecodeError):pass
    evidence['failure_class']=category
    return evidence


class RequestPacer:
    """所有worker及HTTP重试共享发起节奏；停止信号唤醒等待者。"""
    def __init__(self, interval=1.1, *, monotonic=time.monotonic, sleep=None):
        if isinstance(interval,bool) or not math.isfinite(interval) or interval < 1.1:
            raise ValueError("registered minimum finite interval is1.1 seconds")
        self.interval, self.clock, self.sleep = interval, monotonic, sleep
        self.lock, self.stop, self.next_start = threading.Lock(), threading.Event(), 0.
    def __call__(self):
        with self.lock:
            if self.stop.is_set():raise CollectionStopped()
            delay=max(0.,self.next_start-self.clock())
            if self.sleep is None:
                if self.stop.wait(delay):raise CollectionStopped()
            else:self.sleep(delay)
            if self.stop.is_set():raise CollectionStopped()
            self.next_start=self.clock()+self.interval


def make_client(endpoint, token, cache_dir, *, limiter, transport=None, sleep=time.sleep,cooperative_rate_limit=False):
    path=ROOT/"studies/personal-active-quant/h1_tushare.py"
    spec=importlib.util.spec_from_file_location("economic_private_safe_client",path)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base._request=statement_request  # 独立模块对象；原文件及其他调用者白名单不变。
    stop=getattr(limiter,'stop',threading.Event())
    context=threading.local()
    evidence_lock=threading.Lock()
    run_started_at=now()
    rate_state=dict(enabled=cooperative_rate_limit,http_429_count=0,max_http_429_per_run=3 if cooperative_rate_limit else 1,
        maximum_single_wait_seconds=MAX_RATE_LIMIT_WAIT_SECONDS,phase='idle',stop_reason=None)

    def ledger(kind,**details):
        record=dict(kind=kind,recorded_at_utc=now(),client_started_at_utc=run_started_at,
            request_id=request_id(context.public),http_attempt=len(context.events),**details)
        path=Path(cache_dir).parent/'http-attempt-history.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        with evidence_lock:
            with path.open('a') as handle:
                handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())

    def plan_rate_limit(event):
        rate_state['http_429_count']+=1
        count=rate_state['http_429_count'];event['run_429_count']=count
        reason=None
        if not cooperative_rate_limit:reason='first-429-default-stop'
        elif event['failure_class'] in ACCESS_FAILURES:reason='access-or-subscription-failure'
        elif count>=3:reason='run-429-budget-exhausted'
        else:
            retry=event.get('retry_after_seconds')
            if retry is None and 'retry_after_utc' in event:
                retry=max(0.,(datetime.fromisoformat(event['retry_after_utc'])-datetime.now(timezone.utc)).total_seconds())
            if event.get('retry_after_present') and retry is None:reason='unparseable-retry-after'
            else:
                delay=max(float(retry or 0.),30.*2**(count-1))
                if delay>MAX_RATE_LIMIT_WAIT_SECONDS:reason='retry-after-exceeds-operating-wait-budget'
                else:event['planned_retry_wait_seconds']=delay
        if reason is not None:
            event['retry_decision']='stop';rate_state.update(phase='stopped',stop_reason=reason);stop.set()
        else:event['retry_decision']='bounded-retry'
        ledger('http-429-response',evidence=dict(event))

    def backoff(original_delay):
        if stop.is_set():return
        event=context.events[-1] if context.events else {}
        if event.get('http_status')!=429:sleep(original_delay);return
        delay=event.get('planned_retry_wait_seconds')
        if delay is None:stop.set();return
        deadline=(datetime.now(timezone.utc)+timedelta(seconds=delay)).isoformat()
        rate_state.update(phase='backoff',planned_wait_seconds=delay,next_retry_at_utc=deadline)
        ledger('backoff-started',planned_wait_seconds=delay,run_429_count=event['run_429_count'],next_retry_at_utc=deadline)
        started=time.monotonic()
        try:
            if sleep is time.sleep:interrupted=stop.wait(delay)
            else:sleep(delay);interrupted=stop.is_set()
        except BaseException:
            ledger('backoff-interrupted',actual_wait_seconds=time.monotonic()-started,run_429_count=event['run_429_count'])
            rate_state.update(phase='stopped',stop_reason='backoff-interrupted');stop.set();raise
        event['actual_retry_wait_seconds']=time.monotonic()-started
        event['retry_wait_completed']=not interrupted
        ledger('backoff-interrupted' if interrupted else 'backoff-completed',
            actual_wait_seconds=event['actual_retry_wait_seconds'],planned_wait_seconds=delay,run_429_count=event['run_429_count'])
        rate_state['phase']='stopped' if interrupted else 'idle'
        rate_state.pop('next_retry_at_utc',None)
        if interrupted:rate_state['stop_reason']='backoff-interrupted'

    def checked_limiter():
        if stop.is_set():raise CollectionStopped()
        limiter()
        if stop.is_set():raise CollectionStopped()

    def instrumented_transport(*args,**kwargs):
        session=None
        try:
            if transport is None:
                import requests
                session=requests.Session();session.trust_env=False
                reply=session.post(*args,**kwargs)
            else:reply=transport(*args,**kwargs)
        except Exception as error:
            if session is not None:session.close()
            context.events.append(dict(failure_class='transport-exception',exception_type=type(error).__name__))
            raise
        event=dict(http_status=reply.status_code);context.events.append(event)
        if reply.status_code in {401,403} or reply.status_code==429 and not cooperative_rate_limit:stop.set()
        if reply.status_code!=200:
            body=bytearray()
            try:
                for chunk in reply.iter_content(chunk_size=4096):
                    body.extend(chunk[:max(0,8192-len(body))])
                    if len(body)>=8192:break
            except Exception:pass
            event.update(http_failure_evidence(reply.status_code,getattr(reply,'headers',{}),body))
            if reply.status_code==429:plan_rate_limit(event)
            elif reply.status_code in {401,403} or event['failure_class'] in ACCESS_FAILURES:
                rate_state.update(phase='stopped',stop_reason='access-or-subscription-failure');stop.set()

        class Reply:
            status_code=reply.status_code
            def iter_content(self,**options):
                body=bytearray();oversize=False
                for chunk in reply.iter_content(**options):
                    if len(body)+len(chunk)<=8192:body.extend(chunk)
                    else:oversize=True
                    yield chunk
                if not oversize:
                    try:
                        payload=json.loads(body)
                        if isinstance(payload,dict) and type(payload.get('code')) is int and payload['code']!=0:
                            event.update(http_failure_evidence(200,getattr(reply,'headers',{}),body))
                            rate_state.update(phase='stopped',stop_reason='provider-error');stop.set()
                    except (ValueError,TypeError,UnicodeDecodeError):pass
            def close(self):
                try:reply.close()
                finally:
                    if session is not None:session.close()
        return Reply()

    class StatementClient(base.TushareClient):
        def fetch(self, api_name, params, fields="", *, refresh=False):
            public=statement_request(api_name,params,fields)
            context.events=[];context.public=public
            try:result=super().fetch(api_name,params,fields,refresh=refresh)
            except CollectionStopped:
                # 首个429先保留实际失败，再停止下一HTTP；不能把它当cancelled吞掉。
                if not context.events or context.events[-1].get('http_status')!=429:raise
                result=dict(public,schema_version=1,fetched_at_utc=now(),response_fields=[],items=[],
                    status='http_error',http_status=429,attempts=len(context.events),
                    coverage=dict(provider_cap='unknown',complete_history_proven=False))
            if context.events:
                # 旧安全Client重试后不会清除早先HTTP码；终态须反映最后一次实际响应。
                last=context.events[-1]
                if 'http_status' in last:result['http_status']=last['http_status']
                else:result.pop('http_status',None)
                if (result['status']=='http_error' and last.get('http_status')==429 and not stop.is_set()):
                    last['retry_decision']='stop';rate_state.update(phase='stopped',stop_reason='fetch-attempt-budget-exhausted');stop.set()
                    ledger('fetch-attempt-budget-exhausted',evidence=dict(last))
                result['http_attempt_log']=context.events
                if 'failure_class' in last:result['http_failure_evidence']=last
                else:result.pop('http_failure_evidence',None)
            result=self._redact(result)
            original=result["status"]
            status,warning=validate_response(result,public)
            names=result.get("response_fields",[])
            if (isinstance(names,list) and names and all(isinstance(row,list) and len(row)==len(names)
                    for row in result.get("items",[]))):
                kept=[name for name in FIELDS[api_name] if name in names]
                result["items"]=[[row[names.index(name)] for name in kept] for row in result["items"]]
                result["response_fields"]=kept
            elif status=="response-schema-mismatch":
                # 损坏缓存不继续伪装success；保留错误身份和原因，下一显式续接可重取。
                result["response_fields"],result["items"]=list(FIELDS[api_name]),[]
            result["status"],result["received_status"]=status,original
            result["collection_validation"]=warning
            if status not in SUCCESS:
                self.stop_event.set()
                if rate_state['phase']!='stopped':rate_state.update(phase='stopped',stop_reason='terminal-'+status)
            write(self.cache_dir/(request_id(public)+".json"),result)
            result['_collection_fetch']=dict(cache_reused=not context.events,http_attempts=len(context.events))
            return result

    client=StatementClient(endpoint,token,cache_dir=cache_dir,limiter=checked_limiter,transport=instrumented_transport,
        max_attempts=3,sleep=backoff)
    client.stop_event=stop
    client.cooperative_rate_limit=cooperative_rate_limit
    client.rate_limit_status=lambda:dict(rate_state)
    return client


def load_plan(path, initial_panel=None):
    plan=json.loads(Path(path).read_text())
    source=(ROOT/plan["symbols_source"]).resolve()
    if not source.is_relative_to(ROOT) or sha256_file(source)!=plan["symbols_sha256"]:
        raise ValueError("registered1403 source registry changed")
    symbols=json.loads(source.read_text())["symbols"]
    expected=dict(balancesheet=list(FIELDS["balancesheet"]),cashflow=list(FIELDS["cashflow"]))
    if (len(symbols)!=1403 or len(set(symbols))!=1403 or plan["symbol_count"]!=1403
            or plan["apis"]!=list(FIELDS) or plan["report_types"]!=list(REPORT_TYPES) or plan["fields"]!=expected
            or plan["start"]!="20130101" or plan["end"]!="20261023" or plan["initial_logical_requests"]!=8418
            or plan["max_logical_requests"]!=10000 or plan["workers"]!=4
            or plan["minimum_http_interval_seconds"]!=1.1 or plan["max_attempts"]!=3):
        raise ValueError("economic collection differs from frozen scope/limits")
    initial=Path(initial_panel or data_path("quant-research/experiments/factor-research/initial-panel"))
    summary=json.loads((initial/"summary.json").read_text())
    acceptance=json.loads((initial/"acceptance.json").read_text())
    registered={value[-2:]+value[:6] for value in symbols}
    if (summary["run_signature"]!=plan["accepted_initial_model_input_signature"]
            or acceptance.get("passed") is not True or acceptance["summary_sha256"]!=sha256_file(initial/"summary.json")
            or acceptance["run_signature"]!=summary["run_signature"]
            or summary["versions"]["symbols_sha256"]!=plan["symbols_sha256"]
            or set(row["symbol"] for row in summary["partitions"])!=registered):
        raise ValueError("accepted initial source universe/signature differs")
    return plan,sorted(symbols)


def validate_checkpoint_graph(nodes,requests):
    """节点身份和日期分裂须来自原根；checkpoint不能改变科研请求范围。"""
    roots={request_id(public):public for public in requests}
    try:
        if not isinstance(nodes,dict) or not set(roots).issubset(nodes):raise ValueError()
        for key,node in nodes.items():
            public=statement_request(**dict(api=node['public']['api_name'],params=node['public']['params'],fields=node['public']['fields']))
            if key!=request_id(public) or node['root'] not in roots:raise ValueError()
            if node['state'] not in {'queued','in-flight','failed','complete','split','unresolved'}:raise ValueError()
            if node['state']=='complete' and node.get('status') not in {'success','empty'}:raise ValueError()
            if node['state']=='split' and node.get('status')!='potential_truncation':raise ValueError()
            if node['state']=='unresolved' and node.get('status') not in {'single-day-truncation','split-budget-exhausted'}:raise ValueError()
            if key in roots and (public!=roots[key] or node['root']!=key or node['parent'] is not None):raise ValueError()
            children=node['children']
            if not isinstance(children,list) or len(children)!=len(set(children)):raise ValueError()
            if node['state']=='split':
                first,last=(day(public['params'][name]) for name in ('start_date','end_date'))
                if first==last or len(children)!=2:raise ValueError()
                middle=first+(last-first)//2
                for child,(low,high) in zip(children,((first,middle),(middle+timedelta(days=1),last))):
                    expected=dict(public,params=dict(public['params'],start_date=low.strftime('%Y%m%d'),end_date=high.strftime('%Y%m%d')))
                    if nodes[child]['public']!=expected or nodes[child]['parent']!=key or nodes[child]['root']!=node['root']:raise ValueError()
            elif children:raise ValueError()
        reached=set()
        def visit(key):
            if key in reached:raise ValueError()
            reached.add(key)
            for child in nodes[key]['children']:visit(child)
        for key in roots:visit(key)
        if reached!=set(nodes):raise ValueError()
    except (ValueError,KeyError,TypeError,RecursionError) as error:
        raise ValueError('checkpoint request graph differs from the frozen roots and date splits') from error


def collect(client, requests, *, tmp_output, max_requests=10000, workers=4, binding=None, agent_task=None,
            resume_failed=False,operating=None):
    """有界请求图；完成缓存直接续接，分裂父节点不冒充完整叶窗。"""
    if not 1<=workers<=4 or not len(requests)<=max_requests<=10000:
        raise ValueError("invalid registered concurrency/request budget")
    if getattr(client,'cooperative_rate_limit',False) and workers!=1:
        raise ValueError('cooperative rate-limit mode requires one worker')
    output=Path(tmp_output) if tmp_output is not None else None
    if output:output.mkdir(parents=True,exist_ok=True)
    roots=[request_id(public) for public in requests]
    if len(roots)!=len(set(roots)):raise ValueError("duplicate root request")
    nodes={key:dict(public=public,parent=None,root=key,state="queued",children=[]) for key,public in zip(roots,requests)}
    binding=binding or hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest()
    checkpoint=output/"checkpoint.json" if output else None
    resumed=False;refresh_nodes={}
    if checkpoint and checkpoint.is_file():
        saved=json.loads(checkpoint.read_text())
        if saved["binding"]!=binding or saved["roots"]!=roots or saved["max_requests"]!=max_requests:
            raise ValueError("checkpoint scope or request budget changed")
        nodes=saved["nodes"];resumed=True
        if len(nodes)>max_requests:raise ValueError("checkpoint exceeds logical request budget")
        validate_checkpoint_graph(nodes,requests)
        if any(node['state']=='failed' for node in nodes.values()) and not resume_failed:
            raise ValueError('explicit --resume is required before retrying failed requests')
        for key,node in nodes.items():
            if node['state']=='failed':refresh_nodes[key]='failed'
            if node["state"] in {"in-flight","failed"}:node["state"]="queued"
            if node["state"]=="complete" and hasattr(client,"cache_dir"):
                path=Path(client.cache_dir)/(key+".json")
                if not path.is_file() or node.get("response_sha256")!=sha256_file(path):
                    node["state"]="queued";refresh_nodes[key]='cache-integrity-mismatch'
    pending=deque(key for key,node in nodes.items() if node["state"]=="queued")
    stop=getattr(client,"stop_event",threading.Event())
    statuses,warnings=Counter(),Counter()
    failures=[];completed_now=0;started=time.monotonic();last_checkpoint=0.;last_heartbeat=0.
    process_started=now()
    if output:
        with (output/"run-history.jsonl").open("a") as handle:
            handle.write(json.dumps(dict(event="started",pid=os.getpid(),started_at=process_started,
                resumed_checkpoint=resumed,binding=binding,operating=operating,explicit_resume=resume_failed),ensure_ascii=False)+"\n")

    def preserve_previous_response(key,reason):
        if output is None or not hasattr(client,'cache_dir'):return
        node=nodes[key];path=Path(client.cache_dir)/(key+'.json')
        if not path.is_file():return
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        relative=Path('attempt-responses')/key/(digest+'.json')
        archive=output/relative;archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.is_file():archive.write_bytes(raw)
        history=node.setdefault('attempt_history',[])
        previous=next((part for part in history if part.get('response_sha256')==digest),None)
        if previous is None:
            try:
                cached=json.loads(raw)
                if not isinstance(cached,dict):cached={}
            except (ValueError,UnicodeDecodeError):cached={}
            observed=cached.get('attempts')
            observed=observed if type(observed) is int and observed>=0 else None
            trusted=reason=='failed' and node.get('response_sha256')==digest
            previous=dict(record_kind='legacy-cache-before-explicit-refresh' if trusted else 'untrusted-cache-before-explicit-refresh',run_started_at=None,
                fetched_at_utc=cached.get('fetched_at_utc'),status=cached.get('status'),
                http_attempts=observed if trusted and observed is not None else 0,
                response_recorded_attempts=observed,response_sha256=digest,refresh_reason=reason)
            if 'http_status' in cached:previous['http_status']=cached['http_status']
            history.append(previous)
        previous['response_archive']=relative.as_posix()

    for key,reason in refresh_nodes.items():preserve_previous_response(key,reason)

    def complete(key):
        node=nodes[key]
        return node["state"]=="complete" or node["state"]=="split" and all(complete(child) for child in node["children"])

    def state(status,active):
        states=Counter(node["state"] for node in nodes.values())
        rate=getattr(client,'rate_limit_status',lambda:{})()
        if status=='collecting' and rate.get('phase')=='backoff':status='rate-limit-backoff'
        return dict(status=status,pid=os.getpid(),agent_task=agent_task,started_at=process_started,updated_at=now(),
            resumed_checkpoint=resumed,elapsed_seconds=time.monotonic()-started,binding=binding,operating=operating,
            rate_limit=rate,
            root_requests=len(roots),root_requests_complete=sum(complete(key) for key in roots),
            logical_requests_known=len(nodes),max_logical_requests=max_requests,completed_this_run=completed_now,
            terminal_windows=states["complete"],pending_windows=states["queued"]+states["in-flight"],active_workers=active,
            status_counts=dict(statuses),validation_warning_counts=dict(warnings),failures=failures,
            all_node_status_counts=dict(Counter(node.get("status","unattempted") for node in nodes.values())),
            request_scope_complete=all(complete(key) for key in roots),complete_issuer_vintages_certified=False,
            data_only=True,computed_ic=False,computed_strategy_returns=False)

    def persist(status,active,force=False):
        nonlocal last_checkpoint,last_heartbeat
        snapshot=state(status,active)
        if output:
            if force or time.monotonic()-last_heartbeat>=5:
                handle=output/"handle.json"
                if handle.is_file():
                    external=json.loads(handle.read_text())
                    if external.get("pid")==os.getpid():snapshot["runtime_handle"]=external
                write(output/"progress.json",snapshot);write(output/"controller.json",snapshot)
                last_heartbeat=time.monotonic()
            if force or time.monotonic()-last_checkpoint>=30 or completed_now%50==0:
                write(checkpoint,dict(schema_version=1,binding=binding,roots=roots,max_requests=max_requests,nodes=nodes))
                last_checkpoint=time.monotonic()
        return snapshot

    def fetch(key):
        if stop.is_set():return dict(status="cancelled")
        public=nodes[key]["public"]
        try:
            item=client.fetch(public["api_name"],public["params"],public["fields"],refresh=key in refresh_nodes)
            found,note=validate_response(item,public)
            if found not in SUCCESS:stop.set()
            return dict(status=found,item=item,warnings=note)
        except CollectionStopped:return dict(status="cancelled")
        except Exception as error:
            stop.set();return dict(status="client-exception",exception_type=type(error).__name__)

    persist("collecting",0,True)
    active={}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending or active:
            while pending and len(active)<workers and not stop.is_set():
                key=pending.popleft();nodes[key]["state"]="in-flight"
                active[executor.submit(fetch,key)]=key
            if not active:break
            finished,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in finished:
                key=active.pop(future);node=nodes[key];answer=future.result();found=answer["status"]
                if found=="cancelled":node["state"]="queued";continue
                completed_now+=1;statuses[found]+=1;warnings.update(answer.get("warnings",{}))
                node["status"]=found
                item=answer.get("item",{})
                fetch_info=item.pop('_collection_fetch',{})
                attempt=dict(record_kind='cache-recovered' if fetch_info.get('cache_reused') else 'fetched',
                    run_started_at=process_started,fetched_at_utc=item.get('fetched_at_utc'),status=found,
                    http_attempts=fetch_info.get('http_attempts',item.get('attempts',0)))
                if fetch_info.get('cache_reused'):attempt['response_recorded_attempts']=item.get('attempts',0)
                for field in ('http_status','provider_code','http_failure_evidence','http_attempt_log'):
                    if field in item:attempt[field]=item[field]
                if hasattr(client,"cache_dir"):
                    path=Path(client.cache_dir)/(key+".json")
                    if path.is_file():node["response_sha256"]=sha256_file(path)
                if 'response_sha256' in node:attempt['response_sha256']=node['response_sha256']
                history=node.setdefault('attempt_history',[])
                if not (fetch_info.get('cache_reused') and any(part.get('response_sha256')==attempt.get('response_sha256') for part in history)):
                    history.append(attempt)
                if found=="potential_truncation":
                    first,last=(day(node["public"]["params"][name]) for name in ("start_date","end_date"))
                    if first==last:
                        node["state"]="unresolved";node["status"]="single-day-truncation"
                    elif len(nodes)+2>max_requests:
                        node["state"]="unresolved";node["status"]="split-budget-exhausted"
                    else:
                        middle=first+(last-first)//2;children=[]
                        for low,high in ((first,middle),(middle+timedelta(days=1),last)):
                            public=dict(node["public"],params=dict(node["public"]["params"],
                                start_date=low.strftime("%Y%m%d"),end_date=high.strftime("%Y%m%d")))
                            child=request_id(public)
                            if child in nodes:raise ValueError("duplicate date-split request graph")
                            nodes[child]=dict(public=public,parent=key,root=node["root"],state="queued",children=[])
                            children.append(child)
                        node["state"],node["children"]="split",children
                        pending.extendleft(reversed(children))
                elif found in {"success","empty"}:node["state"]="complete"
                else:
                    node["state"]="failed"
                    failures.append(dict(request_id=key,**node["public"],status=found,
                        **({"provider_code":item["provider_code"]} if "provider_code" in item else {}),
                        **({"http_status":item["http_status"]} if "http_status" in item else {}),
                        **({'http_failure_evidence':item['http_failure_evidence']} if 'http_failure_evidence' in item else {})))
                if completed_now%50==0 or found not in SUCCESS:
                    print(json.dumps(dict(completed_this_run=completed_now,logical_requests_known=len(nodes),
                        root_requests=len(roots),status_counts=dict(statuses))),flush=True)
            persist("stopping-on-source-failure" if stop.is_set() else "collecting",len(active))
    if failures:status="stopped-on-access-or-input-failure"
    elif all(complete(key) for key in roots):status="request-scope-complete"
    elif any(node.get("status")=="split-budget-exhausted" for node in nodes.values()):status="request-budget-reached"
    else:status="request-scope-incomplete"
    final=persist(status,0,True)
    if output:
        write(output/"receipt.json",final)
        write(output/"request-windows.json",[dict(request_id=key,**node) for key,node in nodes.items()])
        with (output/"run-history.jsonl").open("a") as handle:
            handle.write(json.dumps(dict(event="finished",**final),ensure_ascii=False)+"\n")
    return final


def acquire_lock(output):
    path=Path(output)/"run.lock"
    if path.is_file():
        try:
            previous=json.loads(path.read_text());os.kill(previous["pid"],0)
        except ProcessLookupError:path.unlink()
        else:raise ValueError("collector already running or lock ownership unverified; inspect controller PID")
    descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(descriptor,"w") as handle:json.dump(dict(pid=os.getpid(),started_at=now()),handle)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=HERE/"next-economic-collection-plan.json")
    parser.add_argument("--initial-panel",type=Path)
    parser.add_argument("--output",type=Path,default=data_path("quant-research/experiments/factor-research/next-economic-collection"))
    parser.add_argument("--execute",action="store_true")
    parser.add_argument('--resume',action='store_true',help='显式重试旧failed节点；刷新其失败缓存并保留历史响应与attempts')
    parser.add_argument('--effective-workers',type=int,help='仅允许降低原4worker并发，不改变科研登记')
    parser.add_argument('--request-interval',type=float,help='共享HTTP发起间隔秒数，必须有限且不低于原1.1秒')
    parser.add_argument('--cooperative-rate-limit',action='store_true',help='显式合作限流：单worker默认8秒；全run最多3个429，至少30/60秒退避且尊重Retry-After，单次等待超过900秒则停止')
    parser.add_argument("--endpoint")
    parser.add_argument("--agent-task",default=None,help="仅私有controller的工作进程交接标识")
    args=parser.parse_args()
    plan,symbols=load_plan(args.plan,args.initial_panel)
    operating=operating_limits(plan,effective_workers=args.effective_workers,request_interval=args.request_interval,
        cooperative_rate_limit=args.cooperative_rate_limit)
    requests=root_requests(symbols,plan["start"],plan["end"])
    if not args.execute:
        print(json.dumps(dict(status="registered-data-plan",symbols=len(symbols),root_requests=len(requests),
            max_logical_requests=plan["max_logical_requests"],operating=operating,computed_ic=False)));return
    args.output.mkdir(parents=True,exist_ok=True)
    lock=acquire_lock(args.output)
    binding=dict(plan_sha256=sha256_file(args.plan),symbols_sha256=plan["symbols_sha256"],
        initial_model_input_signature=plan["accepted_initial_model_input_signature"])
    write(args.output/"controller.json",dict(status="awaiting-hidden-credential",pid=os.getpid(),
        agent_task=args.agent_task,updated_at=now(),scope=binding))
    try:
        token=os.environ.get("PERSONAL_QUANT_TUSHARE_TOKEN")
        if not token:
            if not sys.stdin.isatty():raise ValueError("existing credential environment or hidden terminal required")
            token=getpass.getpass("既有订阅访问凭据（不回显、不保存）：")
        gate=RequestPacer(operating['request_interval_seconds'])
        client=make_client(args.endpoint,token,args.output/"cache",limiter=gate,cooperative_rate_limit=args.cooperative_rate_limit)
        scope=args.output/'scope.json'
        if scope.is_file():
            with (args.output/'scope-history.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(archived_at_utc=now(),previous_scope=json.loads(scope.read_text())),ensure_ascii=False)+'\n')
        write(scope,dict(binding=binding,source_quality="vendor financial snapshots, not certified original vintages",
            collector_sha256=sha256_file(Path(__file__)),safe_client_sha256=sha256_file(ROOT/"studies/personal-active-quant/h1_tushare.py"),
            apis=plan["apis"],report_types=plan["report_types"],start=plan["start"],end=plan["end"],fields=plan["fields"],
            root_requests=len(requests),max_logical_requests=plan["max_logical_requests"],
            registered_workers=plan['workers'],registered_minimum_http_interval_seconds=plan['minimum_http_interval_seconds'],
            operating=operating,explicit_resume=args.resume,first_http429_stops_run=not args.cooperative_rate_limit,
            cooperative_run_http429_budget=3 if args.cooperative_rate_limit else None))
        result=collect(client,requests,tmp_output=args.output,max_requests=plan["max_logical_requests"],
            workers=operating['effective_workers'],binding=binding,agent_task=args.agent_task,
            resume_failed=args.resume,operating=operating)
        print(json.dumps({name:result[name] for name in ("status","root_requests_complete","logical_requests_known","request_scope_complete")}),flush=True)
        if not result["request_scope_complete"]:raise SystemExit(1)
    finally:
        if lock.is_file() and json.loads(lock.read_text()).get("pid")==os.getpid():lock.unlink()


if __name__=="__main__":
    main()
