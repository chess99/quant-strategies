"""从公开银行定期报告抽取关注贷款率，保留报告期与真实公告日期。"""

from __future__ import annotations

import argparse
import html as html_module
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin,urlsplit,parse_qs

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup


HOST="https://vip.stock.finance.sina.com.cn"
ROOT=Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT=ROOT/"data/quant-research/experiments/bank-credit-completion/report-inputs"
CORE=["SH601288","SH600036","SH601229","SH601077","SZ002807","SH601997",
      "SZ002966","SH601838","SH601169","SH601825","SH601009","SH600919"]


def number(text):
    text=str(text).strip().replace(",","").replace("，","").replace("%","").replace("％","")
    return float(text) if re.fullmatch(r"[-+]?\d+(?:\.\d+)?",text) else np.nan


def parse_directory(html,symbol,start_year=2017,end_year=2025):
    soup=BeautifulSoup(html,"lxml")
    records=[]
    for link in soup.find_all("a",href=True):
        title=link.get_text(" ",strip=True)
        if not re.search(r"年度报告|年报|半年度报告|半年报|中期报告",title) or "英文" in title or "H股" in title:
            continue
        if any(word in title for word in ["企业年度报告书","社会责任","内部控制","财务决算"]):
            continue
        semi=bool(re.search(r"半年度|半年|中期",title))
        date=None
        for item in list(link.previous_siblings)[:3]:
            match=re.search(r"(20\d{2}-\d{2}-\d{2})",str(item))
            if match:
                date=match[1]
                break
        if date is None:
            continue
        year=re.search(r"(20\d{2})",title)
        inferred=year is None
        year_number=int(year[1]) if year else int(date[:4])-(0 if semi else 1)
        if not start_year<=year_number<=end_year+(1 if semi else 0):
            continue
        url=urljoin(HOST,link["href"])
        ids=parse_qs(urlsplit(url).query).get("id",[])
        if not ids:
            continue
        records.append(dict(symbol=symbol,id=ids[0],title=title,url=url,notice_date=date,
            report_date=f"{year_number}-"+("06-30" if semi else "12-31"),
            kind="H1" if semi else "FY",summary="摘要" in title,report_date_inferred=inferred))
    return list({r["id"]:r for r in records}.values())


def _table_candidates(content,report_date):
    candidates=[]
    target=pd.Timestamp(report_date)
    for table_index,table in enumerate(content.find_all("table")):
        full=table.get_text(" ",strip=True)
        if "关注" not in full or not any(w in full for w in ["正常","次级","可疑","不良贷款"]):
            continue
        if "迁徙率" in full and "五级" not in full:
            continue
        rows=[]
        for tr in table.find_all("tr"):
            cells=[c.get_text(" ",strip=True) for c in tr.find_all(["td","th"],recursive=False)]
            if cells:
                rows.append(cells)
        attention=[(i,r) for i,r in enumerate(rows) if re.fullmatch(r"关注(?:类|类贷款|贷款)?",re.sub(r"\s+","",r[0]))]
        if not attention:
            continue
        i,row=attention[0]
        header=" ".join(" ".join(r) for r in rows[:i])
        dates=re.findall(r"(20\d{2})\s*(?:年|[-/.])\s*(\d{1,2})\s*(?:月|[-/.])\s*(\d{1,2})(?:\s*日)?",header)
        periods=[]
        for y,m,d in dates:
            try:
                date=pd.Timestamp(int(y),int(m),int(d))
            except ValueError:
                continue
            if date not in periods:
                periods.append(date)
        if periods and target not in periods:
            continue
        date_header_explicit=bool(periods)
        if not periods:
            for year in re.findall(r"20\d{2}",header):
                date=pd.Timestamp(int(year),target.month,target.day)
                if date not in periods:
                    periods.append(date)
            if periods and target not in periods:
                continue
            date_header_explicit=bool(periods)
        period_index=periods.index(target) if periods else 0
        values=[number(c) for c in row[1:]]
        if not values:
            continue
        count=len(periods) if periods else (1 if "与上年末相比" in header or "较上期变动" in header else 2)
        ratio=np.nan
        amount=np.nan
        total=np.nan
        method="table_ratio"
        if len(values)>=2*count:
            amount=values[period_index*2]
            ratio=values[period_index*2+1]
        elif len(values)==count:
            if "占比" in header or "比例" in header or "%" in header or "百分比" in header:
                ratio=values[period_index]
            else:
                amount=values[period_index]
                method="table_amount_ratio"
        else:
            continue
        if not np.isfinite(ratio) and not np.isfinite(amount):
            continue
        totals=[r for r in rows if re.fullmatch(r"(?:小计|合计|总计|贷款总额|贷款和垫款总额|客户贷款总额)",re.sub(r"\s+","",r[0]))]
        if totals:
            totals.sort(key=lambda r:0 if r[0]=="小计" else 1)
            nums=[number(c) for c in totals[0][1:]]
            pos=period_index*2 if len(nums)>=2*count else period_index
            if len(nums)>pos:
                total=nums[pos]
        total_method="reported_total" if np.isfinite(total) else None
        if not np.isfinite(total) and np.isfinite(amount):
            amounts=[]
            for category in ["正常","关注","次级","可疑","损失"]:
                matches=[r for r in rows if re.fullmatch(category+r"(?:类|类贷款|贷款)?",re.sub(r"\s+","",r[0]))]
                if not matches:
                    break
                nums=[number(c) for c in matches[0][1:]]
                pos=period_index*2 if len(nums)>=2*count else period_index
                if len(nums)<=pos or not np.isfinite(nums[pos]):
                    break
                amounts.append(nums[pos])
            if len(amounts)==5:
                total=sum(amounts)
                total_method="five_class_sum"
        if not np.isfinite(ratio) and np.isfinite(amount) and total>0:
            ratio=100*amount/total
        if not np.isfinite(ratio) or not 0<=ratio<=30:
            continue
        npl=np.nan
        npl_reported=np.nan
        npl_method=None
        normal=np.nan
        for label,destination in [(r"(?:不良贷款|不良贷款合计|不良)","npl"),(r"正常(?:类|类贷款|贷款)?","normal")]:
            matches=[r for r in rows if re.fullmatch(label,re.sub(r"\s+","",r[0]))]
            if matches:
                nums=[number(c) for c in matches[0][1:]]
                if len(nums)>=2*count:
                    value=nums[period_index*2+1]
                    if destination=="npl":
                        npl=value
                        npl_reported=value
                        npl_method="reported_percentage"
                    else:
                        normal=value
        if not np.isfinite(npl):
            classes=[]
            for category in ["次级","可疑","损失"]:
                matches=[r for r in rows if re.fullmatch(category+r"(?:类|类贷款|贷款)?",re.sub(r"\s+","",r[0]))]
                if not matches:
                    break
                nums=[number(c) for c in matches[0][1:]]
                if len(nums)<2*count or not np.isfinite(nums[period_index*2+1]):
                    break
                classes.append(nums[period_index*2+1])
            if len(classes)==3:
                npl=sum(classes)
                npl_method="derived_class_percentages"
        classification_sum=float(normal+ratio+npl) if np.isfinite(normal) and np.isfinite(npl) else None
        if classification_sum is not None and abs(classification_sum-100)>.15:
            continue
        agreement=None
        if np.isfinite(amount) and total>0:
            agreement=abs(100*amount/total-ratio)
            if agreement>.08:
                continue
        context=" ".join(node.get_text(" ",strip=True) for node in table.find_all_previous(["p","h2","h3"],limit=3))
        scope="group" if "本集团" in context else "bank" if "本行" in context or "本公司" in context else "unspecified"
        candidates.append(dict(attention_ratio=float(ratio),attention_amount=float(amount) if np.isfinite(amount) else None,
            loan_total=float(total) if np.isfinite(total) else None,method=method,scope=scope,
            confidence="high" if agreement is not None and date_header_explicit and classification_sum is not None else "medium",table_index=table_index,
            evidence=" | ".join(row)[:500],ratio_amount_difference=agreement,
            npl_ratio_reported=float(npl_reported) if np.isfinite(npl_reported) else None,
            npl_ratio_derived=float(npl) if np.isfinite(npl) and not np.isfinite(npl_reported) else None,
            npl_ratio_crosscheck=float(npl) if np.isfinite(npl) else None,npl_ratio_method=npl_method,
            classification_sum=classification_sum,context=context[:500],date_header_explicit=date_header_explicit,
            loan_total_method=total_method))
        units=re.findall(r"(?:人民币\s*)?(百万元|亿元|万元|千元|元)",context+" "+header)
        candidates[-1]["amount_unit"]=units[-1] if units else None
    return candidates


def extract_attention(html,report_date):
    if "关注" not in html and "關注" not in html:
        return None
    html=html.replace("關注","关注").replace("貸款","贷款").replace("類","类")
    candidates=[]
    for table_index,match in enumerate(re.finditer(r"<table\b[^>]*>.*?</table>",html,re.S|re.I)):
        if "关注" not in match[0]:
            continue
        chunk=html[max(0,match.start()-1800):match.end()]
        parsed=BeautifulSoup(chunk,"lxml")
        for candidate in _table_candidates(parsed,report_date):
            candidate["table_index"]=table_index
            candidates.append(candidate)
    if candidates:
        candidates.sort(key=lambda r:(0 if r["scope"]=="group" else 1,r["table_index"]))
        return candidates[0]
    # 早期公告常以等宽文字保留完整表格，没有HTML table标签。
    plain=html_module.unescape(re.sub(r"<[^>]+>","\n",html))
    plain_candidates=[]
    for focus in re.finditer(r"(?m)^\s*关注(?:类贷款|类|贷款)?\s+[0-9]",plain):
        previous=plain[max(0,focus.start()-1800):focus.start()]
        normals=list(re.finditer(r"(?m)^\s*正常(?:类贷款|类|贷款)?\s+[0-9]",previous))
        if not normals:
            continue
        start=max(0,focus.start()-1800)+max(0,normals[-1].start()-1200)
        chunk=plain[start:focus.end()+2000]
        candidate=extract_pdf_page(chunk,report_date,None)
        if candidate:
            candidate["method"]=candidate["method"].replace("pdf_","text_")
            plain_candidates.append(candidate)
    if plain_candidates:
        plain_candidates.sort(key=lambda r:0 if r["scope"]=="group" else 1)
        return plain_candidates[0]
    start=html.find('id="content"')
    content_html=html[start:] if start>=0 else html
    text=html_module.unescape(re.sub(r"<[^>]+>"," ",content_html))
    text=re.sub(r"\s+"," ",text)
    pattern=r"关注(?:类)?贷款(?:占(?:贷款总额)?比(?:例)?|比率|率|比例)\s*(?:为|约为|为约|约|达)?\s*(\d+(?:\.\d+)?)\s*[%％]"
    for match in re.finditer(pattern,text):
        before=text[max(0,match.start()-220):match.start()]
        context=text[max(0,match.start()-100):match.end()+100]
        if re.search(r"不良(?:类贷款|贷款)?\s*(?:和|及|、|与)\s*$",before):
            continue
        explicit_global=bool(re.search(r"(?:本集团|本行|全行)(?:的)?\s*$",before))
        if not explicit_global and any(word in before for word in ["个人住房","信用卡","零售贷款","公司类贷款","对公贷款","个人贷款","按揭","小微贷款"]):
            continue
        if len(set(re.findall(r"20\d{2}",before[-180:])))>=3 and not re.search(r"报告期末|截至",before[-80:]):
            continue
        years=re.findall(r"(20\d{2})\s*年(?:末|\s*\d+月\s*\d+日)",context[:context.find(match[0])])
        if years and int(years[-1])!=pd.Timestamp(report_date).year:
            continue
        ratio=float(match[1])
        if 0<=ratio<=30:
            npl_matches=re.findall(r"不良贷款率\s*(?:为|约为)?\s*(\d+(?:\.\d+)?)\s*[%％]",text[max(0,match.start()-220):match.end()+120])
            return dict(attention_ratio=ratio,attention_amount=None,loan_total=None,method="prose_ratio",
                scope="group" if "本集团" in context else "bank" if "本行" in context else "unspecified",
                confidence="medium",table_index=None,evidence=context,context=context,
                ratio_amount_difference=None,npl_ratio_reported=float(npl_matches[-1]) if npl_matches else None,
                classification_sum=None,date_header_explicit=False)
    return None


def make_record(html,metadata):
    result=extract_attention(html,metadata["report_date"])
    if result is None:
        return None
    text=html_module.unescape(re.sub(r"<[^>]+>"," ",html))
    date=re.search(r"公告日期\s*[:：]\s*(20\d{2}-\d{2}-\d{2})",text)
    notice_date=date[1] if date else metadata["notice_date"]
    if pd.Timestamp(notice_date)<pd.Timestamp(metadata["report_date"]):
        return None
    match=re.search(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>\s*公告原文\s*</a>',html,re.I)
    pdf=urljoin(HOST,match[1]) if match else None
    return {**metadata,**result,"notice_date":notice_date,"unit":"percent","pdf_url":pdf,
            "source":"public-periodic-report"}


def extract_provision(html,report_date):
    """提原报告当期拨备指标，主体独立标记，不把150%等监管底线当实际值。"""
    target=pd.Timestamp(report_date)
    names={"拨备覆盖率":"reported_provision_coverage","贷款拨备率":"reported_loan_provision_ratio",
           "拨贷比":"reported_loan_provision_ratio"}
    candidates=[]
    def scope(text):
        if re.search(r"本公司口径|本行口径|母公司口径|母行口径|非合并",text):
            return "bank"
        if "本集团" in text or "集团口径" in text or re.search(r"(?<!非)合并口径",text):
            return "group"
        return "bank" if any(w in text for w in ["本行","本公司","母行","母公司"]) else "unspecified"
    for index,match in enumerate(re.finditer(r"<table\b[^>]*>.*?</table>",html,re.S|re.I)):
        if not any(label in match[0] for label in names):
            continue
        content=BeautifulSoup(html[max(0,match.start()-1200):match.end()],"lxml")
        table=content.find_all("table")[-1]
        before=BeautifulSoup(html[max(0,match.start()-1200):match.start()],"lxml").get_text(" ",strip=True)
        after=BeautifulSoup(html[match.end():match.end()+1800],"lxml").get_text(" ",strip=True)[:650]
        full=table.get_text(" ",strip=True)
        periods=[]
        for y,m,d in re.findall(r"(20\d{2})\s*(?:年|[-/.])\s*(\d{1,2})\s*(?:月|[-/.])\s*(\d{1,2})(?:\s*日)?",full):
            try:
                date=pd.Timestamp(int(y),int(m),int(d))
            except ValueError:
                continue
            if date not in periods:
                periods.append(date)
        if target not in periods:
            continue
        period_index=periods.index(target)
        for tr in table.find_all("tr"):
            cells=[c.get_text(" ",strip=True) for c in tr.find_all(["td","th"],recursive=False)]
            if not cells:
                continue
            label=next((k for k in names if k in cells[0]),None)
            if not label:
                continue
            nums=[]
            for cell in cells[1:]:
                value=re.sub(r"^[≥≤<>＝=]\s*","",cell)
                nums.append(number(value))
            pair_scope=("集团" in full and any(w in full for w in ["本行口径","本公司口径","母行"]))
            expected=len(periods)*(2 if pair_scope else 1)
            first_is_standard=len(cells)>1 and bool(re.match(r"\s*[≥≤<>]",cells[1]))
            if first_is_standard or (len(nums)==expected+1 and "标准" in full):
                nums=nums[1:]
            if len(nums)!=expected:
                continue
            pos=period_index*(2 if pair_scope else 1)
            if pair_scope and full.find("本行口径")>=0 and full.find("本行口径")<full.find("集团"):
                pos+=1
            metric_scope="group" if pair_scope else scope(before+" "+full[-300:])
            if not pair_scope and re.search(r"数据口径为母公司|本表.*?母公司口径|本公司口径|本行口径|非合并口径",after):
                metric_scope="bank"
            value=nums[pos]
            maximum=3000 if label=="拨备覆盖率" else 30
            if np.isfinite(value) and 0<=value<=maximum:
                candidates.append(dict(metric=names[label],value=float(value),scope=metric_scope,
                    method="report_table",confidence="high" if metric_scope=="group" else "medium",
                    evidence=" | ".join(cells)[:400],table_index=index))
    text=html_module.unescape(re.sub(r"<[^>]+>","\n",html))
    for label,metric in names.items():
        pattern=label+r"\s*(?:为|达到|达|为约|上升至|下降至)?\s*(\d+(?:\.\d+)?)\s*[%％]"
        for match in re.finditer(pattern,text):
            before=text[max(0,match.start()-100):match.start()]
            if re.search(r"商业银行|银行业|我国|全行业|监管标准|最低要求|不低于|不得低于",before):
                continue
            years=re.findall(r"(20\d{2})\s*年(?:末|\s*\d+月\s*\d+日)",before)
            if years and int(years[-1])!=target.year:
                continue
            if re.search(r"计划|预计|目标|预测",before[-35:]):
                continue
            metric_scope=scope(before)
            if metric_scope=="unspecified":
                continue
            maximum=3000 if label=="拨备覆盖率" else 30
            value=float(match[1])
            if 0<=value<=maximum:
                candidates.append(dict(metric=metric,value=value,scope=metric_scope,
                    method="report_prose",confidence="medium",evidence=text[max(0,match.start()-80):match.end()+80],table_index=None))
    result={}
    candidates.sort(key=lambda x:(0 if x["scope"]=="group" else 1,0 if x["method"]=="report_table" else 1))
    for candidate in candidates:
        key=candidate["metric"]
        if key not in result:
            result[key]=candidate["value"]
            for field in ["scope","method","confidence","evidence","table_index"]:
                result[key+"_"+field]=candidate[field]
    return result


def prepare_provision_supplement(attention_file,directories,output):
    """仅复用已读HTML和缓存PDF文字页，拨备主体不沿用关注率的scope。"""
    frame=pd.read_parquet(attention_file)
    directories=list(map(Path,directories))
    lookup={}
    for directory in directories:
        for path in directory.glob("*/*.html"):
            if path.stem.isdigit():
                lookup.setdefault((path.parent.name,path.stem),path)
    rows=[]
    metadata_fields=["symbol","id","report_date","notice_date","url","pdf_url","title"]
    for record in frame.drop_duplicates(["symbol","id"]).to_dict("records"):
        path=lookup.get((record["symbol"],str(record["id"])))
        if path:
            values=extract_provision(path.read_text(),record["report_date"])
            if values:
                rows.append({**{k:record.get(k) for k in metadata_fields},**values,
                             "source":"original-report-provision"})
    for path in directories[0].glob("*/*.attention-pages.json"):
        meta=path.with_name(path.stem.replace(".attention-pages","")+"-metadata.json")
        if not meta.exists():
            continue
        record=json.loads(meta.read_text())
        for page in json.loads(path.read_text()).get("pages",[]):
            values=extract_provision("<pre>"+html_module.escape(page["text"])+"</pre>",record["report_date"])
            if values:
                rows.append({**record,**values,"source":"original-report-provision-pdf",
                             "physical_page":page["page"]})
    result=pd.DataFrame(rows)
    result.to_parquet(output,index=False)
    return result


def extract_pdf_page(text,report_date,page):
    """PDF文字页转为分类表；只读取报告当期列，不从比较数补早期公告。"""
    text=text.replace("關注","关注").replace("貸款","贷款").replace("類","类")
    labels=r"正常(?:类贷款|类|贷款)?|关注(?:类贷款|类|贷款)?|次级(?:类贷款|类|贷款)?|可疑(?:类贷款|类|贷款)?|损失(?:类贷款|类|贷款)?|不良(?:贷款合计|贷款|类贷款)?|贷款和垫款总额|发放贷款及垫款总额|客户贷款总额|贷款总额|小计|合计"
    rows=[]
    first=None
    for match in re.finditer(r"(?m)^\s*("+labels+r")(?:[（(]\d+[)）])?\s+([0-9][^\n]+)\s*$",text):
        nums=re.findall(r"[\d,]+(?:\.\d+)?[%％]?|(?<!\w)[—-](?!\w)",match[2])
        if len(nums)>=2 and len(nums)<=8:
            if first is None and match[1].startswith("正常"):
                first=match.start()
            if first is not None:
                rows.append([match[1],*nums])
    if not rows or first is None or not any(r[0].startswith("关注") for r in rows):
        return None
    header=text[max(0,(first or 0)-1500):(first or 0)]
    headings=list(re.finditer(r"贷款五级分类|贷款质量分析|贷款资产质量|贷款风险分类",header))
    if headings:
        start=header.rfind("\n",0,headings[-1].start())+1
        header=header[start:]
    if "贷款" not in header and not any("贷款" in row[0] for row in rows):
        return None
    cells="<tr><td>"+html_module.escape(header)+"</td></tr>"
    cells+="".join("<tr>"+"".join("<td>"+html_module.escape(c)+"</td>" for c in row)+"</tr>" for row in rows)
    fragment="<div id='content'><p>"+html_module.escape(header)+"</p><table>"+cells+"</table></div>"
    candidates=_table_candidates(BeautifulSoup(fragment,"lxml"),report_date)
    candidates.sort(key=lambda r:0 if r["scope"]=="group" else 1)
    result=candidates[0] if candidates else None
    if result:
        result["method"]="pdf_"+result["method"]
        result["physical_page"]=int(page) if page is not None else None
    return result


def pdf_url_from_html(html):
    match=re.search(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>\s*公告原文\s*</a>',html,re.I)
    return urljoin(HOST,match[1]).replace("http://","https://") if match else None


def extract_pdf(pdf_path,metadata,max_pages=100):
    """读取原PDF的文字表；依赖pdfplumber，不对扫描图片编造字段。

    PDF只缓存在忽略目录，返回值保留公开URL和物理页号，不保留本机文件属性。
    """
    import pdfplumber
    pdf_path=Path(pdf_path)
    cache=pdf_path.with_suffix(".attention-pages.json")
    if cache.exists():
        saved=json.loads(cache.read_text())
        pages=saved.get("pages",[])
    else:
        saved={}
        pages=[]
    best=None
    previous=None
    for item in pages:
        combined=(previous["text"]+"\n"+item["text"]) if previous and item["page"]==previous["page"]+1 else item["text"]
        candidate=extract_pdf_page(combined,metadata["report_date"],previous["page"] if previous and combined!=item["text"] else item["page"])
        if candidate:
            if previous and combined!=item["text"]:
                candidate["physical_pages"]=[previous["page"],item["page"]]
            result={**metadata,**candidate,"unit":"percent","source":"public-periodic-report-pdf"}
            if best is None or (result["scope"]=="group" and best["scope"]!="group"):
                best=result
            if result["confidence"]=="high" and result["scope"]=="group":
                return result
        previous=item
    if saved.get("scanned_pages",0)>=min(max_pages,saved.get("total_pages",max_pages)):
        return best
    with pdfplumber.open(pdf_path) as document:
        for index,page in enumerate(document.pages[:max_pages]):
            if index<saved.get("scanned_pages",0):
                continue
            text=page.extract_text() or ""
            if "关注" in text or "關注" in text:
                pages.append(dict(page=index+1,text=text))
                previous=pages[-2] if len(pages)>=2 else None
                combined=previous["text"]+"\n"+text if previous and previous["page"]==index else text
                candidate=extract_pdf_page(combined,metadata["report_date"],previous["page"] if previous and combined!=text else index+1)
                if candidate:
                    if previous and combined!=text:
                        candidate["physical_pages"]=[previous["page"],index+1]
                    result={**metadata,**candidate,"unit":"percent","source":"public-periodic-report-pdf"}
                    if best is None or (result["scope"]=="group" and best["scope"]!="group"):
                        best=result
                    if result["confidence"]=="high" and result["scope"]=="group":
                        cache.write_text(json.dumps(dict(scanned_pages=index+1,total_pages=len(document.pages),pages=pages),ensure_ascii=False))
                        return result
            page.flush_cache()
        cache.write_text(json.dumps(dict(scanned_pages=min(max_pages,len(document.pages)),total_pages=len(document.pages),pages=pages),ensure_ascii=False))
    return best


def combine_records(directories,output=None):
    """合并不同抓取批次，按银行/报告期保留最可靠当前披露，保留冲突标记。"""
    rows=[]
    seen=set()
    for directory in map(Path,directories):
        manifests=list(directory.glob("*/metadata.json"))
        if (directory/"directory.json").exists():
            manifests.append(directory/"directory.json")
        for manifest in manifests:
            data=json.loads(manifest.read_text())
            entries=data.get("entries",[]) if isinstance(data,dict) else data
            for entry in entries:
                if "id" not in entry:
                    continue
                key=(entry["symbol"],str(entry["id"]))
                if key in seen:
                    continue
                seen.add(key)
                path=directory/entry["symbol"]/(str(entry["id"])+".html")
                if not path.exists():
                    continue
                record=make_record(path.read_text(),entry)
                if record:
                    rows.append(record)
    parent=Path(directories[0]).parent if directories else None
    if parent is not None:
        for path in (parent/"report-inputs/pdf-records").glob("*.json"):
            record=json.loads(path.read_text())
            if record:
                rows.append(record)
        for supplement in [parent/"source-probes/attention-supplements.json",parent/"beijing-review.json",
                           parent/"source-probes/bocom-supplement.json",parent/"zheshang-supplement.json"]:
            if supplement.exists():
                data=json.loads(supplement.read_text())
                records=data.get("records",[]) if isinstance(data,dict) else data
                rows.extend(record for record in records if record.get("attention_ratio") is not None)
    if not rows:
        return pd.DataFrame()
    frame=pd.DataFrame(rows)
    frame["summary"]=frame.title.str.contains("摘要")
    frame["scope_rank"]=frame.scope.map({"group":0,"bank":1,"unspecified":2})
    frame["confidence_rank"]=frame.confidence.map({"high":0,"medium":1})
    if "review_verified" not in frame:
        frame["review_verified"]=False
    frame["manual_rank"]=np.where(frame.review_verified.eq(True)|frame.method.eq("manual_pdf_verified"),0,1)
    frame=frame.sort_values(["symbol","report_date","manual_rank","scope_rank","summary","confidence_rank","notice_date"])
    frame["within_scope_conflict"]=frame.groupby(["symbol","report_date","scope"]).attention_ratio.transform(lambda x:x.max()-x.min()).gt(.08)
    all_rows=frame.copy()
    frame=frame.drop_duplicates(["symbol","report_date"],keep="first").drop(columns=["scope_rank","confidence_rank","manual_rank"])
    if output:
        output=Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_name(output.stem+"-temporary.parquet")
        frame.to_parquet(temporary,index=False)
        temporary.replace(output)
        all_output=output.with_name(output.stem+"-all-records.parquet")
        all_temporary=output.with_name(output.stem+"-all-temporary.parquet")
        all_rows.to_parquet(all_temporary,index=False)
        all_temporary.replace(all_output)
    return frame.reset_index(drop=True)


def backfill_pdfs(directories,output=DEFAULT_OUTPUT,python_executable=None,limit=36,workers=4,symbols=None):
    """优先为核心银行早期缺口补原PDF，成功与失败记录均留在忽略目录。"""
    output=Path(output)
    python_executable=python_executable or sys.executable
    existing=combine_records(directories)
    known=set(zip(existing.symbol,existing.report_date)) if len(existing) else set()
    entries=[]
    for directory in map(Path,directories):
        manifests=list(directory.glob("*/metadata.json"))
        if (directory/"directory.json").exists():
            manifests.append(directory/"directory.json")
        for manifest in manifests:
            data=json.loads(manifest.read_text())
            records=data.get("entries",[]) if isinstance(data,dict) else data
            for entry in records:
                if "id" not in entry or entry["symbol"] not in (symbols or CORE) or "摘要" in entry["title"]:
                    continue
                if (entry["symbol"],entry["report_date"]) in known:
                    continue
                path=directory/entry["symbol"]/(str(entry["id"])+".html")
                if path.exists():
                    entries.append((entry,path))
    entries.sort(key=lambda row:(0 if "2017-12-31"<=row[0]["report_date"]<="2018-12-31" else
                                 1 if row[0]["report_date"]>="2025-12-31" else
                                 2 if "2019-01-01"<=row[0]["report_date"]<="2025-06-30" else 3,
                                 row[0]["report_date"],row[0]["notice_date"]))
    jobs={}
    for entry,path in entries:
        jobs.setdefault((entry["symbol"],entry["report_date"]),(entry,path))
    jobs=list(jobs.values())[:limit]
    record_dir=output/"pdf-records"
    record_dir.mkdir(parents=True,exist_ok=True)
    def worker(job):
        import requests
        entry,path=job
        key=entry["symbol"]+"-"+entry["report_date"]+"-"+str(entry["id"])
        result_file=record_dir/(key+".json")
        if result_file.exists() and json.loads(result_file.read_text()) is not None:
            return dict(symbol=entry["symbol"],report_date=entry["report_date"],status="cached")
        url=pdf_url_from_html(path.read_text())
        if not url:
            return dict(symbol=entry["symbol"],report_date=entry["report_date"],status="no_pdf_url")
        pdf=output/entry["symbol"]/(str(entry["id"])+".pdf")
        try:
            if not pdf.exists():
                response=requests.get(url,timeout=40)
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError("not PDF")
                pdf.parent.mkdir(parents=True,exist_ok=True)
                pdf.write_bytes(response.content)
            metadata=output/entry["symbol"]/(str(entry["id"])+"-metadata.json")
            metadata.write_text(json.dumps({**entry,"pdf_url":url},ensure_ascii=False))
            environment=dict(os.environ)
            sites=[p for p in sys.path if "site-packages" in p]
            environment["PYTHONPATH"]=os.pathsep.join(sites)
            completed=subprocess.run([str(python_executable),str(Path(__file__).resolve()),
                "--pdf-worker",str(metadata),"--pdf-file",str(pdf),"--pdf-output",str(result_file),
                "--max-pages","100"],capture_output=True,text=True,timeout=160,env=environment)
            if completed.returncode:
                raise RuntimeError(completed.stderr[-180:])
            record=json.loads(result_file.read_text())
            return dict(symbol=entry["symbol"],report_date=entry["report_date"],status="extracted" if record else "unresolved")
        except Exception as exc:
            return dict(symbol=entry["symbol"],report_date=entry["report_date"],status="error",error=type(exc).__name__)
    status=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(worker,jobs):
            status.append(item)
            print(item,flush=True)
    (output/"pdf-status.json").write_text(json.dumps(status,ensure_ascii=False,indent=2))
    return status


def _fetch(url,path):
    if path.exists():
        return path.read_text()
    import requests
    response=requests.get(url,timeout=25)
    response.raise_for_status()
    encoding="utf-8" if "charset=utf-8" in response.text[:300].lower() else "gb18030"
    response.encoding=encoding
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(response.text)
    return response.text


def prepare_reports(symbols=CORE,output=DEFAULT_OUTPUT,workers=8,start_year=2017,end_year=2025):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    entries=[]
    def directory(job):
        symbol,kind=job
        url=f"{HOST}/corp/go.php/vCB_Bulletin/stockid/{symbol[2:]}/page_type/{kind}.phtml"
        try:
            html=_fetch(url,output/symbol/("list-"+kind+".html"))
            return parse_directory(html,symbol,start_year,end_year)
        except Exception as exc:
            return [dict(symbol=symbol,kind=kind,error=type(exc).__name__)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(directory,[(s,k) for s in symbols for k in ["ndbg","zqbg"]]):
            entries.extend(rows)
    valid=list({r["id"]:r for r in entries if "id" in r}.values())
    def document(entry):
        try:
            html=_fetch(entry["url"],output/entry["symbol"]/(entry["id"]+".html"))
            record=make_record(html,entry)
            return record,dict(**entry,status="extracted" if record else "unresolved")
        except Exception as exc:
            return None,dict(**entry,status="error",error=type(exc).__name__)
    records,status=[],[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record,item in pool.map(document,valid):
            status.append(item)
            if record:
                records.append(record)
    (output/"directory.json").write_text(json.dumps(entries,ensure_ascii=False,indent=2))
    (output/"status.json").write_text(json.dumps(status,ensure_ascii=False,indent=2))
    frame=pd.DataFrame(records)
    if len(frame):
        frame.to_parquet(output/"attention-records.parquet",index=False)
        frame.to_csv(output/"attention-records.csv",index=False)
    return frame,status


def parse_cached(directory,output=None):
    directory=Path(directory)
    entries=json.loads((directory/"directory.json").read_text())
    rows=[]
    for entry in entries:
        if "id" not in entry:
            continue
        path=directory/entry["symbol"]/(entry["id"]+".html")
        if path.exists():
            record=make_record(path.read_text(),entry)
            if record:
                rows.append(record)
    frame=pd.DataFrame(rows)
    if output:
        frame.to_parquet(output,index=False)
    return frame


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--symbols",default=",".join(CORE))
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--start-year",type=int,default=2017)
    parser.add_argument("--end-year",type=int,default=2025)
    parser.add_argument("--pdf-worker",type=Path)
    parser.add_argument("--pdf-file",type=Path)
    parser.add_argument("--pdf-output",type=Path)
    parser.add_argument("--max-pages",type=int,default=100)
    args=parser.parse_args()
    if args.pdf_worker:
        metadata=json.loads(args.pdf_worker.read_text())
        result=extract_pdf(args.pdf_file,metadata,args.max_pages)
        args.pdf_output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        print("pdf",metadata["symbol"],metadata["report_date"],result["attention_ratio"] if result else "unresolved")
        return
    data,status=prepare_reports(args.symbols.split(","),args.output,args.workers,args.start_year,args.end_year)
    print("reports",len(status),"extracted",len(data),"symbols",data.symbol.nunique() if len(data) else 0)


if __name__=="__main__":
    main()
