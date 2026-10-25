"""下载公开原始快照并按交易日历规范化；支持离线重建，不改已有结果归档。"""
from pathlib import Path
import argparse,hashlib,io,json,re
from datetime import datetime,timezone
import numpy as np,pandas as pd,requests
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=ROOT.parents[1]/'data/dividend-low-vol-score-timing');p.add_argument('--output',type=Path,required=True);p.add_argument('--offline',action='store_true');a=p.parse_args()
 a.cache.mkdir(parents=True,exist_ok=True);a.output.mkdir(parents=True,exist_ok=True);manifest=[]
 def get(name,url,params=None):
  path=a.cache/name
  if not path.exists():
   if a.offline:raise FileNotFoundError(path)
   response=requests.get(url,params=params,timeout=35);response.raise_for_status();path.write_bytes(response.content)
  manifest.append({'file':name,'url':url,'params':params,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()});return path
 calendar_path=ROOT.parents[1]/'data/qlib/cn_data/calendars/day.txt';calendar=pd.DatetimeIndex(pd.to_datetime(calendar_path.read_text().splitlines()))
 for code in ['H30269','H20269']:
  path=get(f'official-csindex-{code}-20140101-20261023.json','https://www.csindex.com.cn/csindex-home/perf/index-perf',{'indexCode':code,'startDate':'20140101','endDate':'20261023'})
  f=pd.DataFrame(json.loads(path.read_text())['data']);f.index=pd.to_datetime(f.tradeDate);f=f.loc[f.index.isin(calendar)]
  if code=='H30269':
   idx=f[['open','close','high','low','tradingVol','tradingValue']].rename(columns={'tradingVol':'volume','tradingValue':'amount'}).astype(float);idx.index.name='date';idx.to_csv(a.output/'index.csv')
  else:f[['close']].rename_axis('date').to_csv(a.output/'index-total-return.csv')
 for code in ['sh512890','sh563020']:
  frames={}
  for mode in ['raw','qfq']:
   records=[]
   for start,end in [('2018-01-01','2020-12-31'),('2021-01-01','2022-12-31'),('2023-01-01','2024-12-31'),('2025-01-01','2026-10-23')]:
    path=get(f'tencent-{code}-{start[:4]}-{mode}.json','https://web.ifzq.gtimg.cn/appstock/app/fqkline/get',{'param':f'{code},day,{start},{end},640,{"qfq" if mode=="qfq" else ""}'})
    d=(json.loads(path.read_text()).get('data') or {}).get(code,{})
    records.extend(d.get('qfqday') or d.get('day') or [])
   f=pd.DataFrame([x[:6] for x in records],columns=['date','open','close','high','low','volume']);f['date']=pd.to_datetime(f.date);frames[mode]=f.drop_duplicates('date').set_index('date').sort_index().astype(float)
  frames['qfq'].to_csv(a.output/(code+'-qfq.csv'))
  f=frames['raw'].reindex(idx.index[idx.index>=frames['raw'].index.min()]);missing=f.open.isna();f.loc[missing,'volume']=0
  if any(day!=pd.Timestamp('2021-10-22') for day in f.index[missing]):raise ValueError('存在未解释缺失交易日，停止而非任意补价')
  for col in ['close','open','high','low']:f[col]=f[col].fillna(f['close'].ffill())
  f['volume']*=100;f['adv20']=f.volume.rolling(20).mean().shift(1);f['split_multiplier']=1.
  if code=='sh512890':f.loc['2021-10-25','split_multiplier']=2.
  f.to_csv(a.output/(code+'-execution.csv'))
  html=get(code+'-fhsp.html',f'https://fundf10.eastmoney.com/fhsp_{code[2:]}.html');actions=[]
  for table in pd.read_html(io.StringIO(html.read_text())):
   if '除息日' in table.columns:
    for row in table.to_dict('records'):
     try:actions.append({'ex_date':pd.Timestamp(row['除息日']),'pay_date':pd.Timestamp(row['分红发放日']),'cash_per_share':float(re.search(r'现金([\d.]+)',str(row['每10份分红']))[1])/10})
     except (ValueError,TypeError):pass
  pd.DataFrame(actions,columns=['ex_date','pay_date','cash_per_share']).to_csv(a.output/(code+'-actions.csv'),index=False)
 (a.output/'collection-manifest.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'calendar_sha256':hashlib.sha256(calendar_path.read_bytes()).hexdigest(),'sources':manifest,'units':'指数amount为官方亿元；交易ETF volume已从手转为股；信号仅用指数close。'},ensure_ascii=False,indent=2)+'\n')
 print('normalized',a.output)
if __name__=='__main__':main()
