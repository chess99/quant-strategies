"""下载冻结协议所需公开原始数据；不修改共享数据分区。"""
from pathlib import Path
import argparse,hashlib,json,time
from datetime import datetime,timezone
import requests

ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT.parents[1]/'data'/'dividend-low-vol-score-timing'

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT);args=p.parse_args()
 root=args.output;root.mkdir(parents=True,exist_ok=True)
 items=[]
 def get(name,url,params=None):
  path=root/name
  if path.exists():body=path.read_bytes()
  else:
   for attempt in range(3):
    try:
     r=requests.get(url,params=params,timeout=35,headers={'User-Agent':'Mozilla/5.0'});r.raise_for_status();body=r.content;path.write_bytes(body);break
    except requests.RequestException:
     if attempt==2:raise
     time.sleep(1)
  items.append({'file':name,'url':url,'params':params,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)})
  return body
 for code in ['2.H30269','1.512890','1.563020']:
  for fqt in ([0] if code.startswith('2.') else [0,1]):
   params={'secid':code,'fields1':'f1,f2,f3,f4,f5,f6','fields2':'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61','klt':'101','fqt':str(fqt),'beg':'20050101','end':'20261023','lmt':'100000'}
   j=json.loads(get(f'eastmoney-{code}-fqt{fqt}.json','https://push2his.eastmoney.com/api/qt/stock/kline/get',params))
   d=j.get('data') or {};rows=d.get('klines') or [];print(code,fqt,d.get('name'),len(rows),rows[:1],rows[-1:],flush=True)
 for code in ['sh512890','sh563020']:
  for mode in ['qfq','']:
   j=json.loads(get(f'tencent-{code}-{mode or "raw"}.json','https://web.ifzq.gtimg.cn/appstock/app/fqkline/get',{'param':f'{code},day,,,3200,{mode}'}))
   d=j.get('data',{}).get(code,{})
   rows=d.get('qfqday') if mode else d.get('day');rows=rows or d.get('day') or []
   print('tencent',code,mode,len(rows),flush=True)
  get(f'sina-{code}-hfq.js',f'https://finance.sina.com.cn/realstock/company/{code}/hfq.js')
  get(f'eastmoney-fhsp-{code[2:]}.html',f'https://fundf10.eastmoney.com/fhsp_{code[2:]}.html')
 (root/'download-manifest.json').write_text(json.dumps({'retrieved_utc':datetime.now(timezone.utc).isoformat(),'sources':items},ensure_ascii=False,indent=2)+'\n')
 print(root)
if __name__=='__main__':main()
