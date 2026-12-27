import importlib.util,sys,re,zipfile,time,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from curl_cffi import requests as rq
def ff(name):
    z=zipfile.ZipFile(f'../data/ff/{name}_CSV.zip'); L=z.read(z.namelist()[0]).decode('latin1').splitlines()
    i=next(k for k,l in enumerate(L) if re.match(r'^\s*\d{8}\s*,',l)); h=[c.strip() for c in L[i-1].split(',')][1:]; rows=[]
    for l in L[i:]:
        if not re.match(r'^\s*\d{8}\s*,',l): break
        rows.append(l.split(','))
    a=np.array(rows); d=pd.DataFrame(a[:,1:].astype(float),index=pd.to_datetime([s.strip() for s in a[:,0]]),columns=h); return d.where(d>-99)/100
o=[]
for r in ('Europe','Japan','Asia_Pacific_ex_Japan','North_America'):
    d=ff(f'{r}_25_Portfolios_ME_BE-ME_daily'); d=d.sub(d.mean(axis=1),axis=0); d.columns=[r+' '+c for c in d]; o.append(d)
d=pd.concat(o,axis=1,sort=True); d.to_parquet('../data/intl.parquet'); print(d.shape,d.index[0],d.index[-1])
S='AAPL MSFT IBM GE KO PG JNJ XOM CVX WMT MCD DIS BA CAT MMM HON JPM BAC WFC C AXP MRK PFE LLY ABT INTC TXN HPQ ORCL CSCO T VZ F DE LMT GD UNP FDX NKE COST HD LOW TGT CL PEP SPY QQQ IWM EEM EFA TLT IEF LQD HYG GLD SLV USO XLE XLF XLK'.split()
def get(s):
    for k in range(4):
        try:
            j=rq.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=0&period2=1766620800&interval=1d',impersonate='chrome',timeout=30).json()['chart']['result'][0]
            c=pd.Series(j['indicators']['adjclose'][0]['adjclose'],index=pd.to_datetime(j['timestamp'],unit='s').normalize(),name=s,dtype=float).dropna(); return c[~c.index.duplicated()]
        except Exception: time.sleep(1+k)
    print('missing',s)
with ThreadPoolExecutor(6) as ex: c=[x for x in ex.map(get,S) if x is not None]
R=pd.concat([np.log(x.where(x>0)).diff().rename(x.name) for x in c],axis=1,sort=True)['1980':]; R.to_parquet('../data/stocks.parquet'); print(R.shape)
