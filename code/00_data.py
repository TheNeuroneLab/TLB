"""French-library portfolios (minus market) and Yahoo currencies, commodities, equity indices, crypto -> daily log returns."""
import zipfile,re,numpy as np,pandas as pd,time
from concurrent.futures import ThreadPoolExecutor
from curl_cffi import requests as rq
def ff(name):
    z=zipfile.ZipFile(f'../data/ff/{name}_CSV.zip'); L=z.read(z.namelist()[0]).decode('latin1').splitlines()
    i=next(k for k,l in enumerate(L) if re.match(r'^\s*\d{8}\s*,',l)); h=[c.strip() for c in L[i-1].split(',')][1:]; rows=[]
    for l in L[i:]:
        if not re.match(r'^\s*\d{8}\s*,',l): break
        rows.append(l.split(','))
    a=np.array(rows); d=pd.DataFrame(a[:,1:].astype(float),index=pd.to_datetime([s.strip() for s in a[:,0]]),columns=h); return d.where(d>-99)/100
f=ff('F-F_Research_Data_Factors_daily'); mk=f['Mkt-RF']+f['RF']
for n,o in (('49_Industry_Portfolios_daily','industry'),('100_Portfolios_10x10_Daily','sizebm')):
    d=ff(n); d=d.sub(mk.reindex(d.index),axis=0); d.to_parquet(f'../data/{o}.parquet'); print(o,d.shape,d.index[0],d.index[-1])
S={'fx':'EURUSD=X GBPUSD=X JPY=X CHF=X AUDUSD=X NZDUSD=X CAD=X SEK=X NOK=X MXN=X ZAR=X SGD=X KRW=X INR=X BRL=X PLN=X HUF=X CZK=X ILS=X THB=X DKK=X PHP=X IDR=X TWD=X',
'commodity':'GC=F SI=F HG=F PL=F PA=F CL=F BZ=F NG=F HO=F RB=F ZC=F ZW=F ZS=F ZM=F ZL=F KC=F SB=F CC=F CT=F LE=F HE=F GF=F OJ=F KE=F',
'index':'^GSPC ^DJI ^IXIC ^RUT ^GSPTSE ^FTSE ^GDAXI ^FCHI ^STOXX50E ^IBEX ^AEX ^SSMI ^N225 ^HSI ^KS11 ^TWII ^AXJO ^NZ50 ^BSESN ^JKSE ^KLSE ^STI ^BVSP ^MXX',
'crypto':'BTC-USD ETH-USD LTC-USD XRP-USD BNB-USD ADA-USD DOGE-USD XLM-USD TRX-USD LINK-USD BCH-USD ETC-USD XMR-USD DASH-USD ZEC-USD NEO-USD EOS-USD XTZ-USD'}
def get(s):
    for k in range(4):
        try:
            j=rq.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=0&period2=1766620800&interval=1d',impersonate='chrome',timeout=30).json()['chart']['result'][0]
            c=pd.Series(j['indicators']['quote'][0]['close'],index=pd.to_datetime(j['timestamp'],unit='s').normalize(),name=s,dtype=float).dropna(); return c[~c.index.duplicated()]
        except Exception as e: time.sleep(1+k)
    print('missing',s)
for g,l in S.items():
    with ThreadPoolExecutor(6) as ex: c=[x for x in ex.map(get,l.split()) if x is not None]
    R=pd.concat([np.log(x.where(x>0)).diff().rename(x.name) for x in c],axis=1).sort_index(); R=R[R.index.dayofweek<5] if g!='crypto' else R
    R.to_parquet(f'../data/{g}.parquet'); print(g,R.shape,(R.notna().sum()>2500).sum(),'max |r|',R.abs().max().sort_values().tail(3).round(2).to_dict())
