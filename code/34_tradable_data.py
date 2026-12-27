"""Exchange-traded funds (adjusted close) and liquid futures from Yahoo Finance."""
import numpy as np,pandas as pd,time; from concurrent.futures import ThreadPoolExecutor; from curl_cffi import requests as rq
S={'etf':'SPY XLE XLF XLK XLI XLB XLY XLP XLU XLV IBB IYR IYT KRE KBE XHB XOP OIH GDX ITB VNQ SOXX SMH IGV XRT XME IYZ IYE IYF IYW IYH IYM MDY IWM IWD IWF IWN IWO IVE IVW IJR IJH QQQ DIA EWA EWC EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW EWY EWZ EWT EZA EWD',
'futures':'ES=F NQ=F YM=F RTY=F ZN=F ZB=F ZF=F ZT=F 6E=F 6J=F 6B=F 6A=F 6C=F 6S=F 6N=F 6M=F'}
def get(s,k0):
    for k in range(4):
        try:
            j=rq.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?period1=0&period2=1766620800&interval=1d',impersonate='chrome',timeout=30).json()['chart']['result'][0]; q=j['indicators']
            v=q['adjclose'][0]['adjclose'] if k0=='etf' else q['quote'][0]['close']; c=pd.Series(v,index=pd.to_datetime(j['timestamp'],unit='s').normalize(),name=s,dtype=float).dropna(); return c[~c.index.duplicated()]
        except Exception: time.sleep(1+k)
    print('missing',s)
for g,l in S.items():
    with ThreadPoolExecutor(6) as ex: c=[x for x in ex.map(lambda s:get(s,g),l.split()) if x is not None]
    R=pd.concat([np.log(x.where(x>0)).diff().rename(x.name) for x in c],axis=1).sort_index(); R=R[R.index.dayofweek<5]
    if g=='etf': R=R.drop(columns='SPY').sub(R.SPY,axis=0)
    R.to_parquet(f'../data/{g}.parquet'); print(g,R.shape,R.notna().sum().describe()[['min','50%','max']].tolist(),'start',R.apply(lambda x:x.first_valid_index()).min(),'max |r|',R.abs().max().sort_values().tail(4).round(2).to_dict())
