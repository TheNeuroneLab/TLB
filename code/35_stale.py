"""V2: skipped day, weekly returns, large caps, tradable funds and futures, 1926-1963 data. argv: universe. Output: one row per sweep"""
import sys,os; os.environ['NUMBA_NUM_THREADS']='1'
from kernels3 import *; from geometry import *; import pandas as pd
uni=sys.argv[1]; own=uni in('fx','commodity','index','crypto','stocks','futures'); d=pd.read_parquet(f'../data/{uni}.parquet'); out=[]
def clean(s,frm):
    x=d[s].dropna()
    if uni in('fx','futures'): x=x[x.abs()<.2]
    if own: keep=x!=0; x=(x-x.expanding(60).mean().shift(1).fillna(0))[keep]
    return x[frm:]
def scale(x,hl): v=np.sqrt(pd.Series(x.values**2).ewm(halflife=hl,min_periods=hl).mean().shift(1).values)[hl:]; x=x.iloc[hl:]; return np.clip(x.values/v,-10,10),x.index
def run(tag,z,ix,M,lo,hi,W,skip,k,s):
    burn=5*hi; nW=(len(z)-burn)//W
    for f in (0,1,2):
        sig,rule=((0,0),(0,1),(1,0))[f]; p=grid(f,M,lo,hi)
        for w in range(nW):
            Z,r1=sweep3(z[w*W:burn+(w+1)*W],burn,sig,rule,p,p,skip); mx=max(Z.max(),.3); j=int(Z.argmax()); P=p_hw(mx,r1) if f==0 else p_rough(mx,1-r1); nx=nx2=np.nan
            if w+1<nW: q=z[(w+1)*W:burn+(w+2)*W]; nx=sweep3(q,burn,sig,rule,p[j:j+1],p[j:j+1],skip)[0][0]
            out.append(dict(uni=uni,series=s,tag=tag,fam=f,start=ix[burn+w*W],p=min(1,P),p_bonf=min(1,len(p)*norm.sf(Z.max())),z0=nx,z=Z.max()))
for k,s in enumerate(d):
    for era,frm in (('1963',None if own or uni in('intl','etf') else '1963-07-01'),('1926','1926')):
        if era=='1926' and uni not in('industry','sizebm'): continue
        x=clean(s,frm)
        if len(x)>625+61+1260:
            z,ix=scale(x,60)
            for sk in (0,1,2): run(f'{era} skip{sk}',z,ix,48,5,125,1260,sk,k,s)
        wk=x.groupby(x.index.to_period('W-FRI')).sum(); wk.index=wk.index.start_time
        if len(wk)>125+13+252:
            z,ix=scale(wk,12); run(f'{era} weekly',z,ix,24,1,25,252,0,k,s)
r=pd.DataFrame(out); r.to_parquet(f'../results/r4_stale_{uni}.parquet'); print(uni,len(r))
