"""V5, V7 on market data: long/flat, long-only, binary lookback, price crossover. Prices known before the data; exact test by sign randomisation. argv: universe"""
import sys,os; os.environ['NUMBA_NUM_THREADS']='3'
from kernels3 import *; from screen import *; import pandas as pd
uni=sys.argv[1]; own=uni in('fx','commodity','index','crypto','stocks','futures'); d=pd.read_parquet(f'../data/{uni}.parquet'); W,burn,B=1260,625,300; arc=lambda C:2/np.pi*np.arcsin(C); out=[]
p=grid(0,48,5,125); L=grid(3,48,5,125); F,S=[x.ravel() for x in np.meshgrid(np.round(np.geomspace(5,50,8)),np.round(np.geomspace(60,250,8)),indexing='ij')]
R=sigcor(weights(0,p,p)); C1=arc(sigcor(weights(1,L,L,300))); C2=arc(sigcor(weights(3,F,S)))
for C in (C1,C2): np.fill_diagonal(C,1)
phi=(np.sqrt(np.clip(1-R*R,0,None))+R*(np.pi/2+np.arcsin(R)))/np.pi; lf=1-np.diag(.5+arc(R)/2,1); lo=np.diag(phi,1)
ONLY=sys.argv[2:]
RU={'long flat':(0,3,p,p,lambda c:p_rough(c,lf),bias3(3,p)),'long only':(0,2,p,p,lambda c:p_hw(c,lo),bias3(2,p)),'binary lookback':(1,1,L,L,screen1(C1),0*L),'price crossover':(3,1,F,S,screenC(C2),0*F)}
x_=np.linspace(.3,7,150); PV={k:np.log([v[4](c) for c in x_]) for k,v in RU.items()}; HU={k:solve(v[4]) for k,v in RU.items()}; print(uni,HU)
if ONLY: RU={k:v for k,v in RU.items() if 'crossover' in k}
for k,s in enumerate(d):
    x=d[s].dropna()
    if uni in('fx','futures'): x=x[x.abs()<.2]
    if own: keep=x!=0; x=(x-x.expanding(60).mean().shift(1).fillna(0))[keep]
    if uni=='industry': x=x['1963-07-01':]
    if len(x)<burn+61+W: continue
    v=np.sqrt(pd.Series(x.values**2).ewm(halflife=60,min_periods=60).mean().shift(1).values)[60:]; z=np.clip(x.values[60:]/v,-10,10)
    for n,(sig,rule,a,b,f,sh) in RU.items():
        for w in range((len(z)-burn)//W):
            q=z[w*W:burn+(w+1)*W]; m=(sweep3(q,burn,sig,rule,a,b,0)[0]-sh/np.sqrt(W)).max(); M=(flips3(q,burn,sig,rule,a,b,0,B,7907*k+w)-sh/np.sqrt(W)).max(1)
            out.append(dict(uni=uni,series=s,rule=n,win=w,size=(M>HU[n]).mean(),bonf_size=(M>norm.isf(.05/len(a))).mean(),e=(1+(M>=m).sum())/(B+1),p=float(np.exp(np.interp(max(m,.3),x_,PV[n]))),pb=min(1,len(a)*norm.sf(m))))
r=pd.DataFrame(out); r.to_parquet(f'../results/r4_new_{uni}'+('_x' if ONLY else '')+'.parquet'); print(r.groupby('rule').agg(n=('p','size'),size=('size','mean'),bonf=('bonf_size','mean')).round(4)); print(((r.p<.05)==(r.e<.05)).groupby(r.rule).mean())
