import numpy as np,pandas as pd,glob; from geometry import *; from kernels import *; import importlib
rng=np.random.default_rng(21)
r=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('../results/real_*.parquet'))]).reset_index(drop=True)
nm={0:'EWMA proportional',1:'EWMA binary',2:'Lookback proportional'}
print('sweeps',len(r),'series',r.series.groupby(r.uni).nunique().to_dict(),r.series.nunique(),'windows',r.groupby('uni').start.agg(['min','max']))
print('flip backtests (millions)',len(r)*1001*48/1e6)
print('pooled size'); print(r.groupby('fam')[['size05','size01','size_bonf','size_dsr']].mean().round(4))
print('regime correct',(r[r.fam==0].alpha>1.5).mean(),(r[r.fam==1].alpha<1.5).mean(),(r[r.fam==2].alpha<1.5).mean())
print('agreement all',((r.p_geo<.05)==(r.p_rand<.05)).mean(),'prior',((r.p_prior<.05)==(r.p_rand<.05)).mean())
q=r.dropna(subset=['z_next']); st=np.sort(q.start.unique())
for f in (0,1,2):
    g=q[q.fam==f]; a=(g.p_geo<.05).values; b=(g.p_bonf<.05).values; x=a&~b; n=~a; z=g.z_next.values; w=g.start.values
    key={s:i for i,s in enumerate(st)}; k=np.array([key[s] for s in w]); K=len(st)
    A=np.array([np.bincount(k,v,K) for v in (x*z,x*1.,n*z,n*1.)]); d=[]
    for _ in range(4000):
        s=A[:,rng.integers(0,K,K)].sum(1); d.append(s[0]/s[1]-s[2]/s[3])
    print(nm[f],'extra',x.sum(),'mean',z[x].mean().round(3),'share>0',(z[x]>0).mean().round(3),'none',z[n].mean().round(3),(z[n]>0).mean().round(3),'diff',(z[x].mean()-z[n].mean()).round(3),np.quantile(d,[.025,.975]).round(3))
# by era
r['era']=pd.cut(r.start.dt.year,[1960,1985,2000,2030],labels=['<=1985','1986-2000','2001+'])
print(r.assign(g=r.p_geo<.05,b=r.p_bonf<.05,e=r.p_rand<.05).groupby(['fam','era'],observed=True)[['g','b','e']].agg(['sum','mean']).round(3))
# scatter sample
o=[]
for f in (0,1,2):
    g=r[(r.fam==f)&(r.p_rand>.0015)&(r.p_rand<.4)].sample(130,random_state=1); o.append(g[['fam','p_rand','p_geo','p_bonf']])
pd.concat(o).to_csv('../results/fig_scatter.csv',index=False)
# exact limit quantiles by grid size
o=[]
for kind,K in (('smooth',lambda d:1/np.cosh(d)),('binary',lambda d:2/np.pi*np.arcsin(1/np.cosh(d)))):
    for m in (5,10,20,40,80,160,246):
        u=np.linspace(0,.5*np.log(50),m); C=K(np.abs(u[:,None]-u)); w,v=np.linalg.eigh(C); R=v*np.sqrt(np.clip(w,0,None)); M=np.concatenate([(rng.standard_normal((50000,m))@R.T) .max(1) for _ in range(10)])
        rh=K(np.diff(u)); o.append(dict(kind=kind,m=m,q95=np.quantile(M,.95),geo=solve(lambda c:p_hw(c,rh)) if kind=='smooth' else solve(lambda c:p_rough(c,1-rh)),bonf=norm.isf(.05/m)))
d=pd.DataFrame(o); d.to_csv('../results/fig_hurdle.csv',index=False); print(d.round(3))
# one real sweep: Sharpe t-ratio against half-life
x=pd.read_parquet('../data/industry.parquet').iloc[:,0]['1963-07-01':]; v=pd.Series(x.values**2).ewm(halflife=60,min_periods=60).mean().shift(1).values; z=np.clip(x.values/np.sqrt(v),-10,10)[60:]
seg=z[-(1260+625):]; h=np.exp(np.linspace(np.log(5),np.log(125),121)); p=.5**(1/h)
e=pd.DataFrame({'h':h,'prop':sweep(seg,625,0,p,p,np.empty((1,1)),False)[0],'bin':sweep(seg,625,1,p,p,np.empty((1,1)),False)[0]}); e.to_csv('../results/fig_example.csv',index=False); print(x.name,x.index[-1260],e.describe().round(2).loc[['min','max']])
s=pd.read_csv('../results/size_all.csv'); s['geo']=np.where(s.family.isin(['EWMA proportional','EWMA capped']),s.size_hw,s.size_rough); print(s.pivot_table(index=['family','dgp'],columns=['T','m'],values='geo',aggfunc='first').round(3).to_string())
print('scalar speed'); import time; t=time.perf_counter(); [solve(lambda c:p_length(c,1.9)) for _ in range(200)]; print((time.perf_counter()-t)/200)
