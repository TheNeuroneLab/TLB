"""T2/T5/T6: next-window performance, dose-response, trading costs."""
import numpy as np,pandas as pd; rng=np.random.default_rng(6); R='../results/hold_'
nm={0:'EWMA proportional',1:'EWMA binary',2:'Lookback proportional'}
def boot(g,mask,col='z0',mask2=None,B=3000):
    st=g.start.values; u,k=np.unique(st,return_inverse=True); K=len(u); z=g[col].values; f=lambda m:(np.bincount(k,m*z,K),np.bincount(k,m*1.,K)); a=f(mask); i=rng.integers(0,K,(B,K)); x=a[0][i].sum(1)/a[1][i].sum(1); e=a[0].sum()/a[1].sum()
    if mask2 is not None: b=f(mask2); x=x-b[0][i].sum(1)/b[1][i].sum(1); e-=b[0].sum()/b[1].sum()
    return e,*np.nanquantile(x,[.025,.975])
S={'original':['industry','sizebm','index','fx','commodity','crypto'],'fresh':['intl','stocks'],'intl':['intl'],'stocks':['stocks']}; o=[]
for sn,us in S.items():
    r=pd.concat([pd.read_parquet(f'{R}{u}_main.parquet') for u in us]).dropna(subset=['z0'])
    for f in (0,1,2):
        g=r[r.fam==f]; a=(g.p_trend<.05).values; b=(g.p_bonf<.05).values; x=a&~b; n=~a
        if x.sum()<8: print(sn,nm[f],'extra',x.sum(),'mean',g.z0[x].mean().round(2),'none',g.z0[n].mean().round(2)); continue
        m=boot(g,x);d=boot(g,x,'z0',n); row=dict(set=sn,fam=nm[f],extra=x.sum(),mean=m[0],none=g.z0[n].mean(),diff=d[0],lo=d[1],hi=d[2],pos=(g.z0[x]>0).mean())
        for c in (1,2,5,10): row[f'net{c}']=g[f'z{c}'][x].mean()
        row['be_med']=g.be_bp[x].median(); row['be_all']=g.be_bp[a].median(); row['be_lb']=g.be_bp[b].median(); o.append(row)
d=pd.DataFrame(o); d.to_csv('../results/oos_costs.csv',index=False); print(d.round(2).to_string())
r=pd.concat([pd.read_parquet(f'{R}{u}_main.parquet') for u in S['original']+S['fresh']]).dropna(subset=['z0']); B=[0,.001,.01,.05,.2,.5,1.01]; r['bin']=pd.cut(r.p_trend,B,right=False)
t=r.groupby(['fam','bin'],observed=True).z0.agg(['mean','size']).unstack(); print(t.round(2).to_string()); t.to_csv('../results/dose.csv')
w=[]
for f in (0,1,2):
    g=r[r.fam==f]
    for i in range(6): m=((g.p_trend>=B[i])&(g.p_trend<B[i+1])).values; e=boot(g,m); w.append(dict(fam=f,bin=i,n=m.sum(),mean=e[0],lo=e[1],hi=e[2]))
pd.DataFrame(w).to_csv('../results/dose_ci.csv',index=False); print(pd.DataFrame(w).round(2).to_string())
