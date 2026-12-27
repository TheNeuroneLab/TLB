"""V3, V7, V8: simulated Gaussian maximum and screening bound against the exact test on the stored market sweeps."""
from screen import *; from kernels import grid; import pandas as pd,glob
r=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('../results/real_*.parquet'))]).reset_index(drop=True); rng=np.random.default_rng(2); r['p_sim']=np.nan; r['p_scr']=np.nan
for f in (0,1,2):
    p=grid(f,48,5,125); u=np.arctanh(p) if f<2 else .5*np.log(p); D=np.abs(u[:,None]-u); C=1/np.cosh(D) if f<2 else np.exp(-D); C=2/np.pi*np.arcsin(np.clip(C,-1,1)) if f==1 else C; np.fill_diagonal(C,1)
    w,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w,0,None))).astype(np.float32); M=np.sort(np.concatenate([(rng.standard_normal((50000,len(C)),dtype=np.float32)@R.T).max(1) for _ in range(20)])); i=r.index[r.fam==f]
    r.loc[i,'p_sim']=1-np.searchsorted(M,r.zmax[i])/len(M)
    if f: S=screen1(C); x=np.linspace(.3,7,120); y=np.log([S(c) for c in x]); r.loc[i,'p_scr']=np.exp(np.interp(np.maximum(r.zmax[i],.3),x,y)); print(f,'screen hurdle',solve(S),'sim',np.quantile(M,.95))
    else: r.loc[i,'p_scr']=r.p_prior[i]
def kap(a,b): p=(a==b).mean(); q=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); return (p-q)/(1-q)
e=r.p_rand<.05; o=[]
for n,a in dict(geometric=r.p_geo<.05,prior=r.p_prior<.05,screening=r.p_scr<.05,simulated=r.p_sim<.05,bonf=r.p_bonf<.05,dsr=r.dsr_rej.astype(bool),never=r.p_geo<-1).items():
    for f in (0,1,2,'all'): s=(r.fam==f) if f!='all' else r.fam>=0; b=s&r.p_rand.between(.01,.1); o.append(dict(m=n,fam=f,agree=(a[s]==e[s]).mean(),kappa=kap(a[s],e[s]),near=(a[b]==e[b]).mean(),n=b.sum()))
d=pd.DataFrame(o); d.to_csv('../results/r4_kappa.csv',index=False); print(d[d.fam=='all'].round(3).to_string()); print(d.pivot(index='m',columns='fam',values='kappa').round(3))
