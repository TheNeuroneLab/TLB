"""Real markets. argv: universe family. Sign randomisation gives exact p-values; geometry gives closed-form ones."""
import sys,os; os.environ['NUMBA_NUM_THREADS']='3'
from kernels import *; from geometry import *; import pandas as pd
uni=sys.argv[1]; fams=[0,1,2]; B=1000; M=48; lo,hi=5,125; W=1260; burn=625
d=pd.read_parquet(f'../data/{uni}.parquet'); out=[]; cur=[]
def scale(x):
    v=pd.Series(x**2).ewm(halflife=60,min_periods=60).mean().shift(1).values; z=x/np.sqrt(v); return z
for k,s in enumerate(d):
    x=d[s].dropna()
    if uni=='fx': x=x[x.abs()<.2]
    if uni not in('industry','sizebm'): x=x-x.expanding(60).mean().shift(1).fillna(0)
    x=x[(d[s].reindex(x.index)!=0)|(uni in('industry','sizebm'))]
    if uni in('industry','sizebm'): x=x['1963-07-01':]
    if len(x)<burn+61+W: continue
    dt=x.index[60:]; z=scale(x.values.astype(float))[60:]; z=np.clip(z,-10,10); ok=np.isfinite(z); z=z[ok];dt=dt[ok]
    nW=(len(z)-burn)//W
    for f in fams:
        p=grid(f,M,lo,hi); cl=solve(lambda c:p_length(c,.5*np.log(hi/lo))) if f==0 else None
        rh=1/np.cosh(np.diff(np.arctanh(p))) if f<2 else np.sqrt(p[:-1]/p[1:])
        if f==1: rh=2/np.pi*np.arcsin(rh)
        pf=(lambda c,r:p_hw(c,r)) if f==0 else (lambda c,r:p_rough(c,1-r))
        cg=solve(lambda c:pf(c,rh)); cg1=solve(lambda c:pf(c,rh),.01)
        prev=None
        for w in range(nW):
            seg=z[w*W:burn+(w+1)*W]; Z,r1,r2=sweep(seg,burn,f,p,p,np.empty((1,1)),False); mx=Z.max(); j=int(Z.argmax())
            F,A=flips(seg,burn,f,p,p,B,7919*k+13*w); Fm=F.max(1)
            nxt=np.nan
            if w+1<nW: nxt=sweep(z[(w+1)*W:burn+(w+2)*W],burn,f,p,p,np.empty((1,1)),False)[0][j]
            sd=Z.std(ddof=1)
            out.append(dict(uni=uni,series=s,fam=f,win=w,start=dt[burn+w*W],zmax=mx,par=p[j],p_rand=(1+(Fm>=mx).sum())/(B+1),p_geo=float(min(1,pf(max(mx,.3),r1))),p_prior=float(min(1,pf(max(mx,.3),rh))),
              p_bonf=min(1,len(p)*norm.sf(mx)),dsr_rej=mx>dsr_hurdle(sd,len(p)),size05=(Fm>cg).mean(),size01=(Fm>cg1).mean(),size_bonf=(Fm>norm.isf(.05/len(p))).mean(),size_dsr=(Fm>dsr_hurdle(F.std(1,ddof=1),len(p))).mean(),
              len_real=np.arccos(r1).sum(),len_flip=A.mean(),len_prior=np.arccos(rh).sum(),rough_real=(1-r1).sum(),rough_prior=(1-rh).sum(),alpha=np.log2((1-r2).mean()/(1-r1).mean()),
              cross_flip=(np.diff(np.sign(F),axis=1)!=0).sum(1).mean(),z_next=nxt,z_all=Z.mean()))
r=pd.DataFrame(out); r.to_parquet(f'../results/real_{uni}.parquet'); print(uni,len(r),r.groupby('fam')[['size05','size01','size_bonf','size_dsr']].mean().round(4).to_dict())
