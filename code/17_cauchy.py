"""T4 follow-up. (a) size-matched power against the Cauchy combination; (b) who gets the credit when only one of ten assets has skill."""
import os,sys; os.environ['NUMBA_NUM_THREADS']='8'
from kernels import *; from geometry import *; import pandas as pd; from scipy.stats import cauchy
@nb.njit
def dgp(n,ncp,T,fam):
    r=np.empty(n); s=0.; h=.5**(1/40.); k=np.sqrt(1-h*h); b=ncp/np.sqrt(T)
    for t in range(n):
        x=s*k; f=x if fam==0 else (1. if x>0 else -1.); r[t]=b*f+np.random.standard_normal(); s=h*s+r[t]
    return r
@nb.njit(parallel=True)
def many(B,A,T,fam,p,ncp,seed):
    Z=np.empty((B,A,len(p)))
    for b in nb.prange(B):
        np.random.seed(seed+b)
        for a in range(A): Z[b,a]=sweep(dgp(T+1000,ncp if a==0 else 0.,T,fam),1000,fam,p,p,np.empty((1,1)),False)[0]
    return Z
cz=lambda Z:cauchy.sf(np.tan((.5-norm.sf(Z))*np.pi).mean(1)); o=[]
for fam in (0,1):
    for m in (20,160):
        p=grid(fam,m); T=2500; N=many(40000 if m==20 else 20000,1,T,fam,p,0.,5000003)[:,0]; cM=np.quantile(N.max(1),.95); cC=np.quantile(cz(N),.05); se=cz(N)<.05
        for ncp in (2.,2.5,3.,3.5):
            Z=many(10000,1,T,fam,p,ncp,9000011)[:,0]; o.append(dict(fam=fam,m=m,ncp=ncp,size_cauchy=se.mean(),max_matched=(Z.max(1)>cM).mean(),cauchy_matched=(cz(Z)<cC).mean()))
o=pd.DataFrame(o); o.to_csv('../results/cauchy_matched.csv',index=False); print(o.round(3).to_string()); q=[]
for fam in (0,1):
    p=grid(fam,40); rho=1/np.cosh(np.diff(np.arctanh(p))); rho=rho if fam==0 else 2/np.pi*np.arcsin(rho); c=solve(lambda c:10*(p_hw(c,rho) if fam==0 else p_rough(c,1-rho)))
    for ncp in (2.,3.,4.):
        Z=many(5000,10,2500,fam,p,ncp,31000003); a=Z.max(2); win=a.argmax(1); M=a.max(1); C=cz(Z.reshape(len(Z),-1))<.05
        q.append(dict(fam=fam,ncp=ncp,geo_reject=(M>c).mean(),geo_wrong=((M>c)&(win>0)).mean(),cauchy_reject=C.mean(),cauchy_wrong=(C&(win>0)).mean(),geo_right=((M>c)&(win==0)).mean(),cauchy_right=(C&(win==0)).mean()))
q=pd.DataFrame(q); q.to_csv('../results/credit.csv',index=False); print(q.round(3).to_string())
