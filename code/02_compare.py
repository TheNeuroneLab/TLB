"""Competing corrections as the grid is refined: size, power, hurdle, cost. argv: family (0/1) threads"""
import sys,os; os.environ['NUMBA_NUM_THREADS']='2'; os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['VECLIB_MAXIMUM_THREADS']='2'
from kernels import *; from geometry import *; import pandas as pd,time,warnings; warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans; from sklearn.metrics import silhouette_samples
from joblib import Parallel,delayed
fam=int(sys.argv[1]); T=2500; burn=1000; hs=.5**(1/40.)
@nb.njit
def path(n,ncp,T,fam,seed):
    np.random.seed(seed); r=np.empty(n); s=0.;k=np.sqrt(1-hs**2);b=ncp/np.sqrt(T)
    for t in range(n):
        x=s*k; f=x if fam==0 else (1. if x>0 else -1.); r[t]=b*f+np.random.standard_normal(); s=hs*s+r[t]
    return r
def onc(C):
    D=np.sqrt(np.clip((1-C)/2,0,None)); best=(-9,1)
    for k in range(2,min(10,len(C)-1)+1):
        l=KMeans(k,n_init=2,random_state=0).fit_predict(D); s=silhouette_samples(D,l); q=s.mean()/s.std() if s.std()>0 else 0
        if q>best[0]: best=(q,k)
    return best[1]
rng=np.random.default_rng(3); BS=300
W=np.zeros((BS,T),np.float32)
for b in range(BS):                              # stationary bootstrap, mean block 10
    new=rng.random(T)<.1; new[0]=True; st=rng.integers(0,T,T); idx=np.empty(T,int); c=0
    lastpos=np.maximum.accumulate(np.where(new,np.arange(T),0)); idx=(st[lastpos]+np.arange(T)-lastpos)%T; W[b]=np.bincount(idx,minlength=T)
G=rng.standard_normal((20000,160))
def one(m,ncp,seed,heavy):
    p=grid(fam,m); y=np.empty((T,m)); t0=time.perf_counter(); Z,r1,r2=sweep(path(T+burn,ncp,T,fam,seed),burn,fam,p,p,y,True); M=Z.max(); o={}
    t0=time.perf_counter(); o['geometric']=(solve(lambda c:p_hw(c,r1)) if fam==0 else solve(lambda c:p_rough(c,1-r1))); tg=time.perf_counter()-t0
    o['none']=1.6449; o['bonferroni']=norm.isf(.05/m); sd=Z.std(ddof=1); o['dsr_nominal']=float(dsr_hurdle(sd,m))
    C=np.corrcoef(y.T); rb=(C.sum()-m)/(m*(m-1)); o['dsr_avgcorr']=float(dsr_hurdle(sd,rb+(1-rb)*m))
    ev=np.linalg.eigvalsh(C); o['sidak_eigen']=norm.isf(1-.95**(1/max(1,ev.sum()**2/(ev**2).sum())))
    if heavy:
        o['dsr_cluster']=float(dsr_hurdle(sd,onc(C)))
        t0=time.perf_counter(); yc=(y-y.mean(0)).astype(np.float32); S=np.sqrt((y**2).sum(0)); o['reality_check']=np.quantile((W@yc/S).max(1),.95); o['t_rc']=time.perf_counter()-t0
        t0=time.perf_counter(); w,v=np.linalg.eigh(C); o['gauss_sim']=np.quantile((G[:,:m]@(v*np.sqrt(np.clip(w,0,None))).T).max(1),.95); o['t_gs']=time.perf_counter()-t0; o['t_geo']=tg
    return M,o
out=[]
for m in (5,10,20,40,80,160):
    for ncp in (0,3.0,4.0):
        R=Parallel(4,batch_size=20)(delayed(one)(m,ncp,1000003*int(ncp)+s,s<1500) for s in range(3000))
        M=np.array([a for a,_ in R]); D=pd.DataFrame([b for _,b in R]); row=dict(fam=fam,m=m,ncp=ncp)
        for k in D:
            v=D[k].dropna()
            if k.startswith('t_'): row[k]=v.median(); continue
            row['c_'+k]=v.mean(); row['rej_'+k]=(M[v.index]>v).mean()
        out.append(row)
pd.DataFrame(out).to_csv(f'../results/compare_{fam}.csv',index=False)
