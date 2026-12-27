"""T4: stronger rivals, size and power on coarse and fine grids. argv: family"""
import sys,os; os.environ['NUMBA_NUM_THREADS']='1'; os.environ['VECLIB_MAXIMUM_THREADS']='1'
from kernels import *; from geometry import *; import pandas as pd; from joblib import Parallel,delayed; from scipy.stats import cauchy,skew,kurtosis
fam=int(sys.argv[1]);T=2500;burn=1000
@nb.njit
def path(n,kind,ncp,T,fam,seed):
    np.random.seed(seed); r=np.empty(n); s=0.; mu=0.; h=.5**(1/40.); k=np.sqrt(1-h*h); b=ncp/np.sqrt(T)
    for t in range(n):
        if kind==0: r[t]=np.random.standard_normal()
        elif kind==1:
            x=s*k; f=x if fam==0 else (1. if x>0 else -1.); r[t]=b*f+np.random.standard_normal(); s=h*s+r[t]
        else:                                            # hidden AR(1) trend, half-life 60 days, sd ncp/33 of daily noise
            q=.5**(1/60.); mu=q*mu+np.sqrt(1-q*q)*np.random.standard_normal(); r[t]=ncp/33*mu+np.random.standard_normal()
    return r
def one(m,kind,ncp,seed):
    p=grid(fam,m); y=np.empty((T,m)); Z,r1,r2=sweep(path(T+burn,kind,ncp,T,fam,seed),burn,fam,p,p,y,True); M=Z.max(); o={}
    a=np.log2((1-r2[:m-2]).mean()/(1-r1).mean()); o['geometric']=(p_hw(M,r1) if fam==0 else p_rough(M,1-r1))<.05
    s=np.sinh(np.arctanh(p))/np.sqrt(T) if fam==0 else 0; Mc=(Z+s).max(); o['geometric, bias-corrected']=(p_hw(Mc,r1) if fam==0 else p_rough(Mc,1-r1))<.05
    pv=np.sort(norm.sf(Z)); o['simes']=(pv*m/np.arange(1,m+1)).min()<.05; o['cauchy']=cauchy.sf(np.mean(np.tan((.5-norm.sf(Z))*np.pi)))<.05
    ev=np.clip(np.linalg.eigvalsh(np.corrcoef(y.T)),0,None); sid=lambda k: norm.sf(M)<1-.95**(1/max(1,k))
    o['nyholt']=sid(1+(m-1)*(1-ev.var(ddof=1)/m)); o['liji']=sid(((ev>=1)+(ev-np.floor(ev))).sum()); o['galwey']=sid(np.sqrt(ev).sum()**2/ev.sum()); o['bonferroni']=norm.sf(M)*m<.05
    j=int(Z.argmax()); yy=y[:,j]; sr=yy.mean()/yy.std(); g3,g4=skew(yy),kurtosis(yy,fisher=False); S=y.mean(0)/y.std(0); e=np.euler_gamma
    sr0=S.std(ddof=1)*((1-e)*norm.ppf(1-1/m)+e*norm.ppf(1-1/(m*np.e))); o['dsr_full']=norm.sf((sr-sr0)*np.sqrt(T-1)/np.sqrt(1-g3*sr+(g4-1)/4*sr*sr))<.05
    return o
out=[]
for m in (5,20,80,160):
    for kind,ncp in ((0,0),(1,2.5),(1,3.),(2,2.5)):
        R=pd.DataFrame(Parallel(4,batch_size=50)(delayed(one)(m,kind,ncp,99000017+s) for s in range(4000))).mean(); out.append(dict(m=m,kind=['null','rule','hidden trend'][kind],ncp=ncp,**R))
d=pd.DataFrame(out); d.to_csv(f'../results/rivals_{fam}.csv',index=False); print(d.round(3).to_string())
