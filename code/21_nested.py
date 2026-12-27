"""Round 3, finite samples: U2 start dates, U3 blends, U6 calibration, U7 return processes, U9 sample length."""
import os; os.environ['NUMBA_NUM_THREADS']='8'
from kernels import *; from geometry import *; import pandas as pd; R='../results/r3_'
@nb.njit
def gen2(n,k,scale):
    N=n+500; r=np.empty(N); h=1.; lv=0.; st=0
    for t in range(N):
        if k==0: r[t]=np.random.standard_normal()
        elif k==1: r[t]=np.random.standard_t(3)/np.sqrt(3.)
        elif k==2: h=.02+(.89*h if t==0 else .89*h+.09*r[t-1]**2); r[t]=np.sqrt(h)*np.random.standard_t(5)*np.sqrt(.6)
        elif k==3:
            if t>0: h=.02+.90*h+(.02+.12*(r[t-1]<0))*r[t-1]**2
            r[t]=np.sqrt(h)*np.random.standard_t(5)*np.sqrt(.6)
        elif k==4: lv=.98*lv+.2*np.random.standard_normal(); r[t]=np.exp(lv/2)*np.random.standard_normal()
        elif k==5:
            if np.random.random()<(.01 if st==0 else .03): st=1-st
            r[t]=(1. if st==0 else 2.5)*np.random.standard_normal()
        else: r[t]=1.-np.random.exponential() if np.random.random()<.5 else np.random.standard_normal()
    if scale:
        v=1.; o=np.empty(N); d=.5**(1/60.)
        for t in range(N): o[t]=max(-10.,min(10.,r[t]/np.sqrt(v))); v=d*v+(1-d)*r[t]**2
        return o[500:]
    return r[500:]
@nb.njit(parallel=True)
def mc2(T,burn,fam,par,B,seed,k,scale):
    Z=np.empty((B,len(par)))
    for b in nb.prange(B): np.random.seed(seed+b); z,_,_=sweep(gen2(T+burn,k,scale),burn,fam,par,par,np.empty((1,1)),False); Z[b]=z
    return Z
@nb.njit(parallel=True)
def nest(T,T1,B,seed,k,scale,binary,step):
    """max over start dates (at least T1 days kept) for one 20-day rule; and max over blends of 5- and 125-day rules"""
    M=np.empty(B);Mb=np.empty(B);rh=np.empty(B); la=.5**(1/20.); l1=.5**(1/5.); l2=.5**(1/125.)
    for b in nb.prange(B):
        np.random.seed(seed+b); r=gen2(T+700,k,scale); y=np.empty(T); s=0.;a=0.;c=0.; y1=np.empty(T);y2=np.empty(T)
        for t in range(T+700):
            if t>=700: y[t-700]=(np.sign(s) if binary else s)*r[t]; y1[t-700]=a*r[t]; y2[t-700]=c*r[t]
            s=la*s+r[t]; a=l1*a+r[t]; c=l2*c+r[t]
        S=0.;Q=0.;m=-1e9
        for i in range(T):
            S+=y[T-1-i];Q+=y[T-1-i]**2
            if i+1>=T1 and (i+1-T1)%step==0: m=max(m,S/np.sqrt(Q))
        M[b]=m; y1/=np.sqrt((y1**2).mean()); y2/=np.sqrt((y2**2).mean()); rh[b]=(y1*y2).mean(); m=-1e9; S1=y1.sum();S2=y2.sum()
        for i in range(101): w=i/100; m=max(m,((1-w)*S1+w*S2)/np.sqrt(T*((1-w)**2+w**2+2*w*(1-w)*rh[b])))
        Mb[b]=m
    return M,Mb,rh
if __name__=='__main__':
    N=['normal','t3','GARCH','leverage','stoch. vol.','regimes','skewed']; o=[];B=20000
    for T,T1 in ((2500,250),(2500,500),(5000,500),(5000,1250)):
        for step in (1,21,125):
            n=np.arange(T1,T+1,step); c=solve(lambda c:p_rough(c,1-np.sqrt(n[:-1]/n[1:]))); cb=norm.isf(.05/len(n))
            for k in (0,2,4):
                for bi in (0,1):
                    M,Mb,rh=nest(T,T1,B,77,k,0,bi,step); cc=np.array([solve(lambda c:p_length(c,np.arccos(x))) for x in rh[:3000]]); c0=solve(lambda c:p_length(c,np.arccos(1/np.cosh(np.diff(np.arctanh(.5**(1/np.array([5,125.])))))[0]))); l=.5*np.log(T/T1)
                    o.append(dict(T=T,T1=T1,step=step,points=len(n),dgp=N[k],binary=bi,c=c,c_cont=solve(lambda c:p_rough_cont(c,l)),cb=cb,size=(M>c).mean(),size_none=(M>1.6449).mean(),size_b=(M>cb).mean(),blend=(Mb>c0).mean(),blend_est=(Mb[:3000]>cc).mean(),blend_c=c0))
    d=pd.DataFrame(o); d.to_csv(R+'nested.csv',index=False); print(d.round(3).to_string())
    lv=np.array([.001,.0025,.005,.01,.025,.05,.1,.15,.2]); o=[]
    for f in (0,1,2):
        p=grid(f,48); u=np.arctanh(p) if f<2 else None; rho=1/np.cosh(np.diff(u)) if f<2 else np.sqrt(p[:-1]/p[1:]); rho=2/np.pi*np.arcsin(rho) if f==1 else rho; pf=(lambda c:p_hw(c,rho)) if f==0 else (lambda c:p_rough(c,1-rho)); T=2500
        sh=np.sinh(u)/50 if f==0 else ((p-1)/(2*np.sqrt(p*T)) if f==2 else 0*p); cs=np.array([brentq(lambda c:pf(c)-a,.05,8) for a in lv])
        for k in range(7):
            for sc in (0,1):
                Z=mc2(T,1200,f,p,40000 if k==0 else 20000,99,k,sc); a=(Z+sh).max(1); b=(-Z-sh).max(1); w=Z.max(1)
                for l,c in zip(lv,cs): o.append(dict(fam=f,dgp=N[k],scaled=sc,level=l,c=c,raw=(w>c).mean(),trend=(a>c).mean(),rev=(b>c).mean(),bonf=(w>norm.isf(l/len(p))).mean(),n=len(Z)))
    d=pd.DataFrame(o); d.to_csv(R+'calib.csv',index=False); print(d[d.level.isin([.01,.05])].pivot_table(index=['dgp','scaled'],columns=['level','fam'],values=['raw','trend','rev']).round(3).to_string()); print(d[(d.dgp=='normal')&(d.scaled==0)].round(4).to_string())
