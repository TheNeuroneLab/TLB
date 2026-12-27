"""Sweep kernels. fam: 0 EWMA proportional,1 EWMA binary,2 boxcar proportional,3 boxcar binary,
4 entry threshold on a fixed EWMA (par=threshold in s.d.),5 EWMA capped at +-1 s.d.,6 EWMA crossover (par=fast,par2=slow)"""
import numpy as np, numba as nb
@nb.njit(fastmath=True)
def sweep(r,burn,fam,par,par2,y_out,want):
    n=len(r);m=len(par);a=np.zeros(m);q=np.zeros(m);c1=np.zeros(m);c2=np.zeros(m)
    s=np.zeros(m);s2=np.zeros(m);y=np.zeros(m);sc=np.ones(m)
    cs=np.zeros(n+1)
    for t in range(n): cs[t+1]=cs[t]+r[t]
    lam0=0.
    if fam==4: lam0=.5**(1/20.)
    if fam==5:
        for j in range(m): sc[j]=np.sqrt(1-par[j]**2)
    s0=0.;k0=np.sqrt(1-lam0**2)
    for t in range(n):
        x=r[t]
        if t>=burn:
            if fam==0:
                for j in range(m): y[j]=s[j]*x
            elif fam==1:
                for j in range(m): y[j]=x if s[j]>0 else -x
            elif fam==2:
                for j in range(m): y[j]=(cs[t]-cs[t-int(par[j])])*x
            elif fam==3:
                for j in range(m): y[j]=x if cs[t]-cs[t-int(par[j])]>0 else -x
            elif fam==4:
                z=s0*k0
                for j in range(m): y[j]=(x if z>par[j] else (-x if z<-par[j] else 0.))
            elif fam==5:
                for j in range(m): y[j]=min(1.,max(-1.,s[j]*sc[j]))*x
            else:
                for j in range(m): y[j]=(s2[j]-s[j])*x
            for j in range(m): a[j]+=y[j]
            for j in range(m): q[j]+=y[j]*y[j]
            for j in range(m-1): c1[j]+=y[j]*y[j+1]
            for j in range(m-2): c2[j]+=y[j]*y[j+2]
            if want:
                for j in range(m): y_out[t-burn,j]=y[j]
        if fam==0 or fam==1 or fam==5 or fam==6:
            for j in range(m): s[j]=par[j]*s[j]+x
        if fam==6:
            for j in range(m): s2[j]=par2[j]*s2[j]+x
        s0=lam0*s0+x
    Z=np.zeros(m)                                 # a configuration that never trades: t-ratio 0, no new chance (rho=1)
    for j in range(m):
        if q[j]>0: Z[j]=a[j]/np.sqrt(q[j])
    r1=np.empty(m-1);r2=np.empty(max(m-2,1))
    for j in range(m-1): r1[j]=min(1.,c1[j]/np.sqrt(q[j]*q[j+1])) if q[j]*q[j+1]>0 else 1.
    for j in range(m-2): r2[j]=min(1.,c2[j]/np.sqrt(q[j]*q[j+2])) if q[j]*q[j+2]>0 else 1.
    return Z,r1,r2
@nb.njit
def gen(n,dgp):
    if dgp==0: return np.random.standard_normal(n)
    r=np.empty(n)
    if dgp==1:
        for t in range(n): r[t]=np.random.standard_t(4)/np.sqrt(2.)
        return r
    h=1.                                         # 2: GARCH(1,1), t5 innovations
    for t in range(n):
        r[t]=np.sqrt(h)*np.random.standard_t(5)*np.sqrt(.6); h=.02+.09*r[t]**2+.89*h
    return r
@nb.njit(parallel=True)
def mc(T,burn,fam,par,par2,B,seed,dgp):
    m=len(par);Z=np.empty((B,m));R1=np.empty((B,m-1));R2=np.empty((B,m-2))
    for b in nb.prange(B):
        np.random.seed(seed+b); z,a,c=sweep(gen(T+burn,dgp),burn,fam,par,par2,np.empty((1,1)),False)
        Z[b]=z;R1[b]=a;R2[b]=c[:m-2]
    return Z,R1,R2
@nb.njit(parallel=True)
def flips(r,burn,fam,par,par2,B,seed):
    """sign-randomised sweeps of a real series: |r_t| kept, signs redrawn, signals recomputed"""
    m=len(par);n=len(r);Z=np.empty((B,m));A=np.empty(B)
    for b in nb.prange(B):
        np.random.seed(seed+b); s=np.empty(n)
        for t in range(n): s[t]=r[t] if np.random.random()<.5 else -r[t]
        z,a,c=sweep(s,burn,fam,par,par2,np.empty((1,1)),False)
        Z[b]=z; L=0.
        for j in range(m-1): L+=np.arccos(a[j])
        A[b]=L
    return Z,A
def grid(fam,m,lo=5,hi=250):
    """evenly spaced in the natural (log-time) coordinate"""
    if fam in (0,1,5):
        u=np.linspace(np.arctanh(.5**(1/lo)),np.arctanh(.5**(1/hi)),m); return np.tanh(u)
    if fam in (2,3): return np.unique(np.round(np.exp(np.linspace(np.log(lo),np.log(hi),m)))).astype(float)
    if fam==4: return np.linspace(0,1.5,m)
