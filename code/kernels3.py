"""Round 4 kernels: one position function for all rules, optional skipped days between signal and trade.
rule: 0 proportional,1 binary,2 long-only proportional max(X,0),3 long/flat,4 one plus X (X standardised)
sig: 0 EWMA(par),1 lookback(par),2 EWMA crossover(par fast,par2 slow),3 price moving-average crossover(par<par2 days)"""
from kernels import *
@nb.njit(fastmath=True)
def sweep3(r,burn,sig,rule,par,par2,skip):
    n=len(r);m=len(par);a=np.zeros(m);q=np.zeros(m);s=np.zeros(m);s2=np.zeros(m);sc=np.ones(m);c1=np.zeros(m);y=np.zeros(m);x=np.zeros(m)
    cs=np.zeros(n+1);cp=np.zeros(n+2)
    for t in range(n): cs[t+1]=cs[t]+r[t]
    for t in range(n+1): cp[t+1]=cp[t]+cs[t]                 # cumulative sum of log prices
    if rule==4:
        for j in range(m): sc[j]=np.sqrt(1-par[j]**2) if sig==0 else 1/np.sqrt(par[j])
    for t in range(n):
        if t>=burn:
            u=t-skip
            if sig==1:
                for j in range(m): x[j]=cs[u]-cs[u-int(par[j])]
            elif sig==3:
                for j in range(m): F=int(par[j]);S=int(par2[j]); x[j]=(cp[u+1]-cp[u+1-F])/F-(cp[u+1]-cp[u+1-S])/S
            elif sig==0:
                for j in range(m): x[j]=s[j]
            else:
                for j in range(m): x[j]=s2[j]-s[j]
            if rule==1:
                for j in range(m): y[j]=r[t] if x[j]>0 else -r[t]
            elif rule==0:
                for j in range(m): y[j]=x[j]*r[t]
            elif rule==2:
                for j in range(m): y[j]=max(x[j],0.)*r[t]
            elif rule==3:
                for j in range(m): y[j]=r[t] if x[j]>0 else 0.
            else:
                for j in range(m): y[j]=(1+x[j]*sc[j])*r[t]
            for j in range(m): a[j]+=y[j]; q[j]+=y[j]*y[j]
            for j in range(m-1): c1[j]+=y[j]*y[j+1]
        if t-skip>=0 and (sig==0 or sig==2):
            z=r[t-skip]
            for j in range(m): s[j]=par[j]*s[j]+z
            if sig==2:
                for j in range(m): s2[j]=par2[j]*s2[j]+z
    Z=np.zeros(m);r1=np.empty(max(m-1,1))
    for j in range(m):
        if q[j]>0: Z[j]=a[j]/np.sqrt(q[j])
    for j in range(m-1): r1[j]=min(1.,c1[j]/np.sqrt(q[j]*q[j+1])) if q[j]*q[j+1]>0 else 1.
    return Z,r1
@nb.njit(parallel=True)
def mc3(T,burn,sig,rule,par,par2,skip,B,seed,dgp):
    Z=np.empty((B,len(par)))
    for b in nb.prange(B): np.random.seed(seed+b); Z[b]=sweep3(gen(T+burn,dgp),burn,sig,rule,par,par2,skip)[0]
    return Z
@nb.njit(parallel=True)
def flips3(r,burn,sig,rule,par,par2,skip,B,seed):
    Z=np.empty((B,len(par)))
    for b in nb.prange(B):
        np.random.seed(seed+b); s=np.empty(len(r))
        for t in range(len(r)): s[t]=r[t] if np.random.random()<.5 else -r[t]
        Z[b]=sweep3(s,burn,sig,rule,par,par2,skip)[0]
    return Z
def weights(sig,par,par2,K=6000):
    """weights on past returns, one row per configuration"""
    k=np.arange(K)[None]; p=np.asarray(par,float)[:,None]; q=np.asarray(par2,float)[:,None]
    if sig==0: return p**k
    if sig==1: return (k<p)*1.
    if sig==2: return q**k-p**k
    return np.minimum((k+1)/p,1)-np.minimum((k+1)/q,1)      # average of log prices over F days: the return k days back enters min(k+1,F) of them
def sigcor(W): G=W@W.T; d=np.sqrt(np.diag(G)); return np.clip(G/np.outer(d,d),-1,1)
def bias3(rule,p):
    """first-order mean of the t-ratio times sqrt(T) for EWMA rules (Stein's lemma), independent normal returns"""
    o=[]
    for l in np.atleast_1d(p):
        k=np.arange(1,8000); w=np.sqrt(1-l*l)*l**(k-1); c=l**k
        phi=(np.sqrt(1-c*c)+c*(np.pi/2+np.arcsin(c)))/np.pi
        g={0:2*c,1:0*c,2:phi*2**1.5,3:0*c+2**1.5/(2*np.sqrt(2*np.pi)),4:2*(1+c)/2**1.5}[rule]; o.append(-.5*(w*g).sum())
    return np.array(o)
