"""Start dates and blends with the bias correction of the paper; peaks. Shared kernels for scripts 22 and 23."""
from kernels import *; from geometry import *
import importlib; gen2=importlib.import_module('21_nested').gen2
H=np.array([5.,20.,125.]); LA=.5**(1/H); WT=np.linspace(0,1,101)
def shifts():
    """first-order bias times sqrt(T): one 20-day proportional rule, and each blend of the 5- and 125-day rules"""
    K=2500; k=np.arange(1,K+1); g=[np.sqrt(1-l*l)*l**(k-1) for l in LA]; f=lambda g:sum(g[j]*np.dot(g[:K-j-1],g[j+1:]) for j in range(K-1))
    o=[]
    for w in WT: x=(1-w)*g[0]+w*g[2]; x=x/np.sqrt(x@x); o.append(f(x))
    return np.sinh(np.arctanh(LA[1])),np.array(o)
@nb.njit
def one(r,burn,T1,step,sh,shb,cor):
    """returns max over start dates (binary, proportional, corrected) and over blends (raw, corrected), and the correlation"""
    n=len(r);T=n-burn;s=0.;a=0.;c=0.;l0,l1,l2=LA[1],LA[0],LA[2]; yb=np.empty(T);yp=np.empty(T);y1=np.empty(T);y2=np.empty(T)
    for t in range(n):
        if t>=burn: i=t-burn; yb[i]=r[t] if s>0 else -r[t]; yp[i]=s*r[t]; y1[i]=a*r[t]; y2[i]=c*r[t]
        s=l0*s+r[t];a=l1*a+r[t];c=l2*c+r[t]
    o=np.full(6,-1e9); Sb=0.;Qb=0.;Sp=0.;Qp=0.
    for i in range(T):
        x=yb[T-1-i];Sb+=x;Qb+=x*x;x=yp[T-1-i];Sp+=x;Qp+=x*x
        if i+1>=T1 and (i+1-T1)%step==0: o[0]=max(o[0],Sb/np.sqrt(Qb)); z=Sp/np.sqrt(Qp); o[1]=max(o[1],z); o[2]=max(o[2],z+sh/np.sqrt(i+1))
    q1=np.sqrt((y1**2).mean());q2=np.sqrt((y2**2).mean());S1=y1.sum()/q1;S2=y2.sum()/q2;rh=(y1*y2).mean()/(q1*q2); w0=1/np.sqrt((1-LA[0]**2)); w2=1/np.sqrt(1-LA[2]**2)
    for i in range(101):
        w=WT[i]; z=((1-w)*S1+w*S2)/np.sqrt(T*((1-w)**2+w*w+2*w*(1-w)*rh)); o[3]=max(o[3],z);o[4]=max(o[4],z+shb[i]/np.sqrt(T))
    o[5]=rh; return o
@nb.njit(parallel=True)
def sim(T,T1,step,B,seed,k,scale,sh,shb):
    O=np.empty((B,6))
    for b in nb.prange(B): np.random.seed(seed+b); O[b]=one(gen2(T+700,k,scale),700,T1,step,sh,shb,True)
    return O
@nb.njit(parallel=True)
def flip(r,burn,T1,B,seed,sh,shb):
    O=np.empty((B,6))
    for b in nb.prange(B):
        np.random.seed(seed+b); s=np.empty(len(r))
        for t in range(len(r)): s[t]=r[t] if np.random.random()<.5 else -r[t]
        O[b]=one(s,burn,T1,1,sh,shb,True)
    return O
def blend_c(rh,a=.05): return solve(lambda c:p_length(c,np.arccos(rh)),a)
def npeaks(Z): return ((Z[...,1:-1]>Z[...,:-2])&(Z[...,1:-1]>Z[...,2:])).sum(-1)
def peakf(r1,r2):
    q=(r1[:-1]+r1[1:]-1-r2)/(2*np.sqrt(np.maximum((1-r1[:-1])*(1-r1[1:]),1e-15))); return (.25-np.arcsin(np.clip(q,-1,1))/(2*np.pi)).sum()
