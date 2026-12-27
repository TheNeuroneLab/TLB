"""Screening bound: P(max Z>c) <= sum_i P(Z_i>c, Z_j<=c for j in J_i), J_i any set of EARLIER configurations. Valid for every finite set (disjointification).
Each term is a small Gaussian orthant problem, solved by separation of variables on a fixed lattice (error well below 1% of the term)."""
import numpy as np,numba as nb,math
from geometry import *
from scipy.special import ndtr,ndtri
def _lattice(n,d):
    from scipy.stats import qmc
    return qmc.Sobol(d,scramble=True,rng=np.random.default_rng(1)).random(n)
_Q=_lattice(1024,40)
@nb.njit(cache=True)
def _cdf(x): return .5*math.erfc(-x*0.7071067811865476)
@nb.njit(cache=True)
def _ppf(p):                                                # Acklam + one Newton step
    if p<=1e-300: return -37.
    if p>=1-1e-16: return 8.2
    a=(-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00)
    b=(-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01)
    c=(-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00)
    d=(7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00)
    if p<.02425: q=math.sqrt(-2*math.log(p)); x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p>1-.02425: q=math.sqrt(-2*math.log(1-p)); x=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else: q=p-.5; r=q*q; x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    e=_cdf(x)-p; return x-e*2.5066282746310002*math.exp(x*x/2)
@nb.njit(cache=True)
def _chol(S):
    n=len(S);L=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1):
            s=S[i,j]
            for k in range(j): s-=L[i,k]*L[j,k]
            L[i,j]=math.sqrt(max(s,1e-12)) if i==j else s/L[j,j]
    return L
@nb.njit(cache=True)
def _term(L,c,Q):
    """P(first>c, all others<=c); the exceedance is drawn first, then the others from the nearest to the farthest"""
    n=len(L);t=0.;y=np.empty(n);p0=_cdf(-c)
    for q in range(len(Q)):
        y[0]=-_ppf(Q[q,0]*p0); w=p0
        for i in range(1,n):
            s=0.
            for k in range(i): s+=L[i,k]*y[k]
            e=_cdf((c-s)/L[i,i]); w*=e
            if w<=0.: w=0.; break
            y[i]=_ppf(min(max(Q[q,i]*e,1e-300),1-1e-16))
        t+=w
    return t/len(Q)
@nb.njit(cache=True,parallel=True)
def _sum(Ls,k,c,Q):
    o=np.empty(len(k))
    for i in nb.prange(len(k)): o[i]=_term(Ls[i,:k[i]+1,:k[i]+1],c,Q)
    return o
class Screen:
    """Cs: correlation matrices, configuration i first, then its conditioning set. mult = number of configurations sharing the term"""
    def __init__(s,Cs,mult=None):
        s.k=np.array([len(c)-1 for c in Cs]); n=s.k.max()+1; s.L=np.zeros((len(Cs),n,n)); s.m=np.ones(len(Cs)) if mult is None else np.asarray(mult,float)
        for i,c in enumerate(Cs): s.L[i,:len(c),:len(c)]=_chol(np.asarray(c,float))
    def __call__(s,c): return float(min(1.,s.m@_sum(s.L,s.k,float(c),_Q)))
def lags(m,r=1.15):
    L=[];x=1.
    while x<m: L.append(int(round(x))); x=max(x*r,x+1)
    return sorted(set(L))
def dyadic(i,r=1.15): return [i-l for l in lags(i+1,r)]
def screen1(C,r=1.15):
    """any ordered sweep, full correlation matrix"""
    return Screen([C[np.ix_([i]+dyadic(i,r),[i]+dyadic(i,r))] for i in range(len(C))])
def screen_stat(f,m,step,r=1.15):
    """stationary sweep, equal steps: terms depend only on the number of usable lags"""
    keys={}
    for i in range(m): J=tuple(i-j for j in dyadic(i,r)); keys[J]=keys.get(J,0)+1
    Cs=[]
    for J in keys: x=np.r_[0.,-np.array(J,float)]*step; Cs.append(f(np.abs(x[:,None]-x[None])))
    return Screen(Cs,list(keys.values()))
def screenC(C,near=20,spread=19):
    """any finite set in any order: condition on the most correlated earlier configurations and on a geometric selection of the others"""
    Cs=[]
    for i in range(len(C)):
        c=np.argsort(-C[i,:i],kind='stable'); J=list(c[:near]); J+=[c[q] for q in np.unique(np.geomspace(near+1,max(i,near+1),spread).astype(int)-1) if q<i and c[q] not in J]
        J=np.array([i]+J); Cs.append(C[np.ix_(J,J)])
    return Screen(Cs)
