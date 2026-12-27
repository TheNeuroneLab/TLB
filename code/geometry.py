"""Prices of a parameter sweep. rho = correlations of adjacent trial P&Ls (ordered sweep)."""
import numpy as np, numba as nb, math
from scipy.stats import norm
from scipy.special import owens_t
from scipy.optimize import brentq
def nu(x):
    x=np.maximum(np.asarray(x,float),1e-6)
    return np.where(x<1e-3,1-.583*x,(2/x)*(norm.cdf(x/2)-.5)/((x/2)*norm.cdf(x/2)+norm.pdf(x/2)))
def length(rho): return float(np.arccos(np.clip(rho,-1,1)).sum())
def p_length(c,L): return norm.sf(c)+L/(2*np.pi)*np.exp(-c*c/2)
@nb.njit(cache=True)
def _walk(c,a,m):
    """sum_i q_i q_{m-i}, q_j = P(S_1<=0,...,S_j<=0), S Gaussian walk with step mean -c^2 a, variance 2c^2 a (Spitzer recursion)"""
    P=np.empty(m+1); q=np.empty(m+1); q[0]=1.
    for k in range(1,m+1): P[k]=.5*math.erfc(-c*math.sqrt(k*a/2)/math.sqrt(2.))
    for n in range(1,m+1):
        s=0.
        for k in range(1,n+1): s+=P[k]*q[n-k]
        q[n]=s/n
    t=0.
    for i in range(m+1): t+=q[i]*q[m-i]
    return t
def trials_rough(c,a):
    """equivalent independent trials of a rough sweep; a = 1-rho per step. Unequal steps enter through nu(.), edges through the mean step"""
    a=np.maximum(np.asarray(a,float),1e-12); m=len(a); b=a.mean(); w=_walk(c,b,m)
    return max(1.,w+c*c*(np.sum(a*nu(c*np.sqrt(2*a)))-m*b*float(nu(c*np.sqrt(2*b)))))
def p_rough(c,a): return norm.sf(c)*trials_rough(c,a)
def p_rough_v1(c,a):
    """first version, without the edge term"""
    a=np.asarray(a); return norm.sf(c)*(1+c*c*np.sum(a*nu(c*np.sqrt(2*a))))
def p_rough_cont(c,A): return norm.sf(c)*(2+c*c*A)
def joint_equal(c,rho):
    """P(Z1>c,Z2>c), correlation rho; Owen's T: = sf(c) - 2 T(c, sqrt((1-rho)/(1+rho))) """
    return norm.sf(c)-2*owens_t(c,np.sqrt((1-rho)/(1+rho)))
def p_hw(c,rho):
    """Hunter-Worsley path bound, valid for any grid: sf(c)+sum P(Z_i<=c<Z_{i+1})"""
    rho=np.clip(rho,-1+1e-12,1); return norm.sf(c)+2*np.sum(owens_t(c,np.sqrt((1-rho)/(1+rho))))
def p_area(c,L1,L2):
    e=np.exp(-c*c/2); return norm.sf(c)+L1*e/(2*np.pi)+L2*c*e/(2*np.pi)**1.5
def solve(f,alpha=.05): return brentq(lambda c:f(c)-alpha,.5,8)
def dsr_hurdle(sdZ,N,alpha=.05):
    """Deflated-Sharpe hurdle in t units: E[max of N] with trial dispersion sdZ, plus z_alpha"""
    g=np.euler_gamma; N=np.maximum(N,1.0001)
    e=np.where(N>1.01,(1-g)*norm.ppf(1-1/N)+g*norm.ppf(1-1/(N*np.e)),0)
    return sdZ*np.maximum(e,0)+norm.isf(alpha)
