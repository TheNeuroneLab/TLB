"""Size of each hurdle under the null, by rule family, grid, sample length and return process."""
import sys,os; os.environ['NUMBA_NUM_THREADS']=sys.argv[2] if len(sys.argv)>2 else '8'
from kernels import *; from geometry import *; import pandas as pd
fams=[int(c) for c in sys.argv[1]]; B=10000; out=[]
name=['EWMA proportional','EWMA binary','Lookback proportional','Lookback binary','Entry threshold','EWMA capped']
from scipy.stats import norm as N_
def pop(f,p):
    if f in(0,1,5):
        u=np.arctanh(p); rho=1/np.cosh(np.diff(u))
        if f==1: rho=2/np.pi*np.arcsin(rho)
        if f==5:   # Mehler by quadrature
            x,w=np.polynomial.hermite_e.hermegauss(80); w=w/w.sum(); F=np.clip(x,-1,1); o=[]
            for q in rho: o.append((w[:,None]*w*F[:,None]*np.clip(q*x[:,None]+np.sqrt(1-q*q)*x,-1,1)).sum())
            g=np.linspace(-9,9,200001); v=np.trapezoid(np.clip(g,-1,1)**2*N_.pdf(g),g); fac=N_.cdf(1)*2-1
            rho=1-(1-rho)*fac/v     # leading term; exact enough for fine grids
        return rho
    if f in(2,3):
        rho=np.sqrt(p[:-1]/p[1:]); return rho if f==2 else 2/np.pi*np.arcsin(rho)
    if f==4: s=N_.sf(p); return np.sqrt(s[1:]/s[:-1])
for f in fams:
  for dgp in (0,1,2):
    for T in (1000,2500,5000):
      for m in (10,40,160):
        p=grid(f,m); Z,R1,R2=mc(T,1000 if f not in(2,3) else 260,f,p,p,B if T<5000 else B//2,1000*T+m,dgp); M=Z.max(1); mm=len(p); rho=pop(f,p)
        h=dict(uncorrected=1.6449,bonf=norm.isf(.05/mm),hw=solve(lambda c:p_hw(c,rho)),rough=solve(lambda c:p_rough(c,1-rho)),length=solve(lambda c:p_length(c,length(rho))))
        h1=dict(hw=solve(lambda c:p_hw(c,rho),.01),rough=solve(lambda c:p_rough(c,1-rho),.01))
        # hurdles estimated from each path's own P&L correlations
        sub=slice(0,1500); hh=np.array([solve(lambda c:p_hw(c,x)) for x in R1[sub]]); hr=np.array([solve(lambda c:p_rough(c,1-x)) for x in R1[sub]])
        d=h['bonf']; dn=dsr_hurdle(Z.std(1,ddof=1),mm)
        out.append(dict(family=name[f],dgp=['iid normal','iid t4','GARCH-t5'][dgp],T=T,m=mm,**{'c_'+k:v for k,v in h.items()},**{'size_'+k:(M>v).mean() for k,v in h.items()},
          size1_hw=(M>h1['hw']).mean(),size1_rough=(M>h1['rough']).mean(),size_dsr=(M>dn).mean(),c_dsr=dn.mean(),size_hw_est=(M[sub]>hh).mean(),size_rough_est=(M[sub]>hr).mean(),
          size_short=((-Z).max(1)>(h['hw'] if f in(0,5) else h['rough'])).mean(),q95=np.quantile(M,.95),alpha_hat=np.log2((1-R2).mean()/(1-R1).mean()),len_pop=length(rho),len_est=np.arccos(R1).sum(1).mean(),rough_pop=(1-rho).sum(),rough_est=(1-R1).sum(1).mean()))
pd.DataFrame(out).to_csv(f'../results/size_{sys.argv[1]}.csv',index=False)
