"""T1: size on both sides with and without the closed-form bias correction."""
import os,sys; os.environ['NUMBA_NUM_THREADS']='3'
from kernels import *; from geometry import *; import pandas as pd
def shift(f,p,T): return np.sinh(np.arctanh(p))/np.sqrt(T) if f==0 else ((p-1)/(2*np.sqrt(p*T)) if f==2 else 0*p)
if __name__=='__main__':
    o=[]
    for f in (0,1,2):
        for T,hi in ((1250,60),(1250,125),(2500,125),(2500,250),(5000,250),(5000,500)):
            p=grid(f,48,5,hi); rho=1/np.cosh(np.diff(np.arctanh(p))) if f<2 else np.sqrt(p[:-1]/p[1:])
            if f==1: rho=2/np.pi*np.arcsin(rho)
            pr=(lambda c:p_hw(c,rho)) if f==0 else (lambda c:p_rough(c,1-rho)); c=solve(pr); c1=solve(pr,.01); s=shift(f,p,T)
            for dgp in (0,1,2):
                Z,_,_=mc(T,max(1000,4*hi) if f<2 else hi+1,f,p,p,12000,501,dgp)
                o.append(dict(fam=f,T=T,hi=hi,dgp=dgp,c=c,trend_raw=(Z.max(1)>c).mean(),trend_cor=((Z+s).max(1)>c).mean(),rev_raw=((-Z).max(1)>c).mean(),rev_cor=((-Z-s).max(1)>c).mean(),
                  trend1_cor=((Z+s).max(1)>c1).mean(),rev1_raw=((-Z).max(1)>c1).mean(),rev1_cor=((-Z-s).max(1)>c1).mean(),bias_err=np.abs(Z.mean(0)+s).max(),bias_max=s.max()))
    d=pd.DataFrame(o); d.to_csv('../results/bias.csv',index=False); print(d.round(3).to_string())
