"""U9. Simulated power at the sample length ((c+z)/S)^2. argv: rule(0/1) threads"""
import sys,os; os.environ['NUMBA_NUM_THREADS']=sys.argv[2]
from kernels import *; from geometry import *; import pandas as pd; fam=int(sys.argv[1]); za=norm.ppf(.8); o=[]
@nb.njit(parallel=True)
def run(T,b,fam,par,j,B,seed):
    m=len(par);Z=np.empty((B,m)); k=np.sqrt(1-par[j]**2)
    for i in nb.prange(B):
        np.random.seed(seed+i); n=T+1000; r=np.empty(n); s=0.
        for t in range(n): x=s*k; f=x if fam==0 else (1. if x>0 else -1.); r[t]=b*f+np.random.standard_normal(); s=par[j]*s+r[t]
        z,_,_=sweep(r,1000,fam,par,par,np.empty((1,1)),False); Z[i]=z
    return Z
p=grid(fam,60); u=np.arctanh(p); rho=1/np.cosh(np.diff(u)); rho=2/np.pi*np.arcsin(rho) if fam else rho
c={'geometric':solve(lambda c:p_hw(c,rho) if fam==0 else p_rough(c,1-rho)),'Bonferroni, daily grid':norm.isf(.05/246)}
for S in (.6,.8,1.,1.25,1.5,2.):
    for nm,h in c.items():
        y=((h+za)/S)**2; T=int(round(252*y))
        if nm!='geometric' and S<1: continue
        for hl in (10,40,120):
            j=int(np.abs(np.log(.5)/np.log(p)-hl).argmin()); Z=run(T,S/252**.5,fam,p,j,3000,9); sh=np.sinh(u)/np.sqrt(T)*(fam==0); o.append(dict(fam=fam,S=S,method=nm,c=h,years=y,hl=hl,power=((Z+sh).max(1)>h).mean(),power_known=(Z[:,j]+sh[j]>h).mean()))
d=pd.DataFrame(o); d.to_csv(f'../results/r3_years_{fam}.csv',index=False); print(d.pivot_table(index=['fam','method','S','years'],columns='hl',values='power').round(3).to_string())
