"""V7a: screening bound against 2 million draws of the Gaussian limit (one parameter)."""
import os; os.environ['VECLIB_MAXIMUM_THREADS']='8'
from screen import *; import pandas as pd,time
rng=np.random.default_rng(71); U=.5*np.log(50); o=[]
sech=lambda d:1/np.cosh(d)
K={'binary':lambda d:2/np.pi*np.arcsin(sech(d)),'nested':lambda d:np.exp(-d),'binary lookback':lambda d:2/np.pi*np.arcsin(np.exp(-d))}
for k,f in K.items():
    for m in (10,60,246):
        u=np.linspace(0,U,m); C=f(np.abs(u[:,None]-u)); np.fill_diagonal(C,1); w,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w,0,None))).astype(np.float32)
        M=np.concatenate([(rng.standard_normal((50000,m),dtype=np.float32)@R.T).max(1) for _ in range(16)])
        t=time.perf_counter(); S=screen_stat(f,m,U/max(m-1,1)); h=solve(S); t=time.perf_counter()-t; h1=solve(S,.01)
        r=dict(kind=k,m=m,q95=np.quantile(M,.95),screen=h,size=(M>h).mean(),q99=np.quantile(M,.99),screen99=h1,size1=(M>h1).mean(),sec=t)
        for c in (1.645,2.,2.5,3.,3.5): r[f'r{c}']=S(c)/(M>c).mean()
        a=1-f(np.diff(u)); r['rough']=solve(lambda c:p_rough(c,a)) ; o.append(r)
d=pd.DataFrame(o); d.to_csv('../results/r4_screen1.csv',index=False); print(d.round(4).to_string())
