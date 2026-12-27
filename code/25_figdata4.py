"""Exact hurdles for the choice of a start date: ten years of daily data, every start date."""
from geometry import *; import pandas as pd; rng=np.random.default_rng(8); T=2520; xs=[1.25,1.5,2,3,5,7,10,15,20]; k=[int(round(T/x)) for x in xs]; M=[[] for _ in xs]; q=1/np.sqrt(np.arange(1,T+1,dtype=np.float32))
for _ in range(20):
    Z=np.cumsum(rng.standard_normal((5000,T),dtype=np.float32),1)*q; m=np.maximum.accumulate(Z[:,::-1],1)[:,::-1]
    for i,a in enumerate(k): M[i].append(m[:,a-1])
o=[]
for x,a,z in zip(xs,k,M):
    n=np.arange(a,T+1); z=np.concatenate(z); o.append(dict(x=x,q95=np.quantile(z,.95),geo=solve(lambda c:p_rough(c,1-np.sqrt(n[:-1]/n[1:]))),bonf=norm.isf(.05/len(n)),none=(z>1.6449).mean()))
d=pd.DataFrame(o); d.to_csv('../results/r3_start.csv',index=False); print(d.round(3).to_string())
