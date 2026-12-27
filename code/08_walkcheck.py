"""E exp(max S) by mixture importance sampling with weights in [0,1], against the Spitzer formula."""
import numpy as np; from geometry import trials_rough
rng=np.random.default_rng(9); n=400000
for c,a,m in ((3.,.05,20),(2.5,.3,8),(3.,.0125,100),(2.,.02,60),(2.5,1.,5)):
    k=c*c*a; i=rng.integers(0,m+1,n); up=np.arange(m)[None]<i[:,None]
    S=np.cumsum(rng.standard_normal((n,m))*np.sqrt(2*k)+np.where(up,k,-k),1); S=np.c_[np.zeros(n),S]; M=S.max(1)
    w=(m+1)/np.exp(S-M[:,None]).sum(1); print(f'c={c} a={a} m={m}: simulated {w.mean():.4f} +- {w.std()/n**.5:.4f}  formula {trials_rough(c,np.full(m,a)):.4f}')
