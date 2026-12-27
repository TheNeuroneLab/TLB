"""V10: interval [M-c(2.5%), M+1.96] and point estimate for the t-ratio of the SELECTED rule. argv: kind"""
import os,sys; os.environ['VECLIB_MAXIMUM_THREADS']='2'
from geometry import *; import pandas as pd; kind=sys.argv[1]; rng=np.random.default_rng(12); U=.5*np.log(50); m=121; u=np.linspace(0,U,m); D=np.abs(u[:,None]-u)
S=1/np.cosh(D); C=S if kind=='smooth' else 2/np.pi*np.arcsin(S); np.fill_diagonal(C,1); w,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w,0,None))).astype(np.float32); r1=np.diag(C,1)
pr=(lambda c:p_hw(c,r1)) if kind=='smooth' else (lambda c:p_rough(c,1-r1)); cl=solve(pr,.025); print('lower price',cl)
N=100000; E=rng.standard_normal((N,m),dtype=np.float32)@R.T; DL=np.arange(0,8.01,.25)
# expected excess of the maximum over the truth at the selected rule, skill placed at position a
def bias(a,dl): mu=(dl*C[a]).astype(np.float32); Z=E+mu; j=Z.argmax(1); M=Z[np.arange(N),j]; return M,mu[j]
A=(12,60,108); tab=np.array([[np.subtract(*bias(a,d)).mean() for d in DL] for a in A]); b=tab.mean(0); print('b(delta)',dict(zip(DL[::4],b[::4].round(3)))); print('1/delta',(1/DL[4::4]).round(3))
fwd=DL+b; est=lambda M: np.interp(M,fwd,DL,left=0)          # solves t+b(t)=M; below b(0): zero
o=[]
for a in (0,30,60,90,120):
    for d in (0.,1.,2.,3.,4.,5.):
        E=rng.standard_normal((N,m),dtype=np.float32)@R.T; M,t=bias(a,d); e=est(M); lo,hi=M-cl,M+1.96; k=M>solve(pr)
        o.append(dict(kind=kind,pos=a,delta=d,truth=t.mean(),naive=(M-t).mean(),corrected=(e-t).mean(),rmse_naive=np.sqrt(((M-t)**2).mean()),rmse_cor=np.sqrt(((e-t)**2).mean()),cover=((t>=lo)&(t<=hi)).mean(),miss_lo=(t<lo).mean(),miss_hi=(t>hi).mean(),cover_naive=(np.abs(t-M)<=1.96).mean()))
d=pd.DataFrame(o); d.to_csv(f'../results/r4_corrected_{kind}.csv',index=False); pd.DataFrame(dict(delta=DL,b=b)).to_csv(f'../results/r4_bias_{kind}.csv',index=False); print(d.round(3).to_string())
