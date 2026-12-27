"""Two-parameter sweeps (fast/slow EWMA crossover): area formula against simulation."""
import os; os.environ['NUMBA_NUM_THREADS']='4'
from kernels import *; from geometry import *; import pandas as pd
def rho(l1,l2,k1,k2):
    ip=lambda a,b:1/(1-a*b); f=lambda a,b,c,d: ip(a,c)-ip(a,d)-ip(b,c)+ip(b,d)
    return f(l2,l1,k2,k1)/np.sqrt(f(l2,l1,l2,l1)*f(k2,k1,k2,k1))
def lk(F,S):
    "L1 (half boundary length) and L2 (area) on a parameter rectangle from correlations only"
    A,Bq=np.meshgrid(F,S,indexing='ij'); d=lambda a,b,c,e: np.arccos(np.clip(rho(a,b,c,e),-1,1))
    a=d(A[:-1,:-1],Bq[:-1,:-1],A[1:,:-1],Bq[1:,:-1]); b=d(A[:-1,:-1],Bq[:-1,:-1],A[:-1,1:],Bq[:-1,1:]); c=d(A[1:,:-1],Bq[1:,:-1],A[:-1,1:],Bq[:-1,1:])
    s=(a+b+c)/2; ar=np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c),0))
    a2=d(A[1:,1:],Bq[1:,1:],A[1:,:-1],Bq[1:,:-1]); b2=d(A[1:,1:],Bq[1:,1:],A[:-1,1:],Bq[:-1,1:]); s2=(a2+b2+c)/2; ar2=np.sqrt(np.maximum(s2*(s2-a2)*(s2-b2)*(s2-c),0))
    per=a[:,0].sum()+b[0,:].sum()+b2[-1,:].sum()*0+d(A[-1,:-1],Bq[-1,:-1],A[-1,1:],Bq[-1,1:]).sum()+d(A[:-1,-1],Bq[:-1,-1],A[1:,-1],Bq[1:,-1]).sum()
    return per/2,(ar+ar2).sum()
hl=lambda a,b,n: .5**(1/np.exp(np.linspace(np.log(a),np.log(b),n)))
out=[]
for (f0,f1,s0,s1) in ((2,20,30,250),(5,20,40,120),(1,5,10,250)):
    L1,L2=lk(hl(f0,f1,121),hl(s0,s1,121))
    for n in (4,8,16):
        F,S=hl(f0,f1,n),hl(s0,s1,n); A,Bq=np.meshgrid(F,S,indexing='ij'); m=n*n
        for dgp in (0,2):
            Z,_,_=mc(5000,1200,6,A.ravel(),Bq.ravel(),4000,5,dgp); M=Z.max(1); c=solve(lambda c:p_area(c,L1,L2)); cb=norm.isf(.05/m); dn=dsr_hurdle(Z.std(1,ddof=1),m)
            out.append(dict(rect=f'{f0}-{f1}/{s0}-{s1}',L1=L1,L2=L2,trials=m,dgp=dgp,c_area=c,q95=np.quantile(M,.95),size_area=(M>c).mean(),c_bonf=cb,size_bonf=(M>cb).mean(),c_dsr=dn.mean(),size_dsr=(M>dn).mean(),Neq3=p_area(3,L1,L2)/norm.sf(3)))
d=pd.DataFrame(out); d.to_csv('../results/twoparam.csv',index=False); print(d.round(3).to_string())
