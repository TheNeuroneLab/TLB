"""argv: dgp threads. Start dates and blends, raw and bias-corrected"""
import sys,os; os.environ['NUMBA_NUM_THREADS']=sys.argv[2]
from nested2 import *; import pandas as pd; k=int(sys.argv[1]); sh,shb=shifts(); o=[]; rh0=1/np.cosh(np.diff(np.arctanh(LA[[0,2]])))[0]; cb=blend_c(rh0)
for sc in (0,1):
    for T,T1 in ((1250,250),(2500,250),(2500,500),(5000,500),(5000,1250)):
        for step in (1,125):
            n=np.arange(T1,T+1,step); c=solve(lambda c:p_rough(c,1-np.sqrt(n[:-1]/n[1:]))); O=sim(T,T1,step,10000,501,k,sc,sh,shb); s=(O[:,:3]>c).mean(0); b=(O[:,3:5]>cb).mean(0)
            o.append(dict(dgp=k,scaled=sc,T=T,T1=T1,step=step,points=len(n),c=c,binary=s[0],prop=s[1],prop_cor=s[2],bonf=(O[:,0]>norm.isf(.05/len(n))).mean(),none=(O[:,0]>1.6449).mean(),blend=b[0],blend_cor=b[1],rho=O[:,5].mean()))
d=pd.DataFrame(o); d.to_csv(f'../results/r3_cor_{k}.csv',index=False)
