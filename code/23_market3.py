"""argv: universe threads. Start dates, blends and lucky peaks on market data, with sign randomisation as referee."""
import sys,os; os.environ['NUMBA_NUM_THREADS']=sys.argv[2]
from nested2 import *; import pandas as pd
uni=sys.argv[1]; W,B,burn=1260,300,625; own=uni in('fx','commodity','index','crypto','stocks'); d=pd.read_parquet(f'../data/{uni}.parquet'); sh,shb=shifts(); out=[]
n=np.arange(252,W+1); rs=1-np.sqrt(n[:-1]/n[1:]); cs=solve(lambda c:p_rough(c,rs)); csb=norm.isf(.05/len(n)); g=np.linspace(-1,7,401); ps=np.array([p_rough(max(c,.3),rs) for c in g]); G=[grid(f,48,5,125) for f in (0,1,2)]
for k,s in enumerate(d):
    x=d[s].dropna()
    if uni=='fx': x=x[x.abs()<.2]
    if own: keep=x!=0; x=(x-x.expanding(60).mean().shift(1).fillna(0))[keep]
    if uni in('industry','sizebm'): x=x['1963-07-01':]
    if len(x)<burn+61+W: continue
    v=np.sqrt(pd.Series(x.values**2).ewm(halflife=60,min_periods=60).mean().shift(1).values)[60:]; x=x.iloc[60:]; z=np.clip(x.values/v,-10,10)
    for w in range((len(z)-burn)//W):
        r=z[w*W:burn+(w+1)*W]; o=one(r,burn,252,1,sh,shb,True); F=flip(r,burn,252,B,31*k+w,sh,shb); cr=np.array([blend_c(a) for a in F[:60,5]]); cb=blend_c(o[5]); R=dict(uni=uni,series=s,win=w,start=x.index[burn+w*W],rho=o[5],rho_flip=F[:,5].mean())
        for nm,i,c in (('sb',0,cs),('sp',1,cs),('spc',2,cs),('bl',3,cb),('blc',4,cb)):
            R['size_'+nm]=(F[:,i]>(c if i<3 else blend_c(1/np.cosh(np.log(5.)*1.)) if False else c)).mean() if i<3 else (F[:60,i]>cr).mean(); R['e_'+nm]=(1+(F[:,i]>=o[i]).sum())/(B+1); R['rej_'+nm]=o[i]>c
        R['bonf_sb']=o[0]>csb; R['size_bonf']=(F[:,0]>csb).mean()
        for f in (0,1,2):
            p=G[f]; Z,r1,r2=sweep(r,burn,f,p,p,np.empty((1,1)),False); FZ,_=flips(r,burn,f,p,p,60,7*k+w); R[f'pk{f}']=npeaks(Z); R[f'pkf{f}']=npeaks(FZ).mean(); R[f'pkt{f}']=peakf(r1,r2); R[f'np{f}']=len(p)-2; R[f'len{f}']=np.arccos(r1).sum()
        out.append(R)
pd.DataFrame(out).to_parquet(f'../results/r3_mkt_{uni}.parquet')
