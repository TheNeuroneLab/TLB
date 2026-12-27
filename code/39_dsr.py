"""V6, V3: Deflated Sharpe with its skewness and kurtosis term under three trial counts; simulated Gaussian maximum. argv: family"""
import sys; src=open('02_compare.py').read(); src=src[:src.index('out=[]')]; exec(src.replace("NUMBA_NUM_THREADS']='2'","NUMBA_NUM_THREADS']='1'"))
from scipy.stats import skew,kurtosis
def full(m,ncp,seed):
    p=grid(fam,m); y=np.empty((T,m)); Z,r1,r2=sweep(path(T+burn,ncp,T,fam,seed),burn,fam,p,p,y,True); j=int(Z.argmax()); C=np.corrcoef(y.T); rb=(C.sum()-m)/(m*(m-1)); yy=y[:,j]; sr=yy.mean()/yy.std(); g3,g4=skew(yy),kurtosis(yy,fisher=False); SR=y.mean(0)/y.std(0); g=np.euler_gamma; o={}
    for n,N_ in (('nominal',m),('avgcorr',rb+(1-rb)*m),('cluster',onc(C))):
        N_=max(N_,1.0001); s0=SR.std(ddof=1)*max(0,(1-g)*norm.ppf(1-1/N_)+g*norm.ppf(1-1/(N_*np.e))); o[n]=norm.sf((sr-s0)*np.sqrt(T-1)/np.sqrt(1-g3*sr+(g4-1)/4*sr*sr))<.05
    return o
q=[]
for m in (5,160):
    for ncp in (0,3.): q.append(dict(fam=fam,m=m,ncp=ncp,**pd.DataFrame(Parallel(3,batch_size=20)(delayed(full)(m,ncp,1000003*int(ncp)+s) for s in range(1500))).mean()))
d=pd.DataFrame(q); d.to_csv(f'../results/r4_dsr_{fam}.csv',index=False); print(d.round(3).to_string()); c=pd.read_csv(f'../results/compare_{fam}.csv'); print(c[c.m.isin([5,160])][['m','ncp']+[x for x in c if x.startswith('rej')]+['t_gs','t_rc','t_geo']].round(4).to_string())
