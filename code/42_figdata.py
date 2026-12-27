"""Data for the round-4 tables and figures: dose response within market and window, refinement rate, prices of the added rules, size with a skipped day."""
import os; os.environ['NUMBA_NUM_THREADS']='2'
from kernels3 import *; from screen import *; from fe import *; import glob
r=pd.concat([pd.read_parquet(f) for f in glob.glob('../results/r4_stale_*.parquet')]); r=r[~r.uni.isin(['etf','futures'])]; r['mk']=r.uni+np.where(r.uni=='intl',r.series.str.split(' ').str[0],''); r['per']=(r.start.dt.year-1931)//5; rng=np.random.default_rng(1); o=[]; B=[0,.001,.01,.05,.2,.5,1.01]
for tag in ('1963 skip0','1963 skip1'):
    for f in (0,1,2):
        g=r[(r.tag==tag)&(r.fam==f)].dropna(subset=['z0']); b=np.digitize(g.p,B)-1; c=pd.factorize(pd.MultiIndex.from_frame(g[['mk','per']]))[0]; k=pd.factorize(g.per)[0]; y=within(g.z0.values[:,None],c)[:,0]; D=np.stack([(b==i)*1. for i in range(6)],1); Dw=within(D,c); G=k.max()+1; ref=5
        X=np.delete(Dw,ref,1); W=rng.integers(0,G,(3000,G)); XX=np.stack([X[k==i].T@X[k==i] for i in range(G)]); XY=np.stack([X[k==i].T@y[k==i] for i in range(G)]); be=np.linalg.solve(XX.sum(0),XY.sum(0)); bs=np.array([np.linalg.lstsq(XX[w].sum(0),XY[w].sum(0),rcond=None)[0] for w in W]); lo,hi=np.quantile(bs,[.025,.975],0)
        for i in range(5): o.append(dict(tag=tag,fam=f,bin=i,n=int((b==i).sum()),mean=be[i],lo=lo[i],hi=hi[i]))
d=pd.DataFrame(o); d.to_csv('../results/r4_dose.csv',index=False); print(d.round(2).to_string())
print('N for 50% Bonferroni power',{x:round(.05/norm.sf(x)) for x in (2.5,3,3.5,4,4.5,5)})
arc=lambda C:2/np.pi*np.arcsin(C); q=[]; ell=1.9552
def add(n,rg,f,pts): q.append(dict(rule=n,range=rg,trials2=f(2.)/norm.sf(2),trials3=f(3.)/norm.sf(3),h05=solve(f),h01=solve(f,.01),points=pts,bonf=norm.isf(.05/pts)))
w=1/(2*np.pi)/.5; u=np.linspace(0,ell,20001); ph=lambda C:(np.sqrt(np.clip(1-C*C,0,None))+C*(np.pi/2+np.arcsin(C)))/np.pi; sh=1/np.cosh(np.diff(u)); L1=np.arccos(ph(sh)).sum(); L2=np.arccos((1+sh)/2).sum(); print('lengths long-only',L1,'1+X',L2)
add('Momentum, long-only','5--250',lambda c:p_length(c,L1),246); add('Momentum, long/flat','5--250',lambda c:p_rough_cont(c,ell/np.pi),246); add('One plus signal','5--250',lambda c:p_length(c,L2),246)
L=np.arange(5,251.); C=arc(np.sqrt(np.minimum(L[:,None],L)/np.maximum(L[:,None],L))); np.fill_diagonal(C,1); add('Lookback, binary','5--250',screen1(C),246)
h=np.arange(5,251); uu=np.arctanh(.5**(1/h)); C=arc(1/np.cosh(uu[:,None]-uu)); np.fill_diagonal(C,1); add('Momentum, binary (screening)','5--250',screen1(C),246)
F,S=[x.ravel() for x in np.meshgrid(np.round(np.geomspace(5,50,16)),np.round(np.geomspace(60,250,16)),indexing='ij')]; C=arc(sigcor(weights(3,F,S))); np.fill_diagonal(C,1); add('Price crossover, binary','5--50, 60--250',screenC(C),256)
q=pd.DataFrame(q); q.to_csv('../results/r4_prices.csv',index=False); print(q.round(3).to_string())
x=pd.read_parquet('../data/industry.parquet')['1963-07-01':]; o=[]
for k,s in enumerate(list(x)[::4]):
    a=x[s].dropna(); v=np.sqrt(pd.Series(a.values**2).ewm(halflife=60,min_periods=60).mean().shift(1).values)[60:]; z=np.clip(a.values[60:]/v,-10,10)
    for f,(sg,ru) in enumerate(((0,0),(0,1),(1,0))):
        p=grid(f,48,5,125)
        for w_ in range(0,12,3):
            z_=z[w_*1260:625+(w_+1)*1260]
            if len(z_)<1885: continue
            Z,r1=sweep3(z_,625,sg,ru,p,p,1); M=flips3(z_,625,sg,ru,p,p,1,200,k*100+w_).max(1); pf=(lambda c:p_hw(max(c,.3),r1)) if f==0 else (lambda c:p_rough(max(c,.3),1-r1)); o.append(dict(f=f,size=(M>solve(pf)).mean(),same=((1+(M>=Z.max()).sum())/201<.05)==(pf(Z.max())<.05)))
print('skip 1: size, agreement'); print(pd.DataFrame(o).groupby('f').mean().round(4))
