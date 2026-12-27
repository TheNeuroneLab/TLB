"""Round 3, simulations: U1 U2 U3 U4 U5 U8 U9 in the Gaussian limit and in finite samples."""
import os,sys; os.environ['NUMBA_NUM_THREADS']='8'
from kernels import *; from geometry import *; import pandas as pd
R='../results/r3_'; rng=np.random.default_rng(33); U=.5*np.log(50)
ph=lambda u: 1/np.cosh(u[:,None]-u[None,:]); sg=lambda C:2/np.pi*np.arcsin(np.clip(C,-1,1))
def chol(C): w,V=np.linalg.eigh(C); w=np.maximum(w,0); k=w>1e-10*w.max(); return (V[:,k]*np.sqrt(w[k])).astype(np.float32)
def draw(L,B): return L@rng.standard_normal((L.shape[1],B),dtype=np.float32)
def peaks(Z): return ((Z[1:-1]>Z[:-2])&(Z[1:-1]>Z[2:])).sum(0)
o=[]                                                              # U1 U4 U5
for kind in ('smooth','binary'):
    for m in (5,11,21,41,81,161,321,641,1281,2561):
        u=np.linspace(0,U,m); C=ph(u); C=sg(C) if kind=='binary' else C; L=chol(C); mu=3*C[m//2]; r=np.diag(C,1); c=solve(lambda c:p_hw(c,r) if kind=='smooth' else p_rough(c,1-r)); cb=norm.isf(.05/m)
        a=np.zeros((9,)); n=0
        for _ in range(8 if m>700 else 4):
            B=5000 if m>700 else 10000; Z=draw(L,B); M0=Z.max(0); pk=peaks(Z); d0=dsr_hurdle(Z.std(0,ddof=1),m); Y=Z+mu[:,None].astype(np.float32); M=Y.max(0); d1=dsr_hurdle(Y.std(0,ddof=1),m)
            a+=np.array([(M0>c).sum(),(M0>cb).sum(),(M0>d0).sum(),(M>c).sum(),(M>cb).sum(),(M>d1).sum(),M0.sum(),pk.sum(),0]); n+=B
        a/=n; o.append(dict(kind=kind,m=m,c=c,cb=cb,size=a[0],size_b=a[1],size_d=a[2],power=a[3],power_b=a[4],power_d=a[5],emax=a[6],peaks=a[7],n=n))
d=pd.DataFrame(o); d['emax_bound']=min(U,1+U/2)/np.sqrt(2*np.pi); d.to_csv(R+'refine.csv',index=False); print(d.round(4).to_string())
o=[]                                                              # U5 U4 across ranges
for l in (.25,.5,1,1.5,2,3,4):
    for kind in ('smooth','binary'):
        m=161; u=np.linspace(0,l,m); C=ph(u); C=sg(C) if kind=='binary' else C; Z=draw(chol(C),60000); r1=np.diag(C,1);r2=np.diag(C,2); q=(r1[:-1]+r1[1:]-1-r2)/(2*np.sqrt((1-r1[:-1])*(1-r1[1:])))
        o.append(dict(l=l,kind=kind,emax=Z.max(0).mean(),bound=min(l,1+l/2)/np.sqrt(2*np.pi),peaks=peaks(Z).mean(),peak_rate=l*5**.5/(2*np.pi),peak_formula=(.25-np.arcsin(q)/(2*np.pi)).sum()))
d=pd.DataFrame(o); d.to_csv(R+'luck.csv',index=False); print(d.round(4).to_string())
o=[]                                                              # U8 power map, 48 points
for kind in ('smooth','binary'):
    m=48; u=np.linspace(0,U,m); S=ph(u); C=sg(S) if kind=='binary' else S; r=np.diag(C,1); c=solve(lambda c:p_hw(c,r) if kind=='smooth' else p_rough(c,1-r)); cb=norm.isf(.05/m); Z=draw(chol(C),40000)
    for i in np.linspace(0,m-1,9).round().astype(int):
        for dl in np.arange(1.5,5.01,.5):
            Y=Z+(dl*C[i])[:,None].astype(np.float32); M=Y.max(0); o.append(dict(kind=kind,h=5*np.exp(2*u[i]),delta=dl,geo=(M>c).mean(),bonf=(M>cb).mean(),dsr=(M>dsr_hurdle(Y.std(0,ddof=1),m)).mean(),one=norm.sf(1.6449-dl)))
d=pd.DataFrame(o); d['g_b']=d.geo-d.bonf; d['g_d']=d.geo-d.dsr; d.to_csv(R+'map.csv',index=False); print(d.groupby(['kind','delta'])[['geo','bonf','dsr','g_b','g_d']].agg(['min','max']).round(3).to_string())
# U3 chi-bar: k uncorrelated strategies, non-negative weights; max = norm of positive part
from scipy.stats import chi2; from math import comb
o=[]
for k in (2,3,5,10,20):
    f=lambda c:sum(comb(k,j)*.5**k*chi2.sf(c*c,j) for j in range(1,k+1)); c=solve(f); x=np.maximum(rng.standard_normal((1000000//(1+k//10),k)),0); q=np.sqrt((x**2).sum(1)); o.append(dict(k=k,c=c,size=(q>c).mean(),free=np.sqrt(chi2.isf(.05,k)),p3=f(3)/norm.sf(3)))
d=pd.DataFrame(o); d.to_csv(R+'chibar.csv',index=False); print(d.round(4).to_string())
