"""V5, V7b: directional rules and binary crossovers/lookbacks; size with prices known before the data."""
import os; os.environ['NUMBA_NUM_THREADS']='3'; os.environ['VECLIB_MAXIMUM_THREADS']='2'
from kernels3 import *; from screen import *; import pandas as pd,time
rng=np.random.default_rng(3)
# sanity: skip=0 kernels equal the old ones
r=rng.standard_normal(3000); p=grid(0,20)
assert np.allclose(sweep3(r,1000,0,0,p,p,0)[0],sweep(r,1000,0,p,p,np.empty((1,1)),False)[0]); assert np.allclose(sweep3(r,1000,1,1,grid(3,20),grid(3,20),0)[0],sweep(r,1000,3,grid(3,20),grid(3,20),np.empty((1,1)),False)[0])
hh=np.array([[10.,60.]]); W=weights(3,hh[:,0],hh[:,1],400); assert abs(weights(0,p[:1],p[:1]).shape[0]-1)==0; c=np.r_[0,np.cumsum(r)]; t=2000; lhs=c[t+1-10:t+1].mean()-c[t+1-60:t+1].mean(); assert abs(lhs-(W[0]*r[t-1::-1][:400]).sum())<1e-9
def truth(C,n=400000):
    w,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w,0,None))).astype(np.float32); return np.concatenate([(rng.standard_normal((50000,len(C)),dtype=np.float32)@R.T).max(1) for _ in range(n//50000)])
o=[]
def row(name,m,h,h1,C,Z,meta):
    M=truth(C); r=dict(rule=name,points=m,hurdle=h,q95=np.quantile(M,.95),limit_size=(M>h).mean(),h01=h1,bonf=norm.isf(.05/m),**{k:v for k,v in meta.items() if k[0]!='_'})
    for (T,d),z in Z.items(): r[f'size_{T}_{d}']=(z.max(1)>h).mean(); r[f'cor_{T}_{d}']=((z-meta.get('_b',0)/np.sqrt(T)).max(1)>h).mean(); r[f'bonf_{T}_{d}']=(z.max(1)>norm.isf(.05/m)).mean()
    o.append(r); print({k:(round(float(v),4) if not isinstance(v,str) else v) for k,v in r.items()},flush=True)
TD=[(2500,0),(2500,2),(5000,0),(5000,2)]
arc=lambda C:2/np.pi*np.arcsin(C)
import sys
part=sys.argv[1]
if part=='dir':
    from math import pi
    for m in (48,):
        p=grid(0,m); R=sigcor(weights(0,p,p)); phi=lambda C:(np.sqrt(np.clip(1-C*C,0,None))+C*(np.pi/2+np.arcsin(C)))/pi      # E max(X,0)max(Y,0)=phi/2 ; variance 1/2
        for nm,rule,C,kind in (('centred proportional',0,R,'s'),('one plus X',4,(1+R)/2,'s'),('long only',2,phi(R),'s'),('binary',1,arc(R),'r'),('long flat',3,.5+arc(R)/2,'r')):
            r1=np.diag(C,1); f=(lambda c:p_hw(c,r1)) if kind=='s' else (lambda c:p_rough(c,1-r1)); h=solve(f);h1=solve(f,.01)
            Z={(T,d):mc3(T,1250,0,rule,p,p,0,8000,17,d) for T,d in TD}; row(nm,m,h,h1,C,Z,dict(measure=np.arccos(r1).sum() if kind=='s' else (1-r1).sum(),trials3=f(3.)/norm.sf(3),_b=bias3(rule,p)))
    pd.DataFrame(o).to_csv('../results/r4_directional.csv',index=False)
if part=='look':
    for m in (10,40,160):                                                  # binary lookback
        L=grid(3,m); C=arc(sigcor(weights(1,L,L,300))); np.fill_diagonal(C,1); t=time.perf_counter(); S=screen1(C); h=solve(S);h1=solve(S,.01); t=time.perf_counter()-t
        row('binary lookback',len(L),h,h1,C,{(T,d):mc3(T,300,1,1,L,L,0,10000,19,d) for T,d in TD},dict(trials3=S(3.)/norm.sf(3),sec=t))
    pd.DataFrame(o).to_csv('../results/r4_popular_look.csv',index=False)
if part=='pop':
    for sig,nm,(f0,f1,s0,s1) in [((2,'EWMA crossover',(2,20,30,250)),(3,'price crossover',(5,50,60,250)))[int(sys.argv[2])]]:
        for n in (4,8,16):
            F=np.exp(np.linspace(np.log(f0),np.log(f1),n));Sl=np.exp(np.linspace(np.log(s0),np.log(s1),n))
            if sig==2: F,Sl=.5**(1/F),.5**(1/Sl)
            else: F,Sl=np.round(F),np.round(Sl)
            A,B=[x.ravel() for x in np.meshgrid(F,Sl,indexing='ij')]; R=sigcor(weights(sig,A,B)); C=arc(R); np.fill_diagonal(C,1); t=time.perf_counter(); S=screenC(C); h=solve(S);h1=solve(S,.01); t=time.perf_counter()-t
            row(nm,n*n,h,h1,C,{(T,d):mc3(T,1250,sig,1,A,B,0,10000,23,d) for T,d in TD},dict(trials3=S(3.)/norm.sf(3),sec=t))
    pd.DataFrame(o).to_csv(f'../results/r4_popular_{sys.argv[2]}.csv',index=False)
