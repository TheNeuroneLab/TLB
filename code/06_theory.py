"""Gaussian-limit checks. argv: part (tail|sizing|design|ledger)"""
import sys,os; os.environ['VECLIB_MAXIMUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['NUMBA_NUM_THREADS']='2'
import numpy as np,pandas as pd; from geometry import *
rng=np.random.default_rng(11); pd.set_option('display.width',220); part=sys.argv[1]
def root(C): w,v=np.linalg.eigh(C); return (v*np.sqrt(np.clip(w,0,None))).astype(np.float32)
def maxes(C,n,mean=0,ch=100000):
    R=root(C); return np.concatenate([(rng.standard_normal((ch,len(C)),dtype=np.float32)@R.T+mean).max(1) for _ in range(n//ch)])
D=lambda u: np.abs(u[:,None]-u[None])
K={'smooth':lambda d:1/np.cosh(d),'binary':lambda d:2/np.pi*np.arcsin(1/np.cosh(d)),'nested':lambda d:np.exp(-d)}
if part=='tail':
    o=[]
    for k in K:
        for L in (.5,1.,2.,3.):
            for m in (9,33,129):
                u=np.linspace(0,L,m); M=maxes(K[k](D(u)),2000000 if m<100 else 1000000); r=K[k](np.diff(u))
                for c in (1.645,2,2.5,3,3.5,4):
                    e=(M>c).mean(); g=p_length(c,L) if k=='smooth' else p_rough(c,1-r)
                    o.append(dict(kind=k,L=L,m=m,c=c,exact=e,se=np.sqrt(e/len(M)),price=g,ratio=g/e,hw_ratio=p_hw(c,r)/e,bonf_ratio=m*norm.sf(c)/e))
    d=pd.DataFrame(o); d.to_csv('../results/tail.csv',index=False); print(d[d.m==129].pivot_table(index=['kind','L'],columns='c',values='ratio').round(3)); print(d.groupby(['kind','c'])[['ratio','hw_ratio','bonf_ratio']].agg(['min','max']).round(2))
if part=='sizing':
    x=np.linspace(-9,9,400001); w=norm.pdf(x); I=lambda f:np.trapezoid(f*w,x)
    fs={'proportional':(x,1+0*x),'cap 2 s.d.':(np.clip(x,-2,2),(abs(x)<2)*1.),'cap 1 s.d.':(np.clip(x,-1,1),(abs(x)<1)*1.),'cap 0.5 s.d.':(np.clip(x,-.5,.5),(abs(x)<.5)*1.),'tanh(2x)':(np.tanh(2*x),2/np.cosh(2*x)**2),'cubic':(x**3,3*x**2),'binary':(np.sign(x),None)}
    H,wg=np.polynomial.hermite_e.hermegauss(8); u=np.linspace(0,.5*np.log(50),65); rho=1/np.cosh(D(u)); o=[]
    from numpy.polynomial.hermite_e import hermeval; from math import lgamma
    for k,(f,df) in fs.items():
        # Hermite expansion of the correlation map; recursion with normalised polynomials
        n=400; h0=np.ones_like(x);h1=x.copy(); b=[I(f*h0),I(f*h1)]
        for j in range(2,n): h0,h1=h1,(x*h1-np.sqrt(j-1)*h0)/np.sqrt(j); b.append(I(f*h1))
        b2=np.array(b)**2; tot=I(f*f); C=sum(b2[j]*rho**j for j in range(n))/tot; np.fill_diagonal(C,1)
        if k=='binary': C=2/np.pi*np.arcsin(rho)
        M=maxes(C,1000000); fac=np.sqrt(I(df**2)/tot) if df is not None else np.inf; r=C[np.arange(64),np.arange(1,65)]
        L=u[-1]*fac; c=solve(lambda c:p_length(c,L) if np.isfinite(L) else p_rough(c,1-r))
        o.append(dict(rule=k,factor=fac,length=L,hurdle=c,q95=np.quantile(M,.95),q99=np.quantile(M,.99),size=(M>c).mean(),P3=(M>3).mean(),Neq3=(p_length(3,L) if np.isfinite(L) else p_rough(3,1-r))/norm.sf(3)))
    d=pd.DataFrame(o); d.to_csv('../results/sizing.csv',index=False); print(d.round(4).to_string())
if part=='design':
    o=[]; n=40000; z=None
    for kind in ('smooth','binary'):
        g=np.linspace(-3,3,241); R=root(K[kind](D(g))); E=rng.standard_normal((n,241),dtype=np.float32)@R.T; e0=rng.standard_normal(n)
        kap=1 if kind=='smooth' else np.sqrt(2/np.pi)
        for delta in (3.,4.):
            for tau in (.25,.5,1.):
                Z=E+kap*delta/np.cosh(g[None]-tau*e0[:,None])
                for hw in np.arange(0,2.41,.1):
                    s=np.abs(g)<=hw+1e-9; u=g[s]; a=1-K[kind](np.diff(u)); L=u[-1]-u[0] if len(u)>1 else 0
                    c=norm.isf(.05) if len(u)==1 else solve(lambda c:p_length(c,L) if kind=='smooth' else p_rough(c,a))
                    o.append(dict(test='range',kind=kind,delta=delta,tau=tau,half=hw,c=c,power=(Z[:,s].max(1)>c).mean(),cb=norm.isf(.05/len(u)),power_bonf=(Z[:,s].max(1)>norm.isf(.05/len(u))).mean()))
        Z=E+kap*4/np.cosh(g[None]-np.clip(e0*.5,-1,1)[:,None])     # density at fixed range [-1,1]
        for step in (80,40,20,10,5,2,1):
            u=np.arange(80-0,161,step); a=1-K[kind](np.diff(g[u])); c=solve(lambda c:p_length(c,2.) if kind=='smooth' else p_rough(c,a)); cb=norm.isf(.05/len(u)); M=Z[:,u].max(1)
            o.append(dict(test='density',kind=kind,delta=4,tau=.5,half=1,m=len(u),c=c,cb=cb,power=(M>c).mean(),power_bonf=(M>cb).mean()))
    d=pd.DataFrame(o); d.to_csv('../results/design.csv',index=False); r=d[d.test=='range']; print(r.loc[r.groupby(['kind','delta','tau']).power.idxmax()].round(3).to_string()); print(d[d.test=='density'].round(3).to_string())
if part=='ledger':
    import numba as nb; from kernels import sweep,grid,gen
    fam=[0,1,2]; P=[grid(f,40) for f in fam]
    @nb.njit(parallel=True)
    def run(B,T,A,rho,p0,p1,p2):
        o=np.empty((B,A,3))
        for b in nb.prange(B):
            np.random.seed(77+b); e=np.random.standard_normal(T+1000)
            for a in range(A):
                r=np.sqrt(rho)*e+np.sqrt(1-rho)*np.random.standard_normal(T+1000)
                o[b,a,0]=sweep(r,1000,0,p0,p0,np.empty((1,1)),False)[0].max(); o[b,a,1]=sweep(r,1000,1,p1,p1,np.empty((1,1)),False)[0].max(); o[b,a,2]=sweep(r,1000,2,p2,p2,np.empty((1,1)),False)[0].max()
        return o
    r0=1/np.cosh(np.diff(np.arctanh(P[0]))); r1=2/np.pi*np.arcsin(r0); r2=np.sqrt(P[2][:-1]/P[2][1:])
    pr=[lambda c:p_hw(c,r0),lambda c:p_rough(c,1-r1),lambda c:p_rough(c,1-r2)]; o=[]
    X=run(3000,2500,10,.3,*P)
    for A in (1,3,10):
        for S in ([0],[1],[0,1],[0,1,2]):
            c=solve(lambda c:A*sum(pr[i](c) for i in S)); n=A*sum(len(P[i]) for i in S); M=X[:,:A][:,:,S].max((1,2)); cb=norm.isf(.05/n); o.append(dict(assets=A,families=len(S),which=str(S),trials=n,c=c,size=(M>c).mean(),c_bonf=cb,size_bonf=(M>cb).mean()))
    d=pd.DataFrame(o); d.to_csv('../results/ledger.csv',index=False); print(d.round(3).to_string())
