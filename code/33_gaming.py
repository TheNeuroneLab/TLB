"""V4: search the full range, report +-w around the winner. Gaussian limit on a fine grid, both prices. argv: kind"""
import os,sys; os.environ['VECLIB_MAXIMUM_THREADS']='2'
from geometry import *; import pandas as pd; kind=sys.argv[1]; rng=np.random.default_rng(8); U=.5*np.log(50); m=241; u=np.linspace(0,U,m); st=u[1]
K=(lambda d:1/np.cosh(d)) if kind=='smooth' else (lambda d:2/np.pi*np.arcsin(1/np.cosh(d))); C=K(np.abs(u[:,None]-u)); np.fill_diagonal(C,1); w_,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w_,0,None))).astype(np.float32); a=1-K(st)
pr=(lambda c,n:p_length(c,n*st)) if kind=='smooth' else (lambda c,n:p_rough(c,np.full(max(n,1),a)) if n else norm.sf(c))
N=400000; Z0=[(rng.standard_normal((50000,m),dtype=np.float32)@R.T) for _ in range(N//50000)]; ell=lambda a,b:.5*np.log(b/a); o=[]
F={'week-year':ell(5,250),'day-four years':ell(1,1000)}; hF={k:solve((lambda c:p_length(c,L)) if kind=='smooth' else (lambda c:p_rough_cont(c,2/np.pi*L))) for k,L in F.items()}
print(hF)
hon=solve(lambda c:pr(c,m-1))
J=[z.argmax(1) for z in Z0]; M=np.concatenate([z.max(1) for z in Z0]); J=np.concatenate(J)
P={}
for dl in (3.,4.):
    mu=(dl*C[60]).astype(np.float32); z=np.concatenate([(q+mu).max(1) for q in Z0[:2]]); j=np.concatenate([(q+mu).argmax(1) for q in Z0[:2]]); P[dl]=(z,j)
for w in (0,.1,.2,.35,.5,.75,1.,1.5,U):
    k=int(round(w/st)); n=np.minimum(J+k,m-1)-np.maximum(J-k,0); h=np.array([solve(lambda c:pr(c,q)) for q in range(m)]) if w==0 else h
    r=dict(kind=kind,w=w,factor=np.exp(4*w),naive=(M>h[n]).mean(),hon=(M>hon).mean())
    for k_,x in hF.items(): r['floor '+k_]=(M>np.maximum(h[n],x)).mean()
    for dl,(z,j) in P.items():
        nn=np.minimum(j+k,m-1)-np.maximum(j-k,0); r[f'pw_hon{dl:.0f}']=(z>hon).mean()
        for k_,x in hF.items(): r[f'pw_{k_}{dl:.0f}']=(z>np.maximum(h[nn],x)).mean()
    o.append(r)
d=pd.DataFrame(o); d.to_csv(f'../results/r4_gaming_{kind}.csv',index=False); print(d.round(4).to_string())
