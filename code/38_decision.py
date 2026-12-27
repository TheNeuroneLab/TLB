"""V9: allocate to the tuned rule if it passes, otherwise keep an alternative with Sharpe ratio S0. Range and hurdle chosen before the data. argv: kind"""
import os,sys; os.environ['VECLIB_MAXIMUM_THREADS']='2'
from geometry import *; import pandas as pd; kind=sys.argv[1]; rng=np.random.default_rng(4); g=np.linspace(-2.4,2.4,193); st=g[1]-g[0]; D=np.abs(g[:,None]-g)
K=(lambda d:1/np.cosh(d)) if kind=='smooth' else (lambda d:2/np.pi*np.arcsin(np.clip(1/np.cosh(d),0,1))); C=K(D); np.fill_diagonal(C,1); w_,v=np.linalg.eigh(C); R=(v*np.sqrt(np.clip(w_,0,None))).astype(np.float32); kap=1 if kind=='smooth' else np.sqrt(2/np.pi)
N=60000; E=rng.standard_normal((N,193),dtype=np.float32)@R.T; e0=rng.standard_normal(N); H=np.arange(1.,4.51,.02); o=[]
for S,Y,pi,S0,tau in ((1.,10,.3,.3,.5),(1.,10,.1,.3,.5),(1.,10,.5,.3,.5),(1.5,10,.3,.3,.5),(1.,20,.3,.3,.5),(1.,10,.3,.3,1.)):
    dl=S*np.sqrt(Y); f=kap/np.cosh(g[None]-tau*e0[:,None]); mu=(dl*f).astype(np.float32); Z=E+mu
    for hw in np.arange(0,2.41,.1):
        i0=96-int(round(hw/st)); i1=96+int(round(hw/st)); s=slice(i0,i1+1); n=i1-i0+1; q=Z[:,s]; j=q.argmax(1); M=q[np.arange(N),j]; t=S*f[np.arange(N),i0+j]; M0=E[:,s].max(1)
        val=lambda c: pi*((t-S0)*(M>c)).mean()-(1-pi)*S0*(M0>c).mean()
        a=1-K(st); pr=(lambda c:p_length(c,(n-1)*st)) if kind=='smooth' else (lambda c:p_rough(c,np.full(n-1,a)) if n>1 else norm.sf(c)); cg=solve(pr)
        h1,h2=40*np.exp(-2*hw),40*np.exp(2*hw); days=max(1,int(round(h2)-round(h1)+1)); cb=norm.isf(.05/days)
        V=np.array([val(c) for c in H[::3]]); k=V.argmax(); cs=H[::3][k]
        o.append(dict(kind=kind,S=S,Y=Y,pi=pi,S0=S0,tau=tau,half=hw,c5=cg,v_geo=val(cg),c_opt=cs,v_opt=V[k],level=float(pr(cs)),cb=cb,days=days,v_bonf=val(cb),v_none=val(1.645),clair=pi*(kap*S-S0),false_geo=(M0>cg).mean(),false_none=(M0>1.645).mean(),hit=(M>cg).mean(),hit_b=(M>cb).mean()))
d=pd.DataFrame(o); d.to_csv(f'../results/r4_decision_{kind}.csv',index=False)
for k,x in d.groupby(['S','Y','pi','S0','tau'],sort=False):
    a=x.loc[x.v_opt.idxmax()];b=x.loc[x.v_geo.idxmax()];c=x.loc[x.v_bonf.idxmax()];z=x.iloc[0]; print(kind,k,'clairvoyant %.4f | optimum half %.1f c %.2f level %.3f v %.4f | geo5%% half %.1f v %.4f | bonf half %.1f v %.4f; at geo range bonf %.4f naive %.4f | no tuning %.4f'%(a.clair,a.half,a.c_opt,a.level,a.v_opt,b.half,b.v_geo,c.half,c.v_bonf,b.v_bonf,b.v_none,z.v_geo))
