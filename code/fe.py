"""Within-cell comparison (market x calendar window fixed effects) with a wild cluster bootstrap by calendar period (Webb weights, null imposed)."""
import numpy as np,pandas as pd
WB=np.array([-1.5,-1,-.5,.5,1,1.5])**1.; WEBB=np.sign(WB)*np.sqrt(np.abs(WB))
def within(X,g): s=pd.DataFrame(X).groupby(g).transform('mean').values; return X-s
def fit(g,y,sig,extra,cell,clus,B=9999,seed=0,ci=True):
    """y ~ extra + strong + cell effects; returns effect of 'extra' against non-significant, t, wild p, wild CI, cells/clusters that identify it"""
    d=g.dropna(subset=[y]); Y=d[y].values.astype(float); c=pd.factorize(d[cell])[0] if isinstance(cell,str) else pd.factorize(pd.MultiIndex.from_frame(d[cell]))[0]; k=pd.factorize(d[clus])[0]
    e=d[extra].values.astype(float); s=(d[sig].values&~d[extra].values).astype(float); X=within(np.c_[e,s],c) if s.any() else within(e[:,None],c); Yd=within(Y[:,None],c)[:,0]
    G=k.max()+1; XX=np.linalg.inv(X.T@X); b=XX@(X.T@Yd); N=len(Yd)
    # effect of 'extra' after partialling out 'strong'
    x=X[:,0]-(X[:,1:]@np.linalg.lstsq(X[:,1:],X[:,0],rcond=None)[0] if X.shape[1]>1 else 0); sxx=x@x; bh=x@Yd/sxx
    Z=X[:,1:]; H=(np.linalg.inv(Z.T@Z)@Z.T) if X.shape[1]>1 else None; res=lambda v: v-(Z@(H@v) if H is not None else 0)
    def tstat(yy,b0):                                        # yy (N,R)
        yy=yy-(Z@(H@yy) if H is not None else 0); b=x@yy/sxx; u=yy-x[:,None]*b; S=np.zeros((G,yy.shape[1])); np.add.at(S,k,x[:,None]*u); se=np.sqrt((S**2).sum(0))/sxx*np.sqrt(G/(G-1)); return (b-b0)/se,b,se
    t0,_,se=tstat(Yd[:,None],0.); rng=np.random.default_rng(seed); W=WEBB[rng.integers(0,6,(G,B))]
    # everything is linear in cluster sums: score of each cluster under restricted residuals
    def pval(b0):
        ur=res(Yd-x*b0); ur=within(ur[:,None],c)[:,0]
        A=np.zeros(G); np.add.at(A,k,x*ur)                         # x'u_r by cluster
        xx=np.zeros(G); np.add.at(xx,k,x*x)
        if H is not None:
            zx=np.zeros((G,Z.shape[1])); np.add.at(zx,k,x[:,None]*Z); zu=np.zeros((G,Z.shape[1])); np.add.at(zu,k,Z*ur[:,None]); zz=np.linalg.inv(Z.T@Z)
        bb=(A@W)/sxx; Sg=A[:,None]*W-xx[:,None]*bb
        if H is not None: gam=zz@(zu.T@W); Sg=Sg-zx@gam            # gamma re-estimated in each draw
        se_=np.sqrt((Sg**2).sum(0))/sxx*np.sqrt(G/(G-1)); t=bb/se_; tt=(bh-b0)/se[0]; return (np.abs(t)>=abs(tt)-1e-12).mean()
    p=pval(0.); lo=hi=np.nan
    if ci:
        def edge(d):
            a,b_=bh,bh+d*8*se[0]
            if pval(b_)>.05: return b_
            for _ in range(22):
                m=(a+b_)/2
                if pval(m)>.05: a=m
                else: b_=m
            return a
        lo,hi=edge(-1),edge(1)
    both=pd.Series(e).groupby(c).agg(['sum','size']); idc=((both['sum']>0)&(both['sum']<both['size'])).sum(); idk=len(set(k[np.isin(c,both.index[(both['sum']>0)&(both['sum']<both['size'])])]))
    return dict(n=N,extra=int(e.sum()),effect=bh,t=t0[0],p=p,lo=lo,hi=hi,cells=int(idc),clusters=int(idk),G=G)
