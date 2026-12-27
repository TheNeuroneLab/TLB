"""T3: other searches, priced blindly by the procedure. Null: the sign of a whole day's cross-section is redrawn."""
import sys,os; os.environ['NUMBA_NUM_THREADS']='4'
import numpy as np,numba as nb,pandas as pd; from geometry import *
kind=int(sys.argv[1]); NM=['Cross-sectional horizon','Portfolio breadth','Signal delay','Smoothing of an outside signal'][kind]
@nb.njit(fastmath=True)
def run(z,burn,kind,par,ext):
    T,n=z.shape;m=len(par);s=np.zeros((m,n));a=np.zeros(m);q=np.zeros(m);c1=np.zeros(m);c2=np.zeros(m);y=np.zeros(m);D=int(par[-1])+1 if kind==2 else 1;buf=np.zeros((D,n));f=np.zeros(n);e=np.zeros(m)
    lam=.5**(1/60.) if kind==1 else .5**(1/20.)
    for t in range(T):
        if t>=burn:
            y[:]=0
            if kind==0:
                for j in range(m):
                    mu=s[j].mean()
                    for i in range(n): y[j]+=(s[j,i]-mu)*z[t,i]
            elif kind==1:
                o=np.argsort(f); u=0.
                for k in range(1,m+1): u+=z[t,o[n-k]]-z[t,o[k-1]]; y[k-1]=u/k
            elif kind==2:
                for j in range(m):
                    b=buf[(t-1-int(par[j]))%D]; mu=b.mean()
                    for i in range(n): y[j]+=(b[i]-mu)*z[t,i]
            else:
                r=z[t].mean()
                for j in range(m): y[j]=e[j]*r
            for j in range(m): a[j]+=y[j];q[j]+=y[j]*y[j]
            for j in range(m-1): c1[j]+=y[j]*y[j+1]
            for j in range(m-2): c2[j]+=y[j]*y[j+2]
        if kind==0:
            for j in range(m):
                for i in range(n): s[j,i]=par[j]*s[j,i]+z[t,i]
        elif kind==3:
            for j in range(m): e[j]=par[j]*e[j]+ext[t]
        else:
            for i in range(n): f[i]=lam*f[i]+z[t,i]
            if kind==2: buf[t%D]=f
    r1=c1[:m-1]/np.sqrt(q[:-1]*q[1:]); r2=c2[:m-2]/np.sqrt(q[:-2]*q[2:]); return a/np.sqrt(q),np.minimum(r1,1.),np.minimum(r2,1.)
@nb.njit(parallel=True)
def null(z,burn,kind,par,B,seed):
    m=len(par);Z=np.empty((B,m));A=np.empty((B,m-1));C=np.empty((B,m-2))
    for b in nb.prange(B):
        np.random.seed(seed+b); T=len(z); x=z.copy(); ext=np.random.standard_normal(T)
        for t in range(T):
            if np.random.random()<.5: x[t]=-x[t]
        Z[b],A[b],C[b]=run(x,burn,kind,par,ext)
    return Z,A,C
d=pd.read_parquet('../data/industry.parquet')['1969-07-01':].dropna(); v=np.sqrt((d**2).ewm(halflife=60,min_periods=60).mean().shift(1)); X=(d/v).clip(-10,10).dropna(); W=1260;burn=625
ew=np.tanh(np.linspace(np.arctanh(.5**(1/5)),np.arctanh(.5**(1/125)),32)); par=[ew,np.arange(1.,25),np.arange(0.,61,2),ew][kind]
def price(M,r1,r2): return p_hw(M,r1) if np.log2((1-r2).mean()/(1-r1).mean())>1.5 else p_rough(M,1-r1)
rng=np.random.default_rng(8); o=[]
for w in range((len(X)-burn)//W):
    z=X.values[w*W:burn+(w+1)*W].copy(); B=400; Z,A,C=null(z,burn,kind,par,B,10007*w); M=np.maximum(Z.max(1),.3); p=np.array([price(M[b],A[b],C[b]) for b in range(B)]); Z0,a0,c0=run(z,burn,kind,par,rng.standard_normal(len(z)))
    m0=max(Z0.max(),.3); o.append(dict(search=NM,start=X.index[burn+w*W],size05=(p<.05).mean(),size10=(p<.10).mean(),bonf=(M>norm.isf(.05/len(par))).mean(),alpha=np.log2((1-C).mean()/(1-A).mean()),smooth_share=np.mean(np.log2((1-C).mean(1)/(1-A).mean(1))>1.5),length=np.arccos(A).sum(1).mean(),rough=(1-A).sum(1).mean(),z=Z0.max(),p_geo=price(m0,a0,c0),p_rand=(1+(Z.max(1)>=Z0.max()).sum())/(B+1),p_bonf=min(1,len(par)*norm.sf(m0))))
o=pd.DataFrame(o); o.to_csv(f'../results/search_{kind}.csv',index=False); print(NM,len(par),'windows',len(o)); print(o[['size05','size10','bonf','alpha','smooth_share','length','rough']].mean().round(3).to_dict(),'5% decisions equal',((o.p_geo<.05)==(o.p_rand<.05)).mean().round(3)); print(o[['z','p_geo','p_rand','p_bonf']].round(3).T.to_string(header=False))
