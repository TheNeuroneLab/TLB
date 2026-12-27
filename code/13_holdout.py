"""Market study with settings. argv: universe tag M lo hi W B scale(0/1) threads"""
import sys,os; os.environ['NUMBA_NUM_THREADS']=sys.argv[9]
from kernels import *; from geometry import *; import pandas as pd; from scipy.signal import lfilter
uni,tag=sys.argv[1:3]; M,lo,hi,W,B,sc=map(int,sys.argv[3:9]); burn=5*hi
own=uni in('fx','commodity','index','crypto','stocks'); d=pd.read_parquet(f'../data/{uni}.parquet'); out=[]
def shift(f,p,T): return np.sinh(np.arctanh(p))/np.sqrt(T) if f==0 else ((p-1)/(2*np.sqrt(p*T)) if f==2 else 0*p)
for k,s in enumerate(d):
    x=d[s].dropna()
    if uni=='fx': x=x[x.abs()<.2]
    if own: keep=x!=0; x=(x-x.expanding(60).mean().shift(1).fillna(0))[keep]
    if uni in('industry','sizebm'): x=x['1963-07-01':]
    if len(x)<burn+61+W: continue
    v=np.sqrt(pd.Series(x.values**2).ewm(halflife=60,min_periods=60).mean().shift(1).values)[60:]; x=x.iloc[60:]
    z=np.clip(x.values/v,-10,10) if sc else x.values/x.std(); nW=(len(z)-burn)//W
    for f in (0,1,2):
        p=grid(f,M,lo,hi); rh=1/np.cosh(np.diff(np.arctanh(p))) if f<2 else np.sqrt(p[:-1]/p[1:])
        if f==1: rh=2/np.pi*np.arcsin(rh)
        pf=(lambda c,r:p_hw(max(c,.3),r)) if f==0 else (lambda c,r:p_rough(max(c,.3),1-r)); cg=solve(lambda c:pf(c,rh)); sh=shift(f,p,W)
        for w in range(nW):
            seg=z[w*W:burn+(w+1)*W]; Z,r1,r2=sweep(seg,burn,f,p,p,np.empty((1,1)),False); j=int(Z.argmax()); F,_=flips(seg,burn,f,p,p,B,7919*k+13*w+5); R=dict(uni=uni,series=s,fam=f,win=w,start=x.index[burn+w*W],alpha=np.log2((1-r2).mean()/(1-r1).mean()))
            for nm,sg,ad in (('trend',1,0),('trend_cor',1,1),('rev',-1,0),('rev_cor',-1,1)):
                Zs=(sg*(Z+ad*sh)).max(); Fs=(sg*(F+ad*sh)).max(1); R['size_'+nm]=(Fs>cg).mean(); R['p_'+nm]=min(1,pf(Zs,r1)); R['e_'+nm]=(1+(Fs>=Zs).sum())/(B+1)
            R['p_bonf']=min(1,len(p)*norm.sf(Z.max()))
            if w+1<nW:
                a=(w+1)*W; q=z[a:a+burn+W]; pr=int(p[j]) if f==2 else p[j]
                sig=lfilter([1.],[1.,-pr],q) if f<2 else np.convolve(q,np.ones(pr))[:len(q)]
                pos=np.r_[0,sig[:-1]]; pos=np.sign(pos) if f==1 else pos/sig.std(); y=pos*q; t=np.abs(np.diff(pos,prepend=pos[0]))/ (v[a:a+burn+W] if sc else x.std()); y=y[burn:];t=t[burn:]
                for c in (0,1,2,5,10): n=y-c*1e-4*t; R[f'z{c}']=n.sum()/np.sqrt((n**2).sum())
                R['be_bp']=1e4*y.sum()/t.sum()
            out.append(R)
r=pd.DataFrame(out); r.to_parquet(f'../results/hold_{uni}_{tag}.parquet'); g=r.groupby('fam'); a=g[[c for c in r if c.startswith('size')]].mean()
a['agree']=[((x.p_trend<.05)==(x.e_trend<.05)).mean() for _,x in g]; a['agree_revcor']=[((x.p_rev_cor<.05)==(x.e_rev_cor<.05)).mean() for _,x in g]
for c in('e_trend','p_trend','p_trend_cor','p_bonf','e_rev','p_rev_cor'): a['n_'+c]=[(x[c]<.05).sum() for _,x in g]
print(uni,tag,len(r)); print(a.round(3).to_string())
