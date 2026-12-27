"""T8: second implementation from the paper's text only (scipy/pandas, no import from geometry.py or kernels.py)."""
import numpy as np,pandas as pd; from scipy.signal import lfilter; from scipy.stats import norm,multivariate_normal as mvn; from scipy.optimize import bisect
def zcurve(ret,burn,H,binary):
    Y=[]
    for h in H:
        l=2**(-1/h); s=lfilter([0,1.],[1.,-l],ret); p=np.where(s>0,1.,-1.) if binary else s; Y.append((p*ret)[burn:])
    Y=np.array(Y); G=Y@Y.T; n=np.sqrt(np.diag(G)); return Y.sum(1)/n,np.diag(G/np.outer(n,n),1)
def smooth_price(c,rho): return norm.sf(c)+sum(norm.cdf(c)-mvn.cdf([c,c],cov=[[1,r],[r,1]]) for r in rho)
def nu(x): return 1. if x<1e-5 else (2/x)*(norm.cdf(x/2)-.5)/((x/2)*norm.cdf(x/2)+norm.pdf(x/2))
def rough_price(c,rho):
    a=np.maximum(1-np.asarray(rho),0.);   # rounding can make a tie's correlation exceed one
    m=len(a); b=a.mean(); P=[norm.cdf(c*np.sqrt(k*b/2)) for k in range(m+1)]; q=[1.]
    for n in range(1,m+1): q.append(sum(P[k]*q[n-k] for k in range(1,n+1))/n)
    return norm.sf(c)*(sum(q[i]*q[m-i] for i in range(m+1))+c*c*(sum(x*nu(c*np.sqrt(2*x)) for x in a)-m*b*nu(c*np.sqrt(2*b))))
d=pd.read_parquet('../data/industry.parquet'); ref=pd.read_parquet('../results/real_industry.parquet'); rng=np.random.default_rng(777); H=None; E=[]
u=np.linspace(np.arctanh(2**(-1/5)),np.arctanh(2**(-1/125)),48); H=np.log(2)/-np.log(np.tanh(u))
for s in d.columns[::5]:
    x=d[s].dropna()['1963-07-01':]; sd=np.sqrt((x**2).ewm(halflife=60,min_periods=60).mean().shift(1)); z=(x/sd).iloc[60:].clip(-10,10).values
    for w in (2,8):
        g=z[w*1260:625+(w+1)*1260]
        for f in (0,1):
            Z,r=zcurve(g,625,H,f==1); t=ref[(ref.series==s)&(ref.win==w)&(ref.fam==f)]
            if len(t)==0: continue
            t=t.iloc[0]; c=max(Z.max(),.3); p=(rough_price if f else smooth_price)(c,r)
            pr=(1+sum(zcurve(g*rng.choice([-1,1],len(g)),625,H,f==1)[0].max()>=Z.max() for _ in range(400)))/401
            E.append((f,int((1-r<1e-12).sum()),abs(Z.max()-t.zmax),abs(min(1,p)-t.p_geo),pr-t.p_rand,np.sqrt(pr*(1-pr)/400+t.p_rand*(1-t.p_rand)/1000+1e-6)))
E=pd.DataFrame(E,columns=['fam','ties','dZ','dp_geo','dp_rand','se']); print('sweeps with identical neighbours',(E.ties>0).sum(),'worst dp there',E[E.ties>0].dp_geo.max(),'elsewhere',E[E.ties==0].dp_geo.max()); print(len(E),'sweeps; max |dZ|',E.dZ.max(),'max |dp_geo|',E.dp_geo.max(),'randomisation: mean z',(E.dp_rand/E.se).mean().round(2),'sd z',(E.dp_rand/E.se).std().round(2))
