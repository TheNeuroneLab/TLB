"""Price list (closed form) and independent numerical checks of each proposition."""
import numpy as np,pandas as pd; from geometry import *; from scipy.stats import multivariate_normal as mvn
rng=np.random.default_rng(5); o=[]
ell=lambda h1,h2:.5*np.log(np.tanh(np.log(2)/2/h1)/np.tanh(np.log(2)/2/h2))
def add(n,rng_,kind,A,pts):
    t=(lambda c:p_length(c,A)/norm.sf(c)) if kind=='length' else (lambda c:2+c*c*A)
    f=lambda c:norm.sf(c)*t(c); o.append(dict(rule=n,range=rng_,kind=kind,measure=A,trials2=t(2),trials3=t(3),trials4=t(4),h05=solve(f),h01=solve(f,.01),points=pts,bonf05=norm.isf(.05/pts)))
for a,b,l in ((5,21,'week-month'),(5,250,'week-year'),(21,250,'month-year'),(1,1000,'day-4 years')):
    add('EWMA proportional',l,'length',ell(a,b),b-a+1); add('EWMA binary',l,'rough',2/np.pi*ell(a,b),b-a+1); add('Lookback proportional',l,'rough',.5*np.log(b/a),b-a+1)
add('Entry threshold','0-1.5 s.d.','rough',.5*np.log(.5/norm.sf(1.5)),151); add('Entry threshold','0-2 s.d.','rough',.5*np.log(.5/norm.sf(2)),201)
d=pd.DataFrame(o); d.to_csv('../results/pricelist.csv',index=False); print(d.round(3).to_string())
# checks
l=np.array([.7,.9,.97]);k=np.arange(20000); w=l[:,None]**k; G=w@w.T; C=G/np.sqrt(np.outer(np.diag(G),np.diag(G))); u=np.arctanh(l); print('sech err',abs(C-1/np.cosh(u[:,None]-u)).max())
for c,r in ((2.,.9),(3.,.99),(1.,.3)):
    e=norm.sf(c)-mvn.cdf([-c,-c],cov=[[1,r],[r,1]]); print('pair crossing',e,2*owens_t(c,np.sqrt((1-r)/(1+r))),'<=',np.arccos(r)/(2*np.pi)*np.exp(-c*c/2))
for c,a,m in ((3.,.05,20),(2.5,.3,8)):     # E exp(max S) by simulation vs sum q q
    S=np.cumsum(rng.standard_normal((2000000,m))*np.sqrt(2*c*c*a)-c*c*a,1); v=np.exp(np.maximum(S.max(1),0)); 
    # tilted estimate: average over i of ladder events is what the formula computes; direct mean is heavy tailed, so also check q
    q=[1.]+[(S[:,:j]<=0).all(1).mean() for j in range(1,m+1)]; T=np.cumsum(rng.standard_normal((2000000,m))*np.sqrt(2*c*c*a)+c*c*a,1); t=np.exp(np.maximum(T.max(1),0)-T[:,-1])   # E e^M = E_+ e^{M-S_m}
    print('tilted',t.mean(),'+-',t.std()/1414,'walk',sum(q[i]*q[m-i] for i in range(m+1)),trials_rough(c,np.full(m,a)),'direct',v.mean(),'+-',v.std()/1414)
print('continuum',[(round(trials_rough(3.,np.full(m,1.2/m)),3)) for m in (50,200,800,2000)],'->',2+9*1.2)
x=rng.standard_normal((4000000,2)); r=.8; y=r*x[:,0]+np.sqrt(1-r*r)*x[:,1]; print('arcsine',(np.sign(x[:,0])*np.sign(y)).mean(),2/np.pi*np.arcsin(r))
c=np.clip(x[:,0],-1,1);e=np.clip(y,-1,1); print('capped corr<=rho',(c*e).mean()/(c*c).mean(),'<=',r)
