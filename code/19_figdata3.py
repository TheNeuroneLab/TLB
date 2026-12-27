"""Data for the figures added in stage 3: bias curve, schematic curves, trials against the hurdle, and a check of the delay law."""
from kernels import *; from geometry import *; import pandas as pd
o=[]
for f,n in ((0,'prop'),(2,'look'),(1,'bin')):
    p=grid(f,11); Z,_,_=mc(2500,1200,f,p,p,60000,4242,0); h=np.log(.5)/np.log(p) if f<2 else p
    pr=np.sinh(np.arctanh(p))/50 if f==0 else ((p-1)/(2*np.sqrt(2500*p)) if f==2 else 0*p)
    o+= [dict(rule=n,h=a,sim=b,se=c,formula=-d) for a,b,c,d in zip(h,Z.mean(0),Z.std(0)/60000**.5,pr)]
d=pd.DataFrame(o); d['err']=d.sim-d.formula; d.to_csv('../results/fig_bias.csv',index=False); print(d.round(4).to_string())
# delay law: corr(s_{t-d}, s_{t-d'}) = 2^{-|d-d'|/h}
rng=np.random.default_rng(1); r=rng.standard_normal(4000000); from scipy.signal import lfilter
s=lfilter([1.],[1.,-.5**(1/20)],r); print('delay',[(k,round(np.corrcoef(s[k:],s[:-k])[0,1],3),round(.5**(k/20),3)) for k in (2,10,40)])
from math import erfc
c=np.linspace(1.5,4.5,31); L=.5*np.log(50); t=pd.DataFrame({'c':c,'prop':[p_length(x,L)/norm.sf(x) for x in c],'bin':2+c**2*2/np.pi*L,'look':2+c**2*L}); t.to_csv('../results/fig_trials.csv',index=False); print(t.iloc[[0,5,15,25,30]].round(1))
