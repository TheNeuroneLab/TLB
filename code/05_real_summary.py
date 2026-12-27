import pandas as pd,numpy as np,glob; from scipy.stats import spearmanr
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
r=pd.concat([pd.read_parquet(f) for f in glob.glob('../results/real_*.parquet')]); fn={0:'EWMA proportional',1:'EWMA binary',2:'Lookback proportional'}; r['fam']=r.fam.map(fn)
r['agree']=(r.p_geo<.05)==(r.p_rand<.05)
print('H2 length'); print(r.groupby('fam')[['len_prior','len_real','len_flip','rough_prior','rough_real','alpha','cross_flip']].median().round(3)); print('zero crossings per radian*pi',(r[r.fam==fn[0]].cross_flip.mean()*np.pi).round(3))
print('H7'); s=r.groupby(['fam','uni'])[['size05','size01','size_bonf','size_dsr']].mean().round(4); s.to_csv('../results/real_size.csv'); print(s)
print('H8')
for f,g in r.groupby('fam'):
    q=g[(g.p_rand<.5)]; e=np.log10(q.p_geo/q.p_rand); print(f,'rank corr',round(spearmanr(g.p_geo,g.p_rand)[0],4),'median ratio',round(10**e.median(),3),'IQR',np.round(10**e.quantile([.25,.75]).values,3),'same 5% decision',round(g.agree.mean(),4),'prior-geometry agree',round(((g.p_prior<.05)==(g.p_rand<.05)).mean(),4),'bonf agree',round(((g.p_bonf<.05)==(g.p_rand<.05)).mean(),4),'dsr',round((g.dsr_rej==(g.p_rand<.05)).mean(),4))
print('H9'); o=[]
rng=np.random.default_rng(0)
def ci(g):
    g=g.dropna(subset=['z_next'])
    if len(g)<5: return (np.nan,)*3
    c=[x.z_next.values for _,x in g.groupby('start')]; s=np.array([v.sum() for v in c]);n=np.array([len(v) for v in c]); i=rng.integers(0,len(c),(2000,len(c))); b=s[i].sum(1)/n[i].sum(1); return s.sum()/n.sum(),*np.quantile(b,[.025,.975])
for scope,g0 in [('all',r)]+list(r.groupby('uni')):
  for f,g in g0.groupby('fam'):
    a=g.p_geo<.05;b=g.p_bonf<.05;ds=g.dsr_rej; x=a&~b; y=a&~ds
    m=ci(g[x]);n=ci(g[~a]);k=ci(g[b]); ma=ci(g[a])
    o.append(dict(scope=scope,fam=f,tests=len(g),rand=(g.p_rand<.05).sum(),geo=a.sum(),bonf=b.sum(),dsr=ds.sum(),extra_vs_bonf=x.sum(),z_all=ma[0],z_extra=m[0],lo=m[1],hi=m[2],z_none=n[0],nlo=n[1],nhi=n[2],z_bonf=k[0]))
o=pd.DataFrame(o); o.to_csv('../results/discoveries.csv',index=False); print(o.round(2).to_string())
