"""V1: next-window performance within market x calendar window."""
from fe import *; import glob
R='../results/hold_'; NM={0:'prop',1:'binary',2:'lookback'}
S={'French US':['industry','sizebm'],'International':['intl'],'Indices':['index'],'FX+commodities':['fx','commodity'],'Stocks':['stocks'],'All':['industry','sizebm','index','fx','commodity','crypto','intl','stocks']}; o=[]
for n,us in S.items():
    r=pd.concat([pd.read_parquet(f'{R}{u}_main.parquet') for u in us]).dropna(subset=['z0']); r['sig']=r.p_trend<.05; r['x']=r.sig&~(r.p_bonf<.05)
    r['per']=(r.start.dt.year-1966)//5; r['mk']=r.uni+np.where(r.uni=='intl',r.series.str.split(' ').str[0],'')
    for f in (0,1,2):
        g=r[r.fam==f]; raw=g.z0[g.x].mean()-g.z0[~g.sig].mean()
        if g.x.sum()<5: continue
        o.append(dict(set=n,fam=NM[f],raw=raw,**fit(g,'z0','sig','x',['mk','per'],'per')))
        a=g.assign(x=g.sig); o.append(dict(set=n,fam=NM[f]+' ALL sig',raw=g.z0[g.sig].mean()-g.z0[~g.sig].mean(),**fit(a,'z0','sig','x',['mk','per'],'per',ci=False)))
d=pd.DataFrame(o); d.to_csv('../results/r4_era.csv',index=False); print(d.round(3).to_string())
g=pd.concat([pd.read_parquet(f'{R}{u}_main.parquet') for u in ('industry','sizebm')]); g=g[g.fam==0]; g['sig']=g.p_trend<.05; g['x']=g.sig&~(g.p_bonf<.05); print(g.groupby('start').agg(n=('sig','size'),sig=('sig','sum'),x=('x','sum'),z=('z0','mean')))
