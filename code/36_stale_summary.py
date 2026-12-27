import sys; from fe import *; import glob; pd.set_option('display.width',220)
r=pd.concat([pd.read_parquet(f) for f in glob.glob('../results/r4_stale_*.parquet')]); r['sig']=r.p<.05; r['x']=r.sig&~(r.p_bonf<.05); r['mk']=r.uni+np.where(r.uni=='intl',r.series.str.split(' ').str[0],'')
r['per']=(r.start.dt.year-1931)//5; NM={0:'prop',1:'binary',2:'lookback'}
size=r.series.where(r.uni=='sizebm','').str.extract(r'ME(\d+)')[0].fillna('0').astype(int); size[r.series.isin(['BIG LoBM','BIG HiBM'])]=10; r['big']=(r.uni=='industry')|((r.uni=='sizebm')&(size>=8)&~r.series.str.startswith('SMALL'))
G={'French US':r.uni.isin(['industry','sizebm']),'French large':r.big,'International':r.uni=='intl','ETFs':r.uni=='etf','Futures':r.uni.isin(['futures','commodity']),'Indices':r.uni=='index','All':~r.uni.isin(['etf','futures'])}; o=[]
for era in ('1963','1926'):
    for v in ('skip0','skip1','skip2','weekly'):
        for n,m in G.items():
            if era=='1926' and n not in('French US','French large'): continue
            for f in (0,1,2):
                g=r[(r.tag==f'{era} {v}')&m&(r.fam==f)]; sg=g.sig.sum(); g=g.dropna(subset=['z0'])
                if era=='1926': g=g[g.start<'1963-07-01'] if n=='zz' else g
                a=dict(era=era,v=v,set=n,fam=NM[f],sweeps=len(g),sig=int(sg),bonf=int((g.p_bonf<.05).sum()),ex=int(g.x.sum()))
                if g.x.sum()>=5: a.update({'x_'+k:w for k,w in fit(g,'z0','sig','x',['mk','per'],'per').items() if k in('effect','p','lo','hi','cells','clusters')})
                if g.sig.sum()>=5: h=fit(g.assign(x=g.sig),'z0','sig','x',['mk','per'],'per',ci=False); a.update(all_effect=h['effect'],all_p=h['p'])
                o.append(a)
d=pd.DataFrame(o); d.to_csv('../results/r4_stale.csv',index=False); print(d.round(3).to_string())
