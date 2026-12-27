"""Build every table and figure of the paper from ../results as LaTeX/TikZ, one file each in ../output."""
import pandas as pd,numpy as np,re; R='../results/'
def tab(cap,label,spec,head,rows,note,size='\\small'):
    return "\\begin{table}[htbp]\n\\centering\n\\caption{%s}\\label{%s}\n%s\n\\begin{tabular}{%s}\n\\toprule\n%s\\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\tnote{%s}\n\\end{table}\n"%(cap,label,size,spec,head,'\n'.join(rows),note)
co=lambda x,y,f='%.4g': ' '.join('(%s,%s)'%(f%a,f%b) for a,b in zip(x,y))
def fig(body,cap,label): return "\\begin{figure}[htbp]\n\\centering\n\\begin{tikzpicture}\n%s\n\\end{tikzpicture}\n\\caption{%s}\\label{%s}\n\\end{figure}\n"%(body,cap,label)
pc=lambda v:'%.1f'%(100*v); X={}
# --- price list
d=pd.read_csv(R+'pricelist.csv'); nm={'EWMA proportional':'Momentum, proportional','EWMA binary':'Momentum, binary','Lookback proportional':'Lookback, proportional','Entry threshold':'Entry threshold'}
rg={'week-month':'week to month (5--21 days)','week-year':'week to year (5--250 days)','month-year':'month to year (21--250 days)','day-4 years':'day to four years (1--1{,}000 days)','0-1.5 s.d.':'0 to 1.5 s.d.','0-2 s.d.':'0 to 2 s.d.'}
rows=[];last=None
for _,r in d[d.range!='month-year'].iterrows():
    if r.range!=last and r.rule!='Entry threshold': rows.append(('\\addlinespace\n' if last else '')+'\\multicolumn{8}{l}{\\emph{%s}}\\\\'%rg[r.range])
    if r.rule=='Entry threshold' and last not in('0-1.5 s.d.',): rows.append('\\addlinespace\n\\multicolumn{8}{l}{\\emph{Entry threshold}}\\\\')
    last=r.range; n=nm[r.rule] if r.rule!='Entry threshold' else rg[r.range]; pts=int(r.points) if r.rule!='Entry threshold' else None
    rows.append(f"{n} & {'length' if r.kind=='length' else 'roughness'} & {r.measure:.2f} & {r.trials2:.1f} & {r.trials3:.1f} & {r.h05:.2f} & {pts if pts else '--'} & {('%.2f'%r.bonf05) if pts else '--'}\\\\")
import figs4,figs5; rows+=figs4.pricerows()+figs5.pricerows()
X['TABPRICE']=tab('Prices of common sweeps, known before the backtest','tab:price','llcccccc',"& & & \\multicolumn{2}{c}{Trials at} & Hurdle & \\multicolumn{2}{c}{Counting}\\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){7-8}\nRule & Measure & Value & $c=2$ & $c=3$ & 5\\% & Trials & 5\\%",rows,'Trials: independent trials with the same chance of a lucky maximum above $c$, from \\eqref{eq:neq} or \\eqref{eq:roughcont}. Hurdles are one-sided and in units of the $t$-ratio. Counting charges one trial for every day in the range, or percentage point of weight in a blend.','\\footnotesize')
# --- example
e=pd.read_csv(R+'fig_example.csv')
X['FIGEXAMPLE']=fig("\\begin{axis}[researchaxis,width=0.8\\linewidth,height=5.6cm,xmode=log,xmin=5,xmax=125,xtick={5,10,20,40,80,125},xticklabels={5,10,20,40,80,125},xlabel={Half-life of the signal (days)},ylabel={$t$-ratio},legend pos=south east]\n\\addplot[riskblue] coordinates {%s};\n\\addplot[riskred] coordinates {%s};\n\\legend{Proportional position,Binary position}\n\\end{axis}"%(co(e.h,e['prop']),co(e.h,e['bin'])),'Momentum rules on 121 half-lives for the agriculture portfolio, net of the market, over the last 1{,}260 days.','fig:example')
# --- hurdle
h=pd.read_csv(R+'fig_hurdle.csv'); c0=pd.read_csv(R+'compare_0.csv');c1=pd.read_csv(R+'compare_1.csv'); b="\\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.3cm},researchaxis,width=0.49\\linewidth,height=6cm,xmode=log,xmin=4.5,xmax=280,ymin=1.9,ymax=3.7,xtick={5,10,20,40,80,160},xticklabels={5,10,20,40,80,160},xlabel={Points in the grid}]\n"
for k,c,t in (('smooth',c0,'Proportional positions'),('binary',c1,'Binary positions')):
    g=h[h.kind==k]; z=c[c.ncp==0]
    b+="\\nextgroupplot[title={%s}%s]\n"%(t,',ylabel={5\\% hurdle for the $t$-ratio},legend pos=north west' if k=='smooth' else '')
    b+="\\addplot[black,only marks,mark=o,mark size=2pt] coordinates {%s};\n\\addplot[riskblue] coordinates {%s};\n\\addplot[riskred,dashed] coordinates {%s};\n\\addplot[black!55,dotted,line width=1.1pt] coordinates {%s};\n"%(co(g.m,g.q95),co(g.m,g.geo),co(g.m,g.bonf),co(z.m,z.c_dsr_nominal))
    if k=='smooth': b+="\\legend{Exact,Geometric,Bonferroni,Deflated Sharpe}\n"
X['FIGHURDLE']=fig(b+"\\end{groupplot}",'Hurdles for a momentum sweep from 5 to 250 days as the grid is refined. Circles: exact 95\\% quantile in the Gaussian limit (500{,}000 draws). Deflated Sharpe: simulated average for 2{,}500 days and the nominal number of trials.','fig:hurdle')
# --- size
s=pd.read_csv(R+'size_all.csv'); sm=s.family.isin(['EWMA proportional','EWMA capped']); s['geo']=np.where(sm,s.size_hw,s.size_rough)
fn={'EWMA proportional':'Momentum, proportional','EWMA capped':'Momentum, capped at 1 s.d.','EWMA binary':'Momentum, binary','Entry threshold':'Entry threshold','Lookback proportional':'Lookback, proportional','Lookback binary':'Lookback, binary'}
rr=lambda v:f'{pc(v.min())}--{pc(v.max())}'; rows=[]
for f,n in fn.items():
    g=s[s.family==f]; rows.append(n+' & '+' & '.join(rr(g[g['T']==T].geo) for T in (1000,2500,5000))+f" & {rr(g.size_bonf)} & {rr(g.size_dsr)}\\\\")
X['TABSIZE']=tab('Frequency (\\%) with which a sweep without skill passes the 5\\% hurdle','tab:size','lccccc',"& \\multicolumn{3}{c}{Geometric, by sample length} & Bonferroni & Deflated\\\\\n\\cmidrule(lr){2-4}\nRule & 1{,}000 & 2{,}500 & 5{,}000 & & Sharpe",rows,'Smallest and largest frequency over three grids (10, 40 and 160 points, or 10, 38 and 110 distinct lookbacks) and three return processes, and in the last two columns also over sample lengths. Standard errors at most 0.3 points.','\\footnotesize')
# --- compare fig
M=[('geometric','riskblue','Geometric'),('bonferroni','riskred,dashed','Bonferroni'),('dsr_nominal','black!55,dotted,line width=1.1pt','Deflated Sharpe'),('sidak_eigen','orange!80!black,dashdotted','Eigenvalues'),('dsr_cluster','green!45!black,densely dashed','Clusters')]
b="\\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.4cm},researchaxis,width=0.49\\linewidth,height=6cm,xmode=log,xmin=4.5,xmax=180,xtick={5,10,20,40,80,160},xticklabels={5,10,20,40,80,160},xlabel={Points in the grid}]\n"
for n,(ncp,t,o) in enumerate(((0,'No skill','ylabel={Rejections (\\%)},ymin=0,ymax=16'),(3,'Skill','ymin=30,ymax=100,legend pos=south west'))):
    z=c1[c1.ncp==ncp]; b+="\\nextgroupplot[title={%s},%s]\n"%(t,o)
    for k,st,l in M: b+="\\addplot[%s] coordinates {%s};\n"%(st,co(z.m,100*z['rej_'+k]))
    if n==0: b+="\\draw[black!40] (axis cs:4.5,5)--(axis cs:180,5);\n"
    else: b+="\\legend{%s}\n"%','.join(l for *_,l in M)
X['FIGCOMPARE']=fig(b+"\\end{groupplot}",'Rejection rates of 5\\% tests for binary momentum sweeps, 2{,}500 days. Left: no skill. Right: a signal with a half-life of 40 days and an attainable $t$-ratio of three.','fig:compare')
rows=[]
for k,l in (('none','No correction'),('bonferroni','Bonferroni'),('dsr_nominal','Deflated Sharpe, nominal trials'),('dsr_avgcorr','Deflated Sharpe, average correlation'),('dsr_cluster','Deflated Sharpe, clusters'),('sidak_eigen','\\v{S}id\\\'ak, eigenvalues'),('reality_check','Reality Check'),('geometric','Geometric')):
    v=[]
    for c in (c0,c1):
        g=c.set_index(['m','ncp'])['rej_'+k]; v+=[pc(g[5,0]),pc(g[160,0]),pc(g[5,3]),pc(g[160,3])]
    rows.append(l+' & '+' & '.join(v)+'\\\\')
X['TABCOMPARE']=tab('Error rate and power (\\%) of 5\\% tests with 5 and 160 configurations','tab:compare','lcccccccc',"& \\multicolumn{4}{c}{Proportional} & \\multicolumn{4}{c}{Binary}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n& \\multicolumn{2}{c}{Error} & \\multicolumn{2}{c}{Power} & \\multicolumn{2}{c}{Error} & \\multicolumn{2}{c}{Power}\\\\\nMethod & 5 & 160 & 5 & 160 & 5 & 160 & 5 & 160",rows,'Independent normal returns, 2{,}500 days, half-lives from 5 to 250 days. Power is for an attainable $t$-ratio of three at a half-life of 40 days. The geometric hurdle uses correlations measured in each sample. 3{,}000 paths, 1{,}500 for clusters and Reality Check; standard errors at most 1.2 points.','\\footnotesize')
# --- sizing
z=pd.read_csv(R+'sizing.csv'); N=['Proportional','Capped at 2 s.d.','Capped at 1 s.d.','Capped at 0.5 s.d.','$\\tanh(2X)$','Cubic','Binary']; rows=[]
for i in (0,1,2,4,5,3,6):
    r=z.iloc[i]; inf=not np.isfinite(r.factor); rows.append(f"{N[i]} & {'$\\infty$' if inf else '%.2f'%r.factor} & {'$\\infty$' if inf else '%.2f'%r.length} & {r.Neq3:.1f} & {r.hurdle:.2f} & {r.q95:.2f} & {100*r.P3:.2f}\\\\")
X['TABSIZING']=tab('Cost of position rules for the same signal','tab:sizing','lcccccc',"Position & $\\kappa_f$ & Length & Trials, $c=3$ & Hurdle & Exact 95\\% & $\\Prob(\\max>3)$, \\%",rows,'Half-lives from 5 to 250 days on 65 points. The last two columns come from one million draws of the Gaussian limit. For the binary rule the number of trials and the hurdle refer to this grid. On an arbitrarily fine one they are 13.2 and 2.59.','\\footnotesize')
# --- many
t=pd.read_csv(R+'twoparam.csv'); l=pd.read_csv(R+'ledger.csv'); rows=['\\multicolumn{6}{l}{\\emph{Two parameters: fast and slow half-life}}\\\\']
for k,g in t.groupby('rect',sort=False):
    a,b_=k.split('/'); g=g[g.trials.isin([16,256])]
    for m,u in g.groupby('trials'): rows.append(f"{a.replace('-','--')} and {b_.replace('-','--')} days & {m} & {u.c_area.iloc[0]:.2f} & {rr(u.size_area)} & {u.c_bonf.iloc[0]:.2f} & {rr(u.size_bonf)}\\\\")
rows.append('\\addlinespace\n\\multicolumn{6}{l}{\\emph{Several searches: assets $\\times$ families of rules}}\\\\')
for _,r in l[l.which.isin(['[0, 1]','[0, 1, 2]'])].iterrows(): rows.append(f"{r.assets} $\\times$ {r.families} & {r.trials} & {r.c:.2f} & {pc(r['size'])} & {r.c_bonf:.2f} & {pc(r.size_bonf)}\\\\")
X['TABMANY']=tab('Surfaces and ledgers: hurdles and error rates (\\%) at the 5\\% level','tab:many','lccccc',"& & \\multicolumn{2}{c}{Geometric} & \\multicolumn{2}{c}{Bonferroni}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nSearch & Trials & Hurdle & Error & Hurdle & Error",rows,'Upper part: crossover of exponentially weighted averages with proportional positions, 5{,}000 days, 4{,}000 paths; ranges cover normal and GARCH returns. Lower part: 2{,}500 days, 3{,}000 paths, normal returns with a correlation of 0.3 across assets; the families are binary and proportional momentum, and in the rows with three also the proportional lookback rule, with up to 40 configurations each.','\\footnotesize')
# --- markets
import glob; r=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R+'real_*.parquet'))]).reset_index(drop=True); U=[('industry','Industries'),('sizebm','Size and value'),('index','Equity indices'),('fx','Currencies'),('commodity','Commodities'),('crypto','Cryptocurrencies')]
mrow=lambda n,g:f"{n} & {format(len(g),',').replace(',','{,}')} & {pc(g.size05.mean())} & {pc(g.size_bonf.mean())} & {(g.p_rand<.05).sum()} & {(g.p_geo<.05).sum()} & {(g.p_bonf<.05).sum()} & {int(g.dsr_rej.sum())}\\\\"
rows=['\\multicolumn{8}{l}{\\emph{By rule}}\\\\']+[mrow(n,r[r.fam==f]) for f,n in ((0,'Momentum, proportional'),(1,'Momentum, binary'),(2,'Lookback, proportional'))]+['\\addlinespace\n\\multicolumn{8}{l}{\\emph{By market}}\\\\']+[mrow(n,r[r.uni==u]) for u,n in U]
for f in (0,1,2): z=r[r.fam==f].groupby('uni').size05.mean(); print('size by market',f,z.min().round(4),z.max().round(4))
X['TABMARKETS']=tab('Sweeps on market data','tab:markets','lccccccc',"& & \\multicolumn{2}{c}{Error rate (\\%)} & \\multicolumn{4}{c}{Significant sweeps at 5\\%}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\n& Sweeps & Geom. & Bonf. & Exact & Geom. & Bonf. & Defl.",rows,'Error rates: randomised signs, prior geometry. Significant sweeps: actual returns, measured geometry. Defl.: Deflated Sharpe Ratio, nominal number of trials.','\\footnotesize')
# --- scatter
c=pd.read_csv(R+'fig_scatter.csv'); b="\\begin{axis}[researchaxis,width=0.66\\linewidth,height=7cm,xmode=log,ymode=log,xmin=0.0012,xmax=0.5,ymin=0.0008,ymax=1.1,xlabel={Exact $p$-value (randomisation)},ylabel={Geometric $p$-value},legend pos=south east]\n"
for f,st,n in ((0,'riskblue,mark=*','Momentum, proportional'),(1,'riskred,mark=triangle*','Momentum, binary'),(2,'black!55,mark=square*','Lookback, proportional')):
    g=c[c.fam==f]; b+="\\addplot[only marks,%s,mark size=1.1pt,opacity=0.7] coordinates {%s};\n"%(st,co(g.p_rand,g.p_geo,'%.3g'))
X['FIGSCATTER']=fig(b+"\\addplot[black,domain=0.0012:0.5,samples=2] {x};\n\\legend{Momentum proportional,Momentum binary,Lookback proportional}\n\\end{axis}",'Geometric and exact $p$-values for a random sample of 390 market sweeps with exact $p$-values between 0.0015 and 0.4. The line marks equality.','fig:scatter')
# --- oos
rng=np.random.default_rng(4); q=r.dropna(subset=['z_next']); st=np.sort(q.start.unique()); key={x:i for i,x in enumerate(st)}; b="\\begin{axis}[researchaxis,ybar,bar width=11pt,width=0.86\\linewidth,height=6cm,ymin=-0.2,ymax=4.2,symbolic x coords={Proportional momentum,Binary momentum,Proportional lookback},xtick=data,enlarge x limits=0.22,ylabel={Mean $t$-ratio, next window},legend style={at={(0.98,0.98)},anchor=north east}]\n"; S={0:[],1:[],2:[]}
for f in (0,1,2):
    g=q[q.fam==f]; a=(g.p_geo<.05).values;bo=(g.p_bonf<.05).values; k=np.array([key[x] for x in g.start])
    for j,mk in enumerate((~a,a&~bo,bo)):
        A=np.bincount(k,mk*g.z_next.values,len(st));B=np.bincount(k,mk*1.,len(st)); i=rng.integers(0,len(st),(4000,len(st))); w=A[i].sum(1)/B[i].sum(1); m=A.sum()/B.sum(); lo,hi=np.quantile(w,[.025,.975]); S[j].append((m,m-lo,hi-m))
for j,(stl,n) in enumerate((('fill=black!18,draw=black!50','x'),('fill=riskblue,draw=riskblue','x'),('fill=riskred!55,draw=riskred','x'))):
    b+="\\addplot+[%s,error bars/.cd,y dir=both,y explicit,error bar style={black,line width=0.5pt}] coordinates {%s};\n"%(stl,' '.join('(%s,%.3f) += (0,%.3f) -= (0,%.3f)'%(nn,v[0],v[2],v[1]) for nn,v in zip(('Proportional momentum','Binary momentum','Proportional lookback'),S[j])))
X['FIGOOS']=fig(b+"\\legend{Not significant,Geometric only,Bonferroni}\n\\end{axis}",'Performance in the next 1{,}260 days of the configuration selected in each window. Geometric only marks sweeps that pass the geometric 5\\% hurdle and fail Bonferroni\'s. Bars show 95\\% intervals from a bootstrap over calendar windows.','fig:oos')
# --- design
g=pd.read_csv(R+'design.csv'); w=g[(g.test=='range')&(g.delta==4)&(g.tau==.5)]; y=g[g.test=='density']; b="\\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.4cm},researchaxis,width=0.49\\linewidth,height=6cm,ymin=65,ymax=100]\n\\nextgroupplot[xmin=0,xmax=2.4,xlabel={Radians on each side of the best guess},ylabel={Power (\\%)},title={Range}]\n"
sty={('smooth','power'):'riskblue',('binary','power'):'riskred',('smooth','power_bonf'):'riskblue,dashed',('binary','power_bonf'):'riskred,dashed'}
for (k,v),s_ in sty.items(): u=w[w.kind==k]; b+="\\addplot[%s] coordinates {%s};\n"%(s_,co(u.half,100*u[v]))
b+="\\nextgroupplot[xmode=log,xmin=2.8,xmax=90,xtick={3,5,9,17,41,81},xticklabels={3,5,9,17,41,81},xlabel={Points in the grid},title={Density},legend pos=south west]\n"
for (k,v),s_ in sty.items(): u=y[(y.kind==k)&(y.m>2)]; b+="\\addplot[%s] coordinates {%s};\n"%(s_,co(u.m,100*u[v]))
X['FIGDESIGN']=fig(b+"\\legend{{Proportional, geometric},{Binary, geometric},{Proportional, Bonferroni},{Binary, Bonferroni}}\n\\end{groupplot}",'Power of a 5\\% test as the range of the sweep widens at a spacing of 0.025 radians (left) and as the grid is refined over one radian on each side (right). The attainable $t$-ratio is four, and the true horizon is normal around the best guess with a standard deviation of 0.5 radians, truncated at one radian in the right panel. 40{,}000 draws.','fig:design')
# --- tail
t=pd.read_csv(R+'tail.csv'); t=t[t.m==129]; rows=[]
for k,n in (('smooth','Length price, proportional momentum'),('binary','Rough price, binary momentum'),('nested','Rough price, nested sweeps')):
    rows.append(('\\addlinespace\n' if k!='smooth' else '')+'\\multicolumn{6}{l}{\\emph{%s}}\\\\'%n)
    for L in (.5,1,2,3): u=t[(t.kind==k)&(t.L==L)].set_index('c').ratio; rows.append(f"Range {L:g} & "+' & '.join('%.2f'%u[c_] for c_ in (1.645,2,2.5,3,3.5))+'\\\\')
X['TABTAIL']=tab('Ratio of the price to the exact probability in the Gaussian limit','tab:tail','lccccc','Hurdle $c$ & 1.645 & 2 & 2.5 & 3 & 3.5',rows,'Grids of 129 points. Range is the length of the sweep in $u$, or in $v$ for nested sweeps. Relative standard errors are at most 1\\% up to $c=2.5$, 2.1\\% at $c=3$ and 4.9\\% at $c=3.5$.','\\footnotesize')
# --- stage 2 tables
b=pd.read_csv(R+'bias.csv'); rows=[]
for f,n in ((0,'Momentum, proportional'),(1,'Momentum, binary'),(2,'Lookback, proportional')):
    rows.append(('\\addlinespace\n' if f else '')+'\\multicolumn{6}{l}{\\emph{%s}}\\\\'%n)
    for T,hi in ((1250,125),(2500,250),(5000,500)):
        g=b[(b.fam==f)&(b['T']==T)&(b.hi==hi)]; rows.append(f"{T:,} days, up to {hi} & ".replace(',','{,}',1)+' & '.join(rr(g[k]) for k in ('trend_raw','trend_cor','rev_raw','rev_cor'))+f" & {g.bias_max.iloc[0]:.2f}\\\\")
X['TABBIAS']=tab('Error rates (\\%) at the 5\\% level on both sides, before and after the bias correction','tab:bias','lccccc',"& \\multicolumn{2}{c}{Trend} & \\multicolumn{2}{c}{Reversal} & Largest\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSample and longest horizon & Raw & Corrected & Raw & Corrected & shift",rows,'Smallest and largest value over independent normal, independent Student and GARCH returns, 12{,}000 paths each. Sweeps start at five days and have 48 points. The shift is the absolute value of \\eqref{eq:bias} at the longest horizon.','\\footnotesize')
q0,q1=[pd.read_csv(R+f'rivals_{i}.csv').fillna({'kind':'null'}) for i in (0,1)]; rows=[]
for k,l in (('nyholt','Nyholt'),('liji','Li and Ji'),('galwey','Galwey'),('dsr_full','Deflated Sharpe, full'),('simes','Simes'),('cauchy','Cauchy combination'),('geometric','Geometric'),('geometric, bias-corrected','Geometric, bias-corrected')):
    v=[]
    for q_ in (q0,q1):
        for kd,nc in (('null',0),('rule',3.),('hidden trend',2.5)):
            u=q_[(q_.kind==kd)&(q_.ncp==nc)].set_index('m')[k]; v.append(f"{pc(u[5])} & {pc(u[160])}")
    rows.append(l+' & '+' & '.join(v)+'\\\\')
X['TABRIVALS']=tab('Tests for correlated hypotheses: rejection rates (\\%) with 5 and 160 configurations','tab:rivals','lcccccccccccc',"& \\multicolumn{6}{c}{Proportional} & \\multicolumn{6}{c}{Binary}\\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n& \\multicolumn{2}{c}{No skill} & \\multicolumn{2}{c}{Rule} & \\multicolumn{2}{c}{Trend} & \\multicolumn{2}{c}{No skill} & \\multicolumn{2}{c}{Rule} & \\multicolumn{2}{c}{Trend}\\\\\nMethod & 5 & 160 & 5 & 160 & 5 & 160 & 5 & 160 & 5 & 160 & 5 & 160",rows,'Setting of Table~\\ref{tab:compare} with 4{,}000 paths. Rule: skill matches the rule with a half-life of 40 days and an attainable $t$-ratio of three. Trend: returns contain a hidden autoregressive trend with a half-life of 60 days and a standard deviation of 7.6\\% of daily noise. Standard errors are at most 0.8 points.','\\scriptsize\\setlength{\\tabcolsep}{3.5pt}')
rows=[]
for i,n in enumerate(('Cross-sectional horizon, 5--125 days','Breadth, top and bottom 1--24 of 49','Delay of the signal, 0--60 days','Smoothing of an outside signal, 5--125 days')):
    u=pd.read_csv(R+f'search_{i}.csv'); mm=(32,24,31,32)[i]; rows.append(f"{n} & {mm} & {u.alpha.mean():.2f} & {'length' if u.alpha.mean()>1.5 else 'rough'} & {pc(u.size05.mean())} & {pc(u.size10.mean())} & {pc(u.bonf.mean())}\\\\")
X['TABSEARCHES']=tab('Other kinds of search on 49 industry portfolios','tab:searches','lcccccc',"& & & & \\multicolumn{2}{c}{Geometric} & Bonf.\\\\\n\\cmidrule(lr){5-6}\nSearch & Points & $\\hat\\alpha$ & Price & 5\\% & 10\\% & 5\\%",rows,'Error rates (\\%) from 400 draws in each of ten windows of 1{,}260 days, 1972 to 2022. Each draw flips the sign of the whole cross-section on random days, which keeps the correlation between industries. Prices use measured correlations.','\\footnotesize')
rows=[]
def hold(files): return pd.concat([pd.read_parquet(R+f'hold_{x}.parquet') for x in files])
for n,fl in (('\\emph{Fresh markets}',None),('International portfolios',['intl_main']),('US stocks and funds',['stocks_main']),('\\emph{Original markets}',None),('All six',[u+'_main' for u in ('industry','sizebm','index','fx','commodity','crypto')]),('\\emph{Industries, other settings}',None),('Window of 630 days, 5--60',['industry_w630']),('Window of 2{,}520 days, 5--250',['industry_w2520']),('Range 2--60',['industry_short']),('Range 20--250',['industry_long']),('24 points',['industry_m24']),('96 points',['industry_m96']),('No volatility scaling',['industry_noscale'])):
    if fl is None: rows.append(('\\addlinespace\n' if rows else '')+'\\multicolumn{7}{l}{%s}\\\\'%n); continue
    g=hold(fl); m=g.groupby('fam')[['size_trend','size_trend_cor','size_rev','size_rev_cor']].mean(); ag=g.assign(a=(g.p_trend<.05)==(g.e_trend<.05)).groupby('fam').a.mean(); rows.append(f"{n} & {format(len(g),',').replace(',','{,}')} & "+' & '.join(rr(m[k]) for k in m)+f" & {100*ag.min():.0f}--{100*ag.max():.0f}\\\\"); print(n,m.min().min().round(4),m[['size_trend_cor','size_rev_cor']].min().min().round(4),m[['size_trend_cor','size_rev_cor']].max().max().round(4),m.size_rev.max().round(4))
X['TABFRESH']=tab('Fresh markets and other settings: error rates (\\%) at the 5\\% level','tab:fresh','lcccccc',"& & \\multicolumn{2}{c}{Trend} & \\multicolumn{2}{c}{Reversal} & Agreement\\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nData & Sweeps & Raw & Corrected & Raw & Corrected & (\\%)",rows,'Smallest and largest value over the three rules. Error rates come from returns with randomised signs: 1{,}000 draws for the fresh markets, 300 for the original ones and 200 for other settings. Agreement is the share of sweeps in which the uncorrected geometric test and the exact test reach the same decision on actual returns at the 5\\% level.','\\footnotesize')
w=pd.read_csv(R+'dose_ci.csv'); lb=['below 0.001','0.001--0.01','0.01--0.05','0.05--0.2','0.2--0.5','above 0.5']; b="\\begin{axis}[researchaxis,width=0.88\\linewidth,height=6cm,xmin=-0.4,xmax=5.4,ymin=-0.6,ymax=4,xtick={0,1,2,3,4,5},xticklabels={%s},x tick label style={font=\\scriptsize},xlabel={Geometric $p$-value},ylabel={Mean $t$-ratio, next window}]\n\\draw[black!50] (axis cs:-0.4,0)--(axis cs:5.4,0);\n"%','.join('{%s}'%x for x in lb)
for f,stl in ((0,'riskblue,mark=*'),(1,'riskred,mark=triangle*'),(2,'black!55,mark=square*')):
    u=w[w.fam==f]; b+="\\addplot[only marks,%s,mark size=2pt,error bars/.cd,y dir=both,y explicit] coordinates {%s};\n"%(stl,' '.join('(%.2f,%.3f) += (0,%.3f) -= (0,%.3f)'%(r_.bin+(f-1)*.16,r_['mean'],r_.hi-r_['mean'],r_['mean']-r_.lo) for _,r_ in u.iterrows()))
X['FIGDOSE']=fig(b+"\\legend{Momentum proportional,Momentum binary,Lookback proportional}\n\\end{axis}",'Performance in the next 1{,}260 days by the geometric $p$-value of the sweep in the current window, original and fresh markets together. Bars show 95\\% intervals from a bootstrap over calendar windows.','fig:dose')
# --- stage 3 figures
rs=np.random.default_rng(12); t_=np.linspace(0,1,81); lon=-1.05+2.1*t_; lat=.55*np.sin(2.6*t_*np.pi/1.6)-.15
def proj(lo,la): return 2.3*np.cos(la)*np.sin(lo),2.3*(np.cos(.35)*np.sin(la)-np.sin(.35)*np.cos(la)*np.cos(lo))
P1=lambda v:' '.join('(%.3f,%.3f)'%(a,b) for a,b in zip(*v)); w_=rs.standard_normal((2,81))*.055; w_=np.cumsum(w_,1); w_-=np.outer(w_[:,-1],t_); Sm=proj(lon,lat); Ro=proj(lon+.55*w_[0],lat+w_[1])
sph="\\draw[black!45] (0,0) circle (2.3);\n\\draw[black!25] plot[smooth] coordinates {%s};\n\\draw[black!25] plot[smooth] coordinates {%s};\n"%(P1(proj(np.linspace(-np.pi/2,np.pi/2,31),np.zeros(31))),P1(proj(np.zeros(31),np.linspace(-1.2,1.5,31))))
b="\\begin{scope}\n"+sph+"\\draw[riskblue,line width=0.9pt] plot coordinates {%s};\n"%P1(Sm)
b+=''.join("\\fill[riskblue] (%.3f,%.3f) circle (0.8pt);\n"%(Sm[0][i],Sm[1][i]) for i in range(0,81,4))+''.join("\\draw[black,fill=white,line width=0.7pt] (%.3f,%.3f) circle (2.2pt);\n"%(Sm[0][i],Sm[1][i]) for i in range(0,81,20))
b+="\\node[font=\\small] at (0,-2.75) {Smooth sweep: finite length};\n\\end{scope}\n\\begin{scope}[xshift=6.4cm]\n"+sph+"\\draw[riskred,line width=0.7pt] plot coordinates {%s};\n"%P1(Ro)
b+=''.join("\\draw[black,fill=white,line width=0.7pt] (%.3f,%.3f) circle (2.2pt);\n"%(Ro[0][i],Ro[1][i]) for i in range(0,81,20))+"\\node[font=\\small] at (0,-2.75) {Rough sweep: length grows with the grid};\n\\end{scope}"
X['FIGGEOM']=fig(b,'A parameter sweep as a curve on the sphere of standardised profit streams (schematic). Open circles: a grid of five configurations. Dots: a grid of 21. Left: proportional positions. Right: binary positions.','fig:geometry')
k=pd.read_csv(R+'fig_trials.csv')
X['FIGTRIALS']=fig("\\begin{axis}[researchaxis,width=0.72\\linewidth,height=5.8cm,xmin=1.5,xmax=4.5,ymode=log,ymin=1,ymax=300,ytick={1,3,10,30,100,246},yticklabels={1,3,10,30,100,246},xlabel={Hurdle $c$},ylabel={Equivalent independent trials},legend style={at={(0.02,0.80)},anchor=north west}]\n\\addplot[riskblue] coordinates {%s};\n\\addplot[riskred] coordinates {%s};\n\\addplot[black!60,dashdotted] coordinates {%s};\n\\addplot[black,dashed] coordinates {(1.5,246) (4.5,246)};\n\\legend{{Momentum, proportional},{Momentum, binary},{Lookback, proportional},{Count, every day}}\n\\end{axis}"%(co(k.c,k['prop']),co(k.c,k['bin']),co(k.c,k['look'])),'Independent trials that a sweep from 5 to 250 days is worth. The dashed line counts every day.','fig:trials')
k=pd.read_csv(R+'fig_bias.csv'); b="\\begin{axis}[researchaxis,width=0.72\\linewidth,height=5.8cm,xmode=log,xmin=4.5,xmax=280,xtick={5,10,20,50,100,250},xticklabels={5,10,20,50,100,250},ymin=-0.3,ymax=0.05,xlabel={Half-life or lookback (days)},ylabel={Mean of $Z_T$ without skill},legend pos=south west]\n"
for n_,st_,mk in (('prop','riskblue','*'),('look','black!60','square*'),('bin','riskred','triangle*')):
    u=k[k.rule==n_]; b+="\\addplot[%s] coordinates {%s};\n\\addplot[%s,only marks,mark=%s,mark size=1.8pt,forget plot] coordinates {%s};\n"%(st_,co(u.h,u.formula),st_,mk,co(u.h,u.sim))
X['FIGBIAS']=fig(b+"\\legend{{Momentum, proportional},{Lookback, proportional},{Momentum, binary}}\n\\end{axis}",'Bias of the $t$-ratio in 2{,}500 days of independent normal returns. Lines: Proposition~\\ref{prop:bias}. Marks: averages of 60{,}000 paths, standard errors 0.004.','fig:bias')
X.update(figs4.make(fig,co)); X.update(figs5.make(fig,tab,co))
for k in ('TABSIZING','TABTAIL','TABRIVALS','TABDSR','TABBIAS','TABSEARCHES','TABMANY','TABFRESH','TABSTALE','TABCORR','FIGPEAKS','FIGMAP','FIGSCATTER','FIGDESIGN'): X.pop(k)
import os; os.makedirs('../output',exist_ok=True)
for k,v in X.items(): open(f'../output/{k}.tex','w').write(v)
print(len(X),'tables and figures written to ../output:',' '.join(sorted(X)))
