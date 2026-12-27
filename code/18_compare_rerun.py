import sys,glob,os,numpy as np,pandas as pd
A='../results/';B=sys.argv[1]; bad=0
for f in sorted(glob.glob(B+'/*.csv')+glob.glob(B+'/*.parquet')):
    g=A+os.path.basename(f)
    if not os.path.exists(g): print('new',f); continue
    rd=pd.read_csv if f.endswith('csv') else pd.read_parquet; a,b=rd(g),rd(f); c=[k for k in a.select_dtypes('number') if not k.startswith('t_')]
    if a.shape!=b.shape: print('SHAPE',g,a.shape,b.shape); bad+=1; continue
    d=np.nanmax(np.abs(a[c].replace(np.inf,9e9).values.astype(float)-b[c].replace(np.inf,9e9).values.astype(float))); print(f'{os.path.basename(f):24s} max diff {d:.2e}'); bad+=d>1e-6
print('files that differ',bad)
