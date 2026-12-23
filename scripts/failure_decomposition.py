"""How much of AdaPolyp's gain over Polyp-PVT comes from frames where either model fails (Dice < 50%).

Usage: uv run --locked python scripts/failure_decomposition.py [LOG_DIR]
"""
import numpy as np
from scipy import stats

import aggregate_bench as ab  # reads LOG_DIR from the command line

D,P=ab.load(ab.GROUPS['DANG'])[1],ab.load(ab.GROUPS['Polyp-PVT'])[1]
for c in ab.PRIMARY+['PolypDB']:
    r=[]
    for s in range(42,47):
        u=sorted(D[s][c]); a=np.array([D[s][c][k] for k in u]); b=np.array([P[s][c][k] for k in u]); ok=(a>=50)&(b>=50)
        d=a-b; r.append((d.mean(), d[ok].sum()/len(d), d[~ok].sum()/len(d), d[ok].mean(), 100*ok.mean()))
    r=np.array(r); print(f"{c:18s} total {r[:,0].mean():+.2f} = both-ok {r[:,1].mean():+.2f} + a failure {r[:,2].mean():+.2f} | mean diff on both-ok {r[:,3].mean():+.2f} p={stats.ttest_1samp(r[:,3],0).pvalue:.3f} share ok {r[:,4].mean():.1f}%  seeds {np.round(r[:,3],2)}")
