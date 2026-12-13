"""Aggregate per-seed result sums into a tidy table (one row per seed x setting x method)."""
import json, sys, glob, re
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1]); out = Path(sys.argv[2])
rows = []
for f in sorted(R.glob('*.npz')):
    m = re.match(r'(metr-la|pems-bay)_(\w+?)(?:_s(\d+))?$', f.stem)
    ds, bb, seed = m.group(1), m.group(2), m.group(3)
    seed = int(seed) if seed is not None else -1
    z = np.load(f)
    for key in z.files:
        if key.endswith('|onset'):
            continue
        scen, h, a, meth = key.split('|')
        c = z[key]                      # [day, peak, stratum, (n, cov, width, wink)]
        on = z[key + '|onset']
        tot = c.sum((0, 1, 2)); st = c.sum((0, 1)); pk = c.sum((0, 2))
        r = dict(dataset=ds, backbone=bb, seed=seed, scenario=scen, h=int(h), alpha=float(a), method=meth,
                 n=tot[0], cov=tot[1] / tot[0], width=tot[2] / tot[0], winkler=tot[3] / tot[0],
                 cov_peak=pk[1, 1] / pk[1, 0], cov_off=pk[0, 1] / pk[0, 0],
                 n_onset=on[0], cov_onset=on[1] / on[0] if on[0] else np.nan)
        for k in range(4):
            r[f'n_B{k+1}'] = st[k, 0]
            r[f'cov_B{k+1}'] = st[k, 1] / st[k, 0] if st[k, 0] else np.nan
            r[f'width_B{k+1}'] = st[k, 2] / st[k, 0] if st[k, 0] else np.nan
        covs = [r[f'cov_B{k+1}'] for k in range(4) if st[k, 0] > 0]
        r['wsc'] = min(covs)
        r['wsc_stratum'] = 1 + int(np.nanargmin([r[f'cov_B{k+1}'] if st[k,0] > 0 else np.nan for k in range(4)]))
        # daily coverage (for day-block bootstrap later)
        r['daily_n'] = json.dumps(c[..., 0].sum((1, 2)).tolist())
        r['daily_cov'] = json.dumps(c[..., 1].sum((1, 2)).tolist())
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(df.shape); print(df.groupby(['dataset','backbone']).seed.nunique())
