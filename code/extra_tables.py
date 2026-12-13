"""Tables for the extra experiments: failure-rate sweep, abrupt shift, zero-speed rule, data statistics."""
import sys, json, glob, re
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1]); T = Path(sys.argv[2]); T.mkdir(parents=True, exist_ok=True)
MAIN = Path(sys.argv[3]) if len(sys.argv) > 3 else None      # tidy.csv of the main runs (20 % rate)
rows = []
for f in sorted(R.glob('*_s*.npz')):
    ds, seed = re.match(r'(metr-la|pems-bay)_s(\d+)', f.stem).groups()
    z = np.load(f)
    for key in z.files:
        if key.endswith('|onset'):
            continue
        tag, scen, h, a, meth = key.split('|')
        c = z[key]; st = c.sum((0, 1)); tot = st.sum(0)
        covs = [st[k, 1] / st[k, 0] for k in range(4) if st[k, 0] > 0]
        half = c.shape[0] // 2
        r = dict(dataset=ds, seed=int(seed), tag=tag, scenario=scen, h=int(h), alpha=float(a), method=meth,
                 cov=tot[1] / tot[0], width=tot[2] / tot[0], wsc=min(covs),
                 n_B4=st[3, 0], cov_B4=st[3, 1] / st[3, 0] if st[3, 0] else np.nan)
        # coverage of the most degraded stratum per test day (for the shift experiment)
        d4 = c[:, :, 3, :].sum(1)
        r['daily_B4'] = json.dumps((d4[:, 1] / np.maximum(d4[:, 0], 1)).tolist())
        r['daily_all'] = json.dumps((c[..., 1].sum((1, 2)) / np.maximum(c[..., 0].sum((1, 2)), 1)).tolist())
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(T / 'extra_tidy.csv', index=False)

NAME = {'Std-CP': 'Std-CP', 'QR': 'QR (no conformal)', 'ACI-CQR aug': 'ACI-CQR (aug.)', 'Own ACI-CQR': 'Own ACI-CQR',
        'GMSC+ACI': '\\textbf{GMSC+ACI}', 'GMSC+ACI-CQR': '\\textbf{GMSC+ACI-CQR}'}
METH = ['Std-CP', 'QR', 'ACI-CQR aug', 'Own ACI-CQR', 'GMSC+ACI', 'GMSC+ACI-CQR']
SCN = {'burst': 'Burst', 'random_outage': 'Random', 'cluster_outage': 'Cluster'}

# ---- failure-rate sweep: worst-stratum coverage at h = 12
main = pd.read_csv(MAIN) if MAIN else None
lines = []
for ds, dn in (('metr-la', 'METR-LA'), ('pems-bay', 'PEMS-BAY')):
    x = df[(df.dataset == ds) & (df.h == 12) & df.tag.str.startswith('rate')]
    if not len(x):
        continue
    lines.append(f'\\multicolumn{{14}}{{l}}{{\\textit{{{dn}}}}} \\\\')
    for m in METH:
        cells = []
        for sc in SCN:
            for rate in (10, 20, 30, 50):
                if rate == 20:
                    if main is None:
                        cells.append('--'); continue
                    y = main[(main.dataset == ds) & (main.backbone == 'gcgru') & (main.h == 12) & (main.alpha == 0.1)
                             & (main.method == m) & (main.scenario == sc) & (main.seed < 5)]
                else:
                    y = x[(x.tag == f'rate{rate}') & (x.method == m) & (x.scenario == sc)]
                cells.append(f'{y.wsc.mean() * 100:.1f}' if len(y) else '--')
        lines.append(f'{NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
    lines.append('\\midrule')
tex = r'''\begin{table*}[!t]
\renewcommand{\arraystretch}{1.1}
\centering
\caption{Worst-stratum coverage (\%%) when the outage scenarios remove 10\%%, 20\%%, 30\%% or 50\%% of readings, at the 60-minute horizon and $\alpha = 0.10$, averaged over seeds 0--4. The calibration banks and hyperparameters are those of the main experiments, built at 20\%%; the other rates are not seen during calibration. The 20\%% column repeats the main results for the same five seeds.}
\label{tab:rates}
\footnotesize
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%%
\begin{tabular}{l|cccc|cccc|cccc}
\toprule
& \multicolumn{4}{c|}{\textbf{Burst}} & \multicolumn{4}{c|}{\textbf{Random outage}} & \multicolumn{4}{c}{\textbf{Cluster outage}} \\
\textbf{Method} & 10\%% & 20\%% & 30\%% & 50\%% & 10\%% & 20\%% & 30\%% & 50\%% & 10\%% & 20\%% & 30\%% & 50\%% \\
\midrule
%s
\bottomrule
\end{tabular}}
\end{table*}
''' % '\n'.join(lines[:-1]).replace('multicolumn{14}', 'multicolumn{13}')
(T / 'tab_rates.tex').write_text(tex)

# ---- abrupt shift and zero rule: coverage, worst-stratum coverage and width at h = 12
lines = []
for tag, tn in (('shift', 'Speeds $-20\\%$ from mid-test'), ('zero', 'Isolated zeros observed')):
    for ds, dn in (('metr-la', 'METR-LA'), ('pems-bay', 'PEMS-BAY')):
        x = df[(df.dataset == ds) & (df.h == 12) & (df.tag == tag)]
        if not len(x):
            continue
        lines.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{{tn}, {dn}}}}} \\\\')
        for m in METH:
            cells = []
            for sc in ('clean', 'random_outage'):
                y = x[(x.method == m) & (x.scenario == sc)]
                cells.append(f'{y["cov"].mean() * 100:.1f} & {y.wsc.mean() * 100:.1f} & {y.width.mean():.1f}')
            lines.append(f'{NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
        lines.append('\\midrule')
tex = r'''\begin{table}[!t]
\renewcommand{\arraystretch}{1.08}
\centering
\caption{Abrupt shift and zero-speed rule, at the 60-minute horizon and $\alpha = 0.10$, averaged over seeds 0--4. \textbf{Cov}: marginal coverage (\%%); \textbf{Worst}: worst-stratum coverage (\%%); \textbf{W}: mean width (mph). In the shift experiment every speed in the second half of the test period is multiplied by 0.8; calibration is unchanged. In the zero-rule experiment an isolated zero speed is treated as a genuine reading in calibration and test.}
\label{tab:robust}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{l|ccc|ccc}
\toprule
& \multicolumn{3}{c|}{\textbf{Clean}} & \multicolumn{3}{c}{\textbf{Random outage}} \\
\textbf{Method} & Cov & Worst & W & Cov & Worst & W \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(lines[:-1])
(T / 'tab_robust.tex').write_text(tex)

# ---- shift: coverage before and after the change, per method (all strata and B4)
out = []
for ds in ('metr-la', 'pems-bay'):
    x = df[(df.dataset == ds) & (df.h == 12) & (df.tag == 'shift')]
    for m in METH:
        for sc in ('clean', 'random_outage'):
            y = x[(x.method == m) & (x.scenario == sc)]
            if not len(y):
                continue
            a = np.array([json.loads(v) for v in y.daily_all]).mean(0)
            b = np.array([json.loads(v) for v in y.daily_B4]).mean(0)
            n = len(a); k = n // 2
            out.append(dict(dataset=ds, method=m, scenario=sc, before=a[:k].mean(), first_after=a[k + 1],
                            after_week1=a[k + 1:k + 8].mean(), after_rest=a[k + 8:].mean(),
                            b4_before=b[:k].mean(), b4_after_week1=b[k + 1:k + 8].mean(), b4_after_rest=b[k + 8:].mean()))
pd.DataFrame(out).to_csv(T / 'shift_days.csv', index=False)
print(pd.DataFrame(out).round(3).to_string())
for f in sorted(R.glob('*_data.json')):
    print(f.name, json.dumps(json.load(open(f)))[:900])
