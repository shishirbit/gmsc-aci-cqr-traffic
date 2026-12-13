"""All result figures, drawn at the journal's text width (372 pt = 5.16 in) so that no scaling is applied."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

W = 5.16
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.2,
    'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.3,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
OUT = '/home/claude/src_rev/'
df = pd.read_csv('/home/claude/analysis/tidy.csv')
ex = pd.read_csv('/home/claude/src_rev/tables/extra_tidy.csv')
SC = ['clean', 'mcar20', 'mcar40', 'window_block', 'burst', 'random_outage', 'cluster_outage']
SCN = ['Clean', 'MCAR-20', 'MCAR-40', 'Window', 'Burst', 'Random', 'Cluster']
# method: (colour, marker, linestyle, label)
STY = {'Std-CP': ('#7F7F7F', 'o', '--', 'Std-CP'),
       'Impute-then-CP': ('#CC79A7', 'v', '--', 'Impute-then-CP'),
       'EnbPI': ('#E69F00', 's', '--', 'EnbPI$^s$'),
       'QR': ('#56B4E9', '^', ':', 'QR (no conformal)'),
       'ACI-CQR': ('#CC79A7', 'v', '-.', 'ACI-CQR'),
       'GMSC+ACI': ('#009E73', 'D', '-', 'GMSC+ACI'),
       'GMSC+ACI-CQR': ('#0072B2', 'o', '-', 'GMSC+ACI-CQR')}
DS = [('metr-la', 'METR-LA'), ('pems-bay', 'PEMS-BAY')]

def sel(d, ds, h=12, a=0.1):
    return d[(d.dataset == ds) & (d.backbone == 'gcgru') & (d.h == h) & (d.alpha == a)]

def target(ax, y=90):
    ax.axhline(y, color='black', lw=0.7, zorder=1)

def legend_below(fig, axes, methods, ncol, y=-0.02):
    hs = [Line2D([], [], color=STY[m][0], marker=STY[m][1], ls=STY[m][2], ms=4, lw=1.2) for m in methods]
    fig.legend(hs, [STY[m][3] for m in methods], loc='upper center', ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=2.4, columnspacing=1.2)

# ---------- worst-stratum coverage by scenario
def fig_wsc():
    M = ['Std-CP', 'Impute-then-CP', 'EnbPI', 'QR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
    for ax, (ds, dn) in zip(axes, DS):
        x = sel(df, ds)
        for m in M:
            g = x[x.method == m].groupby('scenario').wsc
            mu, sd = g.mean()[SC] * 100, g.std()[SC] * 100
            c, mk, ls, _ = STY[m]
            ax.errorbar(range(7), mu, yerr=sd, color=c, marker=mk, ls=ls, ms=3.5, capsize=1.5, elinewidth=0.7)
        target(ax); ax.axvspan(3.5, 6.5, color='0.93', zorder=0, lw=0)
        ax.text(5, 16.5, 'held out', ha='center', fontsize=7, color='0.35')
        ax.set_xticks(range(7)); ax.set_xticklabels(SCN, fontsize=6.8, rotation=35, ha='right', rotation_mode='anchor')
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left'); ax.set_ylim(14, 96)
        ax.grid(axis='y', color='0.88', lw=0.5)
    axes[0].set_ylabel('Worst-stratum coverage (%)')
    legend_below(fig, axes, M, 3); fig.tight_layout(); fig.savefig(OUT + 'fig_wsc_scenarios.pdf'); plt.close(fig)

# ---------- coverage per stratum, cluster outage
def fig_strata():
    M = ['Std-CP', 'QR', 'ACI-CQR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    w = 0.16
    for ax, (ds, dn) in zip(axes, DS):
        x = sel(df, ds)[lambda z: z.scenario == 'cluster_outage']
        for j, m in enumerate(M):
            y = x[x.method == m]
            mu = [y[f'cov_B{k}'].mean() * 100 for k in range(1, 5)]
            sd = [y[f'cov_B{k}'].std() * 100 for k in range(1, 5)]
            ax.bar(np.arange(4) + (j - 2) * w, mu, w * 0.88, yerr=sd, color=STY[m][0], error_kw=dict(lw=0.6, capsize=1),
                   hatch='////' if m == 'QR' else None, edgecolor='white', linewidth=0.3)
        share = x[x.method == 'Std-CP'][['n_B1', 'n_B2', 'n_B3', 'n_B4']].mean()
        share = share / share.sum() * 100
        ax.set_xticks(range(4))
        ax.set_xticklabels([f'$\\mathcal{{B}}_{k + 1}$\n{s:.0f}%' for k, s in enumerate(share)])
        target(ax); ax.set_ylim(0, 100); ax.grid(axis='y', color='0.88', lw=0.5); ax.set_axisbelow(True)
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}, cluster outage', loc='left')
    axes[0].set_ylabel('Coverage in stratum (%)')
    hs = [plt.Rectangle((0, 0), 1, 1, color=STY[m][0], hatch='////' if m == 'QR' else None, ec='white') for m in M]
    fig.legend(hs, [STY[m][3] for m in M], loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.0),
               handlelength=1.3, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(OUT + 'fig_strata.pdf'); plt.close(fig)

# ---------- nominal vs achieved coverage
def fig_reliability():
    M = ['Std-CP', 'QR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    HELD = ['burst', 'random_outage', 'cluster_outage']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
    for ax, (ds, dn) in zip(axes, DS):
        ax.plot([76, 97], [76, 97], color='black', lw=0.7, zorder=1)
        for m in M:
            for h, ms_ in ((12, 3.8), (3, 3.0)):
                pts = []
                for a in (0.2, 0.1, 0.05):
                    x = sel(df, ds, h=h, a=a); y = x[(x.method == m) & x.scenario.isin(HELD)]
                    pts.append(y.groupby('scenario').wsc.mean().mean() * 100)
                c, mk, ls, _ = STY[m]
                ax.plot([80, 90, 95], pts, color=c, marker=mk, ls=ls if h == 12 else (0, (1, 1.5)), ms=ms_,
                        alpha=1 if h == 12 else 0.55, mfc=c if h == 12 else 'white')
        ax.set_xticks([80, 90, 95]); ax.set_xlim(77, 97); ax.set_ylim(0, 100)
        ax.set_xlabel('Nominal coverage $1-\\alpha$ (%)'); ax.grid(color='0.9', lw=0.5)
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left')
    axes[0].set_ylabel('Worst-stratum coverage (%)')
    hs = [Line2D([], [], color=STY[m][0], marker=STY[m][1], ls=STY[m][2], ms=4) for m in M]
    hs += [Line2D([], [], color='0.3', marker='o', ms=3.8, ls='-'), Line2D([], [], color='0.3', marker='o', mfc='white', ms=3, ls=(0, (1, 1.5)), alpha=0.6)]
    fig.legend(hs, [STY[m][3] for m in M] + ['60 min', '15 min'], loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.0), handlelength=2.0, columnspacing=0.9)
    fig.tight_layout(); fig.savefig(OUT + 'fig_reliability.pdf'); plt.close(fig)

# ---------- failure rate
def fig_rates():
    M = ['Std-CP', 'QR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, (ds, dn) in zip(axes, DS):
        for m in M:
            ys = []
            for r in (10, 20, 30, 50):
                if r == 20:
                    v = df[(df.dataset == ds) & (df.backbone == 'gcgru') & (df.h == 12) & (df.alpha == 0.1) & (df.method == m)
                           & (df.scenario == 'cluster_outage') & (df.seed < 5)].wsc.mean()
                else:
                    v = ex[(ex.dataset == ds) & (ex.h == 12) & (ex.tag == f'rate{r}') & (ex.method == m) & (ex.scenario == 'cluster_outage')].wsc.mean()
                ys.append(v * 100)
            c, mk, ls, _ = STY[m]
            ax.plot([10, 20, 30, 50], ys, color=c, marker=mk, ls=ls, ms=3.8)
        target(ax); ax.set_xticks([10, 20, 30, 50]); ax.set_ylim(0, 100); ax.grid(axis='y', color='0.88', lw=0.5)
        ax.set_xlabel('Sensors offline in cluster outage (%)')
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left')
    axes[0].set_ylabel('Worst-stratum coverage (%)')
    legend_below(fig, axes, M, 4, y=0.0); fig.tight_layout(); fig.savefig(OUT + 'fig_rates.pdf'); plt.close(fig)

# ---------- abrupt shift: daily coverage
def fig_shift():
    M = ['Std-CP', 'QR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, (ds, dn) in zip(axes, DS):
        x = ex[(ex.dataset == ds) & (ex.h == 12) & (ex.tag == 'shift') & (ex.scenario == 'random_outage')]
        n = None
        for m in M:
            d = np.array([json.loads(v) for v in x[x.method == m].daily_B4]).mean(0) * 100
            n = len(d)
            c, mk, ls, _ = STY[m]
            ax.plot(np.arange(1, n + 1), d, color=c, ls=ls, marker=mk, ms=2.2, markevery=3)
        cut = n // 2 + 0.5
        ax.axvline(cut, color='#A23B72', lw=0.9, ls='-')
        ax.text(cut + 0.4, 5, 'speeds $-20\\%$', color='#A23B72', fontsize=7)
        target(ax); ax.set_ylim(0, 100); ax.set_xlabel('Test day'); ax.grid(axis='y', color='0.88', lw=0.5)
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left')
    axes[0].set_ylabel('Coverage in $\\mathcal{B}_4$ (%)')
    legend_below(fig, axes, M, 4, y=0.0); fig.tight_layout(); fig.savefig(OUT + 'fig_shift.pdf'); plt.close(fig)

# ---------- daily coverage of B4, random outage (unchanged data)
def fig_daily():
    M = ['Std-CP', 'QR', 'GMSC+ACI', 'GMSC+ACI-CQR']
    R = '/mnt/user-data/uploads/Discover Computing Jun 2026 Journal/revision/results/results/'
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, (ds, dn), ns in zip(axes, DS, (10, 5)):
        for m in M:
            daily = []
            for s in range(ns):
                z = np.load(R + f'{ds}_gcgru_s{s}.npz')[f'random_outage|12|0.1|{m}']
                b4 = z[:, :, 3, :].sum(1); daily.append(b4[:, 1] / np.maximum(b4[:, 0], 1))
            d = np.mean(daily, 0) * 100
            c, mk, ls, _ = STY[m]
            ax.plot(np.arange(1, len(d) + 1), d, color=c, ls=ls, marker=mk, ms=2.2, markevery=3)
        target(ax); ax.set_ylim(0, 100); ax.set_xlabel('Test day'); ax.grid(axis='y', color='0.88', lw=0.5)
        ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left')
    axes[0].set_ylabel('Coverage in $\\mathcal{B}_4$ (%)')
    legend_below(fig, axes, M, 4, y=0.0); fig.tight_layout(); fig.savefig(OUT + 'fig_daily_b4.pdf'); plt.close(fig)

# ---------- ablation forest plot
def fig_ablation():
    ci = pd.read_csv('/home/claude/analysis/ablation_ci.csv')
    order = [('Augmented calibration', 'Augmentation\n(unstratified)'), ('Stratification, static', 'Stratification\n(static)'),
             ('Online adaptation', 'Online\nadaptation'), ('Stratification + adaptation', 'Stratification\n+ adaptation'),
             ('Graph vs own statistic (static)', 'Graph vs own\n(static)'), ('Graph vs own statistic (adaptive)', 'Graph vs own\n(adaptive)'),
             ('Stratification + adaptation, residual', 'Stratification +\nadaptation, residual')]
    SCS = [('burst', 'Burst', 's', '#E69F00'), ('random_outage', 'Random outage', 'o', '#0072B2'), ('cluster_outage', 'Cluster outage', 'D', '#009E73')]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True)
    for ax, (ds, dn) in zip(axes, DS):
        for i, (key, _) in enumerate(order):
            for j, (sc, _, mk, c) in enumerate(SCS):
                r = ci[(ci.component == key) & (ci.dataset == ds) & (ci.scenario == sc)].iloc[0]
                y = i + (j - 1) * 0.22
                ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.1)
                ax.plot(r['diff'], y, marker=mk, color=c, ms=3.4, mec='white', mew=0.4)
        ax.axvline(0, color='black', lw=0.7)
        ax.set_xscale('symlog', linthresh=2); ax.set_xlim(-6, 80)
        ax.set_xticks([-5, 0, 2, 10, 50]); ax.set_xticklabels(['$-5$', '0', '2', '10', '50'])
        ax.grid(axis='x', color='0.9', lw=0.5); ax.set_title(f'({"ab"[DS.index((ds, dn))]}) {dn}', loc='left')
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([o[1] for o in order], fontsize=6.8)
    axes[0].invert_yaxis()
    hs = [Line2D([], [], color=c, marker=mk, ms=3.8, lw=1.1) for _, _, mk, c in SCS]
    fig.supxlabel('Paired change in worst-stratum coverage (percentage points, symmetric log scale)', fontsize=8, x=0.6)
    fig.legend(hs, [n for _, n, _, _ in SCS], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.6, 0.0))
    fig.tight_layout(); fig.savefig(OUT + 'fig_ablation.pdf'); plt.close(fig)

for f in (fig_wsc, fig_strata, fig_reliability, fig_rates, fig_shift, fig_daily, fig_ablation):
    f()
print('done')
