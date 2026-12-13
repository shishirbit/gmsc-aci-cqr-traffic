"""Additional experiments requested in the second round of the revision.

Reuses the trained models of run.py (nothing is retrained) and writes
results/extra/<dataset>_s<seed>.npz/.json and results/extra/<dataset>_data.json.

  rate   : burst, random and cluster outages at 10 %, 30 % and 50 % of readings (20 % is in the main runs)
  shift  : abrupt drop of all speeds by 20 % from the middle of the test period
  zero   : alternative mask rule in which an isolated zero speed (one step, observed neighbours)
           is a genuine reading rather than a missing one
  data   : missingness statistics of each split, including the calibration period

  python extra.py --dataset metr-la --data DIR --graph ../graphs/adj_mx.pkl --out ../results --seeds 0 1 2 3 4
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

import conformal as C
import data as D
import forecast as F
import run as R

H_ALL = (3, 6, 12)
ALPHA = 0.10
METHODS = ['Std-CP', 'CQR', 'ACI', 'ACI-CQR aug', 'Own ACI-CQR', 'GMSC+ACI', 'GMSC+ACI-CQR']
RATES = (0.1, 0.3, 0.5)
OUTAGES = ('burst', 'random_outage', 'cluster_outage')
SHIFT = 0.8


def isolated_zeros(X):
    """Zero readings whose previous and next readings are both non-zero."""
    z = X == 0
    iso = np.zeros_like(z)
    iso[1:-1] = z[1:-1] & ~z[:-2] & ~z[2:]
    return iso


def run_lengths(z):
    """Lengths of consecutive zero runs, pooled over sensors."""
    out = []
    for col in z.T:
        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
        out.append(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
    return np.concatenate(out)


def data_stats(d):
    z = d.X == 0
    stats = {}
    for split, (lo, hi) in d.bounds.items():
        stats[split] = dict(steps=int(hi - lo), readings=int((hi - lo) * d.N),
                            zero_readings=int(z[lo:hi].sum()), zero_fraction=float(z[lo:hi].mean()))
    cal_o = d.origins('cal')
    for h in H_ALL:
        tgt = cal_o + h
        stats['cal'][f'targets_h{h}'] = int(tgt.size * d.N)
        stats['cal'][f'missing_targets_h{h}'] = int(z[tgt].sum())
    stats['windows'] = {s: int(len(d.origins(s))) for s in ('train', 'val', 'cal', 'test')}
    rl = run_lengths(z)
    stats['zero_runs'] = dict(count=int(rl.size), single_step=int((rl == 1).sum()),
                              steps_in_runs_ge_12=int(rl[rl >= 12].sum()), steps_total=int(rl.sum()),
                              median=float(np.median(rl)) if rl.size else 0.0,
                              p90=float(np.percentile(rl, 90)) if rl.size else 0.0)
    iso = isolated_zeros(d.X)
    stats['isolated_zeros'] = dict(count=int(iso.sum()), share_of_zeros=float(iso.sum() / max(z.sum(), 1)))
    return stats


def variant(d, X=None, M=None):
    """Copy of the data with new speeds or mask; mean and scale stay those the models were trained with."""
    v = copy.copy(d)
    if X is not None:
        v.X = X
    if M is not None:
        v.M = M
    return v


def calibrate(d, ten, models, params, cal_o, seed):
    """Score banks per horizon, always built at the standard 20 % failure rate."""
    rate, D.RATE = D.RATE, 0.2
    cal = [R.Block(d, ten, models, cal_o, s, seed) for s in D.CAL_SCENARIOS]
    banks = {h: (R.build_banks(d, cal, h, ALPHA, params), R.build_banks(d, cal, h, ALPHA, params, augmented=False))
             for h in H_ALL}
    D.RATE = rate
    return banks


def evaluate(d, ten, models, params, banks, test_o, scen, seed, tag, store, meta):
    blk = R.Block(d, ten, models, test_o, scen, seed + 500)
    groups = C.stratum(blk.g(0.5), C.EDGES)
    day = d.day[test_o] - d.day[test_o][0]
    hour = d.tod[test_o] // 12
    peak = (((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19))).astype(int)
    lo_i, hi_i = R.QPAIR[ALPHA]
    for h in H_ALL:
        y, valid, _, p = blk.at(d, h)
        rows = list(R.intervals(d, blk, *banks[h], h, ALPHA, params, METHODS))
        rows.append(('QR', p['qr'][..., lo_i], p['qr'][..., hi_i], None))
        for name, lo, hi, info in rows:
            cells, onset, _ = C.summarise(lo, hi, y, valid, groups, day, peak, blk.onset, ALPHA, int(day.max()) + 1)
            key = f'{tag}|{scen}|{h}|{ALPHA}|{name}'
            store[key], store[key + '|onset'] = cells, onset
            if info:
                meta['info'][key] = info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['metr-la', 'pems-bay'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--graph', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out = Path(args.out) / 'extra'
    out.mkdir(parents=True, exist_ok=True)
    d = D.Data(Path(args.data) / f'{args.dataset.upper()}.csv', args.graph)
    params = json.loads((Path(args.out) / f'{args.dataset}_params.json').read_text())
    sp = out / f'{args.dataset}_data.json'
    if not sp.exists():
        sp.write_text(json.dumps(data_stats(d), indent=1))
    cal_o, test_o = d.origins('cal'), d.origins('test')

    # abrupt shift: every speed in the second half of the test period drops by 20 %
    lo, hi = d.bounds['test']
    cut = lo + (hi - lo) // 2
    Xs = d.X.copy()
    Xs[cut:] *= SHIFT
    d_shift = variant(d, X=Xs)
    # zero rule: isolated zeros are genuine readings
    Mz = d.M.copy()
    Mz[isolated_zeros(d.X)] = 1
    d_zero = variant(d, M=Mz)

    args.backbone, args.epochs, args.batch, args.stride = 'gcgru', 30, 64, 1
    for seed in args.seeds:
        path = out / f'{args.dataset}_s{seed}.npz'
        if path.exists():
            continue
        t0 = time.time()
        ten = F.Tensors(d)
        models = R.load_models(d, ten, args, seed, ('point', 'qr'))
        store, meta = {}, {'info': {}, 'shift_cut_test_step': int(cut - lo), 'seed': seed}
        banks = calibrate(d, ten, models, params, cal_o, seed)
        for rate in RATES:
            D.RATE = rate
            for scen in OUTAGES:
                evaluate(d, ten, models, params, banks, test_o, scen, seed, f'rate{int(rate * 100)}', store, meta)
            print(f'  {args.dataset} s{seed} rate {rate} done {time.time() - t0:.0f}s', flush=True)
        D.RATE = 0.2
        ten_s = F.Tensors(d_shift)            # the shift starts after the calibration period: same banks
        for scen in ('clean', 'random_outage'):
            evaluate(d_shift, ten_s, models, params, banks, test_o, scen, seed, 'shift', store, meta)
        print(f'  {args.dataset} s{seed} shift done {time.time() - t0:.0f}s', flush=True)
        ten_z = F.Tensors(d_zero)             # the zero rule also changes calibration data: new banks
        banks_z = calibrate(d_zero, ten_z, models, params, cal_o, seed)
        for scen in ('clean', 'random_outage'):
            evaluate(d_zero, ten_z, models, params, banks_z, test_o, scen, seed, 'zero', store, meta)
        print(f'  {args.dataset} s{seed} zero-rule done {time.time() - t0:.0f}s', flush=True)
        np.savez_compressed(path, **store)
        path.with_suffix('.json').write_text(json.dumps(meta))


if __name__ == '__main__':
    main()
