"""Experiment driver. Every stage is resumable: finished files are skipped.

  python run.py select  --dataset metr-la --data DIR --graph adj_mx.pkl --out DIR
  python run.py eval    ... --backbone gcgru --seeds 0 1 2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import conformal as C
import data as D
import forecast as F

HORIZONS = (3, 6, 12)
ALPHAS = (0.10, 0.05, 0.20)
QPAIR = {0.05: (0, 5), 0.10: (1, 4), 0.20: (2, 3)}
DEFAULTS = dict(lam=0.5, gamma=0.005, edges=C.EDGES)


def window_mask(d, origins, keep, win_keep):
    """(n, L, N) input observation mask for the given origins."""
    past = origins[:, None] + np.arange(1 - D.L, 1)
    m = d.M[past].astype(bool)
    if keep is not None:
        m &= keep[past].astype(bool)
    if win_keep is not None:
        m &= win_keep[:, None, :].astype(bool)
    return m


def scenario_inputs(d, origins, scenario, seed):
    keep = win = None
    if scenario == 'window_block':
        win = D.window_block(len(origins), d.N, seed)
    elif scenario != 'clean':
        keep = D.failure_mask(d, scenario, seed)
    return keep, win


class Block:
    """Predictions and missingness information for one split under one scenario."""

    def __init__(self, d, ten, models, origins, scenario, seed):
        keep, win = scenario_inputs(d, origins, scenario, seed)
        m = window_mask(d, origins, keep, win)
        self.origins, self.keep, self.win = origins, keep, win
        self.own = (1 - m.mean(1)).astype(np.float32)
        self.nbr = (self.own @ d.A_nb.T).astype(np.float32)
        self.pred = {name: F.predict(ten, mod, origins, keep, win, HORIZONS)
                     for name, mod in models.items()}
        # a sensor is at outage onset if its input has gone dark within the last hour
        dark_now = ~m[:, -1] & ~m[:, -3]
        self.onset = dark_now & m[:, 0]

    def at(self, d, h):
        hi = HORIZONS.index(h)
        tgt = self.origins + h
        y = d.X[tgt]
        valid = d.M[tgt] > 0
        feedback = valid.copy()                  # online methods see only unmasked targets
        if self.keep is not None:
            feedback &= self.keep[tgt] > 0
        if self.win is not None:
            feedback &= self.win > 0
        return y, valid, feedback, {k: v[:, hi] for k, v in self.pred.items()}

    def g(self, lam):
        return (1 - lam) * self.own + lam * self.nbr


def build_banks(d, cal, h, alpha, params, augmented=True):
    """Score banks for the four stratification choices, residual and CQR scores."""
    lo_i, hi_i = QPAIR[alpha]
    res, cqr, g_graph, g_own = [], [], [], []
    for blk in (cal if augmented else cal[:1]):
        y, valid, _, p = blk.at(d, h)
        res.append(np.abs(y - p['point'][..., 0])[valid])
        q = p['qr']
        cqr.append(np.maximum(q[..., lo_i] - y, y - q[..., hi_i])[valid])
        g_graph.append(blk.g(params['lam'])[valid])
        g_own.append(blk.own[valid])
    res, cqr, g_graph, g_own = map(np.concatenate, (res, cqr, g_graph, g_own))
    out = {}
    for strat, g in (('none', None), ('own', g_own), ('graph', g_graph)):
        k = np.zeros(len(res), int) if g is None else C.stratum(g, params['edges'])
        K = 1 if g is None else len(params['edges']) + 1
        out[strat, 'res'] = C.banks(res, k, K)
        out[strat, 'cqr'] = C.banks(cqr, k, K)
    return out


def test_strata(blk, strat, params):
    if strat == 'none':
        return np.zeros(blk.own.shape, int)
    return C.stratum(blk.g(params['lam']) if strat == 'graph' else blk.own, params['edges'])


# name: (stratification, score, online?, augmented calibration?)
CONFORMAL = {
    'Std-CP':            ('none', 'res', False, False),
    'CQR':               ('none', 'cqr', False, False),
    'Std-CP aug':        ('none', 'res', False, True),
    'CQR aug':           ('none', 'cqr', False, True),
    'ACI':               ('none', 'res', True, False),
    'ACI aug':           ('none', 'res', True, True),
    'ACI-CQR':           ('none', 'cqr', True, False),
    'ACI-CQR aug':       ('none', 'cqr', True, True),
    'Own static':        ('own', 'cqr', False, True),
    'Graph static':      ('graph', 'cqr', False, True),
    'Own ACI-CQR':       ('own', 'cqr', True, True),
    'GMSC+ACI':          ('graph', 'res', True, True),
    'GMSC+ACI-CQR':      ('graph', 'cqr', True, True),
    'GMSC+ACI-CQR noaug': ('graph', 'cqr', True, False),
}


def intervals(d, blk, bank_aug, bank_clean, h, alpha, params, names):
    """Yields (name, lo, hi, info) for the conformal methods."""
    lo_i, hi_i = QPAIR[alpha]
    y, valid, feedback, p = blk.at(d, h)
    pt, qlo, qhi = p['point'][..., 0], p['qr'][..., lo_i], p['qr'][..., hi_i]
    scores = {'res': np.abs(y - pt), 'cqr': np.maximum(qlo - y, y - qhi)}
    for name in names:
        strat, score, online, aug = CONFORMAL[name]
        bank = (bank_aug if aug else bank_clean)[strat, score]
        k = test_strata(blk, strat, params)
        info = None
        if online:
            r, info = C.aci_radius(bank, scores[score], k, feedback, alpha, params['gamma'], h)
        else:
            r = C.static_radius(bank, k, alpha)
        base = (pt, pt) if score == 'res' else (qlo, qhi)
        yield name, base[0] - r, base[1] + r, info


def load_models(d, ten, args, seed, heads):
    ckpt = Path(args.out) / 'models'
    ckpt.mkdir(parents=True, exist_ok=True)
    return {h: F.train(d, ten, args.backbone, h, seed, ckpt / f'{args.dataset}_{args.backbone}_{h}_s{seed}.pt',
                       epochs=args.epochs, batch=args.batch, stride=args.stride)
            for h in heads}


def select(d, ten, args):
    """Choose lambda, gamma and strata edges on the validation block by Winkler score."""
    path = Path(args.out) / f'{args.dataset}_params.json'
    if path.exists():
        return json.loads(path.read_text())
    models = load_models(d, ten, args, 0, ('point', 'qr'))
    models = {'point': models['point'], 'qr': models['qr']}
    val = d.origins('val')
    first, second = val[:len(val) // 2 - D.H], val[len(val) // 2:]
    cal = [Block(d, ten, models, first, s, 1000) for s in D.CAL_SCENARIOS]
    tune = [Block(d, ten, models, second, s, 1001) for s in D.CAL_SCENARIOS]
    grid = [dict(lam=l, gamma=g, edges=e)
            for l in (0.0, 0.25, 0.5, 0.75, 1.0)
            for g in (0.001, 0.0025, 0.005, 0.01, 0.02)
            for e in ((0.25,), (0.05, 0.25, 0.50), (0.02, 0.05, 0.15))]
    rows = []
    for params in grid:
        bank = build_banks(d, cal, 12, 0.10, params)
        w, cov = [], []
        for blk in tune:
            y, valid, _, _ = blk.at(d, 12)
            (_, lo, hi, _), = intervals(d, blk, bank, bank, 12, 0.10, params, ['GMSC+ACI-CQR'])
            wink = np.clip(hi - lo, 0, None) + 20 * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))
            w.append(wink[valid].mean())
            cov.append(((y >= lo) & (y <= hi))[valid].mean())
        rows.append(dict(params, winkler=float(np.mean(w)), coverage=float(np.mean(cov))))
    (path.parent / f'{args.dataset}_grid.json').write_text(json.dumps(rows))
    best = min(rows, key=lambda r: r['winkler'])
    params = {k: best[k] for k in ('lam', 'gamma', 'edges')}
    path.write_text(json.dumps(params))
    print('selected', best)
    return params


def evaluate(d, ten, args, seed, params):
    res_dir = Path(args.out) / 'results'
    res_dir.mkdir(exist_ok=True)
    out = res_dir / f'{args.dataset}_{args.backbone}_s{seed}.npz'
    if out.exists():
        return
    main = args.backbone == 'gcgru'
    t0 = time.time()
    models = load_models(d, ten, args, seed, ('point', 'qr', 'drop') if main else ('point', 'qr'))
    drop = models.pop('drop', None)
    cal_o, test_o = d.origins('cal'), d.origins('test')
    cal = [Block(d, ten, models, cal_o, s, seed) for s in D.CAL_SCENARIOS]
    day = d.day[test_o] - d.day[test_o][0]
    n_days = int(day.max()) + 1
    hour = d.tod[test_o] // 12
    peak = (((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19))).astype(int)
    horizons = HORIZONS
    alphas = ALPHAS
    names = list(CONFORMAL) if main else ['Std-CP', 'ACI', 'GMSC+ACI', 'GMSC+ACI-CQR']
    store, meta = {}, {'params': params, 'info': {}, 'matched': {}, 'point': {}, 'seconds': {}}

    # fixed evaluation groups, identical for every method
    eval_edges, eval_lam = C.EDGES, 0.5

    banks = {(h, a): (build_banks(d, cal, h, a, params), build_banks(d, cal, h, a, params, augmented=False))
             for h in horizons for a in alphas}
    for scen in D.SCENARIOS:
        blk = Block(d, ten, models, test_o, scen, seed + 500)
        groups = C.stratum(blk.g(eval_lam), eval_edges)

        def record(name, h, a, lo, hi):
            y, valid, _, _ = blk.at(d, h)
            cells, onset, matched = C.summarise(lo, hi, y, valid, groups, day, peak, blk.onset, a, n_days)
            key = f'{scen}|{h}|{a}|{name}'
            store[key] = cells
            store[key + '|onset'] = onset
            meta['matched'][key] = matched

        for h in horizons:
            y, valid, feedback, p = blk.at(d, h)
            pt = p['point'][..., 0]
            err = np.abs(y - pt)[valid]
            meta['point'][f'{scen}|{h}'] = dict(mae=float(err.mean()), rmse=float(np.sqrt((err ** 2).mean())))
            # sliding-window baselines work on absolute point residuals
            yc, vc, fc, pc = cal[0].at(d, h)
            rc = np.where(fc, np.abs(yc - pc['point'][..., 0]), np.nan).astype(np.float32)
            rt = np.where(feedback, np.abs(y - pt), np.nan).astype(np.float32)
            rc, rt = torch.as_tensor(rc, device=F.DEV), torch.as_tensor(rt, device=F.DEV)
            for a in alphas:
                lo_i, hi_i = QPAIR[a]
                for name, lo, hi, info in intervals(d, blk, *banks[h, a], h, a, params, names):
                    record(name, h, a, lo, hi)
                    if info:
                        meta['info'][f'{scen}|{h}|{a}|{name}'] = info
                if not main:
                    continue
                q = p['qr']
                record('QR', h, a, q[..., lo_i], q[..., hi_i])
                for name, fn in (('EnbPI', C.enbpi_radius), ('SPCI', C.spci_radius)):
                    t = time.time()
                    r = fn(rc, rt, h, a).cpu().numpy()
                    meta['seconds'][name] = meta['seconds'].get(name, 0) + time.time() - t
                    record(name, h, a, pt - r, pt + r)

        if drop is not None:
            keep, win = blk.keep, blk.win
            drop.train()                                   # dropout on
            samples = np.stack([F.predict(ten, drop, test_o, keep, win, HORIZONS)[..., 0] for _ in range(20)])
            drop.eval()
            base = F.predict(ten, drop, cal_o, None, None, HORIZONS)[..., 0]
            mean, var = samples.mean(0), samples.var(0, ddof=1)
            for h in horizons:
                hi_ = HORIZONS.index(h)
                yc = d.X[cal_o + h]
                vc = d.M[cal_o + h] > 0
                noise = ((np.where(vc, yc - base[:, hi_], 0) ** 2).sum(0) / np.maximum(vc.sum(0), 1))
                sd = np.sqrt(var[:, hi_] + noise)
                for a in alphas:
                    z = {0.05: 1.95996, 0.10: 1.64485, 0.20: 1.28155}[a]
                    record('MC-Dropout', h, a, mean[:, hi_] - z * sd, mean[:, hi_] + z * sd)

        if main:
            impute_cp(d, ten, models['point'], cal_o, blk, horizons, alphas, record)
        print(f'  {args.dataset} {args.backbone} s{seed} {scen} done {time.time() - t0:.0f}s', flush=True)

    np.savez_compressed(out, **store)
    out.with_suffix('.json').write_text(json.dumps(meta))


def ensemble(d, ten, args):
    """Deep ensemble of the point models of the given seeds, plus observation-noise variance."""
    out = Path(args.out) / 'results' / f'{args.dataset}_ensemble.npz'
    if out.exists():
        return
    models = [load_models(d, ten, args, s, ('point',))['point'] for s in args.seeds]
    cal_o, test_o = d.origins('cal'), d.origins('test')
    day = d.day[test_o] - d.day[test_o][0]
    hour = d.tod[test_o] // 12
    peak = (((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19))).astype(int)
    base = np.mean([F.predict(ten, m, cal_o, None, None, HORIZONS)[..., 0] for m in models], 0)
    store, matched_w = {}, {}
    for scen in D.SCENARIOS:
        blk = Block(d, ten, {}, test_o, scen, args.seeds[0] + 500)
        preds = np.stack([F.predict(ten, m, test_o, blk.keep, blk.win, HORIZONS)[..., 0] for m in models])
        groups = C.stratum(blk.g(0.5), C.EDGES)
        for i, h in enumerate(HORIZONS):
            vc = d.M[cal_o + h] > 0
            noise = (np.where(vc, d.X[cal_o + h] - base[:, i], 0) ** 2).sum(0) / np.maximum(vc.sum(0), 1)
            mean, sd = preds[:, :, i].mean(0), np.sqrt(preds[:, :, i].var(0, ddof=1) + noise)
            y, valid = d.X[test_o + h], d.M[test_o + h] > 0
            for a, z in ((0.05, 1.95996), (0.10, 1.64485), (0.20, 1.28155)):
                cells, onset, matched = C.summarise(mean - z * sd, mean + z * sd, y, valid, groups,
                                                    day, peak, blk.onset, a, int(day.max()) + 1)
                key = f'{scen}|{h}|{a}|Deep ensemble'
                store[key], store[key + '|onset'], matched_w[key] = cells, onset, matched
        print(f'  {args.dataset} ensemble {scen} done', flush=True)
    np.savez_compressed(out, **store)
    out.with_suffix('.json').write_text(json.dumps(dict(matched=matched_w)))


@torch.no_grad()
def impute_cp(d, ten, model, cal_o, blk, horizons, alphas, record):
    """Linear interpolation inside the input window (past values only), mask set to ones, split CP."""
    def run(origins, keep, win):
        out = []
        idx = [HORIZONS.index(h) for h in horizons]
        o = torch.as_tensor(origins, device=F.DEV)
        k = None if keep is None else torch.as_tensor(keep, device=F.DEV)
        for i in range(0, len(o), 128):
            w = None if win is None else torch.as_tensor(win[i:i + 128], device=F.DEV)
            x, m, tod, dow, _, _ = ten.batch(o[i:i + 128], k, w)
            pos = torch.arange(D.L, device=F.DEV)[None, :, None].expand_as(m)
            seen = m > 0
            prev = torch.where(seen, pos, -1).cummax(1).values
            nxt = torch.where(seen, pos, D.L).flip(1).cummin(1).values.flip(1)
            left = x.gather(1, prev.clamp(0, D.L - 1))
            right = x.gather(1, nxt.clamp(0, D.L - 1))
            frac = (pos - prev) / (nxt - prev).clamp(min=1)
            filled = torch.where(prev < 0, right, torch.where(nxt >= D.L, left, left + frac * (right - left)))
            filled = torch.where((prev < 0) & (nxt >= D.L), 0.0, filled)      # nothing seen: training mean
            filled = torch.where(seen, x, filled)
            pred = model(filled, torch.ones_like(m), tod, dow)
            out.append((pred[:, [h - 1 for h in horizons], :, 0] * ten.sd + ten.mu).cpu().numpy())
        return np.concatenate(out)

    cache = impute_cp.__dict__.setdefault('cal', {})
    key = (id(model), len(cal_o))
    if key not in cache:
        cache[key] = run(cal_o, None, None)
    pc, pt = cache[key], run(blk.origins, blk.keep, blk.win)
    for hi_, h in enumerate(horizons):
        tgt = cal_o + h
        scores = np.sort(np.abs(d.X[tgt] - pc[:, hi_])[d.M[tgt] > 0])
        for a in alphas:
            q = C.quantile(scores, a)
            record('Impute-then-CP', h, a, pt[:, hi_] - q, pt[:, hi_] + q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['select', 'eval', 'ensemble'])
    ap.add_argument('--dataset', required=True, choices=['metr-la', 'pems-bay'])
    ap.add_argument('--data', required=True, help='folder with METR-LA.csv / PEMS-BAY.csv')
    ap.add_argument('--graph', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--backbone', default='gcgru')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--stride', type=int, default=1)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    d = D.Data(Path(args.data) / f'{args.dataset.upper()}.csv', args.graph)
    ten = F.Tensors(d)
    if args.stage == 'select':
        select(d, ten, args)
        return
    if args.stage == 'ensemble':
        (Path(args.out) / 'results').mkdir(exist_ok=True)
        ensemble(d, ten, args)
        return
    ppath = Path(args.out) / f'{args.dataset}_params.json'
    params = json.loads(ppath.read_text()) if ppath.exists() else DEFAULTS
    for seed in args.seeds:
        evaluate(d, ten, args, seed, params)


if __name__ == '__main__':
    main()
