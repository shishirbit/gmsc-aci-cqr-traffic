"""Training and batched inference for one backbone / head / seed."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from models import BACKBONES

DEV = 'cuda'
QUANTILES = (0.025, 0.05, 0.10, 0.90, 0.95, 0.975)     # one pair per alpha in {0.05, 0.10, 0.20}


class Tensors:
    def __init__(self, d):
        t = lambda a: torch.as_tensor(a, device=DEV)
        self.X, self.M = t(d.X), t(d.M)
        self.tod, self.dow = t(d.tod), t(d.dow)
        self.mu, self.sd = d.mu, d.sd

    def batch(self, origins, keep=None, win_keep=None):
        """origins: (B,) last input index. keep: (T,N) mask. win_keep: (B,N) per-window mask."""
        past = origins[:, None] + torch.arange(1 - D.L, 1, device=DEV)
        fut = origins[:, None] + torch.arange(1, D.H + 1, device=DEV)
        m = self.M[past]
        if keep is not None:
            m = m * keep[past]
        if win_keep is not None:
            m = m * win_keep[:, None, :]
        x = (self.X[past] - self.mu) / self.sd * m
        return x, m, self.tod[past], self.dow[past], self.X[fut], self.M[fut]


def loss_fn(out, y, ym, mu, sd, quantile):
    pred = out * sd + mu
    if quantile:
        q = torch.tensor(QUANTILES, device=DEV)
        diff = y[..., None] - pred
        per = torch.maximum(q * diff, (q - 1) * diff).sum(-1)
    else:
        per = F.huber_loss(pred[..., 0], y, reduction='none', delta=5.0)
    return (per * ym).sum() / ym.sum().clamp(min=1)


def build(d, backbone, head, seed):
    torch.manual_seed(seed)
    out = len(QUANTILES) if head == 'qr' else 1
    kwargs = dict(drop=0.2) if head == 'drop' else {}
    return BACKBONES[backbone](d, out=out, **kwargs).to(DEV)


def train(d, ten, backbone, head, seed, ckpt, epochs=30, batch=64, stride=1, patience=8):
    """Trains with entry-wise missingness augmentation; keeps the best validation epoch."""
    ckpt = Path(ckpt)
    model = build(d, backbone, head, seed)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEV))
        return model.eval()
    lr = 1e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    lo, hi = d.bounds['train']
    tr = torch.arange(lo + D.L - 1, hi - D.H, stride, device=DEV)
    va = torch.as_tensor(d.origins('val'), device=DEV)[::3]
    best, bad, log, t0 = float('inf'), 0, [], time.time()
    part = ckpt.with_suffix('.part')
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        total, n = 0.0, 0
        for i in range(0, len(perm), batch):
            x, m, tod, dow, y, ym = ten.batch(perm[i:i + batch])
            p = float(rng.choice([0.0, 0.1, 0.2, 0.3]))
            drop = (torch.rand_like(m) >= p).float()
            loss = loss_fn(model(x * drop, m * drop, tod, dow), y, ym, d.mu, d.sd, head == 'qr')
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
            n += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vals = []
            for i in range(0, len(va), batch):
                x, m, tod, dow, y, ym = ten.batch(va[i:i + batch])
                vals.append(loss_fn(model(x, m, tod, dow), y, ym, d.mu, d.sd, head == 'qr').item())
        v = float(np.mean(vals))
        log.append(dict(epoch=ep + 1, train=total / n, val=v, seconds=time.time() - t0))
        print(f'  {backbone}-{head} s{seed} ep{ep + 1} train {total / n:.4f} val {v:.4f} '
              f'{time.time() - t0:.0f}s', flush=True)
        if v < best:
            best, bad = v, 0
            torch.save(model.state_dict(), part)
        else:
            bad += 1
            if bad >= patience:
                break
    ckpt.with_suffix('.json').write_text(json.dumps(log))
    part.replace(ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=DEV))
    return model.eval()


@torch.no_grad()
def predict(ten, model, origins, keep=None, win_keep=None, horizons=(3, 6, 12), batch=64):
    """Returns (n_windows, len(horizons), N, C) in mph, on the CPU."""
    origins = torch.as_tensor(origins, device=DEV)
    idx = [h - 1 for h in horizons]
    out = []
    for i in range(0, len(origins), batch):
        wk = None if win_keep is None else torch.as_tensor(win_keep[i:i + batch], device=DEV)
        k = None if keep is None else torch.as_tensor(keep, device=DEV)
        x, m, tod, dow, _, _ = ten.batch(origins[i:i + batch], k, wk)
        out.append((model(x, m, tod, dow)[:, idx] * ten.sd + ten.mu).cpu().numpy())
    return np.concatenate(out)
