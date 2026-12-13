"""Calibration, causal online adaptation and metrics.

Timing: a forecast issued at origin t for t+h is scored only at origin t+h or later.
All sensors at one origin use the same state; their feedback is applied together.
Feedback exists only for targets that are observed under the failure mask.
"""
import numpy as np
import torch

BIG = 150.0                      # mph: radius that covers every possible speed
EDGES = (0.05, 0.25, 0.50)


def stratum(g, edges):
    return np.digitize(g, edges)             # last stratum includes g = 1


def banks(scores, strata, K):
    return [np.sort(scores[strata == k]) for k in range(K)]


def quantile(bank, a):
    """Conformal quantile. a <= 0 gives a full interval, a >= 1 an empty one."""
    n = len(bank)
    if a <= 0 or n == 0:
        return BIG
    if a >= 1:
        return -BIG
    k = int(np.ceil((n + 1) * (1 - a)))
    return BIG if k > n else float(bank[k - 1])


def static_radius(bank_list, k, alpha):
    q = np.array([quantile(b, alpha) for b in bank_list], np.float32)
    return q[k]


def aci_radius(bank_list, scores, k, feedback, alpha, gamma, delay):
    """scores, k, feedback: (n_origins, N). Returns radius (n_origins, N) and the final levels."""
    n, N = scores.shape
    K = len(bank_list)
    a = np.full(K, alpha)
    q = np.zeros((n, K), np.float32)
    updates = np.zeros(K, int)
    miss_sum = np.zeros(K)
    r = np.empty((n, N), np.float32)
    for i in range(n):
        j = i - delay                        # newest forecast whose target is now observed
        if j >= 0:
            fb = feedback[j]
            kj = k[j][fb]
            if kj.size:
                miss = scores[j][fb] > q[j][kj]
                cnt = np.bincount(kj, minlength=K)
                err = np.bincount(kj, weights=miss, minlength=K)
                seen = cnt > 0
                rate = err[seen] / cnt[seen]
                a[seen] += gamma * (alpha - rate)
                updates[seen] += 1
                miss_sum[seen] += rate
        q[i] = [quantile(bank_list[s], a[s]) for s in range(K)]
        r[i] = q[i][k[i]]
    return r, dict(updates=updates.tolist(), mean_miss=(miss_sum / np.maximum(updates, 1)).tolist(),
                   alpha_end=a.tolist())


# ── Sliding-window baselines (GPU) ───────────────────────────────────────
def _history(res_cal, res_test, delay, W):
    """For every test origin i, the W residuals ending at origin i - delay. (n, N, W)"""
    full = torch.cat([res_cal[-(W + delay):], res_test])
    return full.unfold(0, W, 1)[1:len(res_test) + 1]


def enbpi_radius(res_cal, res_test, delay, alpha, W=288):
    """res_*: (n, N) absolute residuals with NaN where no feedback exists."""
    hist = _history(res_cal, res_test, delay, W)
    out = [torch.nanquantile(hist[i:i + 128], 1 - alpha, dim=-1) for i in range(0, len(hist), 128)]
    return torch.nan_to_num(torch.cat(out), nan=BIG)


def spci_radius(res_cal, res_test, delay, alpha, w=12, steps=600):
    """Linear quantile regression of the current residual on the last w available residuals."""
    fill = torch.nan_to_num(res_cal.nanmean(0), nan=float(res_cal.nanmean()))
    fc = torch.where(torch.isnan(res_cal), fill, res_cal)
    ft = torch.where(torch.isnan(res_test), fill, res_test)
    n_cal = len(res_cal)
    Xc = fc.unfold(0, w, 1)[:n_cal - w - delay + 1].reshape(-1, w) / 10
    yc = res_cal[w + delay - 1:].reshape(-1)
    ok = ~torch.isnan(yc)
    Xc, yc = Xc[ok], yc[ok]
    beta = torch.zeros(w + 1, device=Xc.device)
    beta[-1] = torch.quantile(yc[::max(1, len(yc) // 100000)], 1 - alpha)
    beta.requires_grad_(True)
    opt = torch.optim.Adam([beta], lr=0.05)
    gen = torch.Generator(device=Xc.device).manual_seed(0)
    for _ in range(steps):
        i = torch.randint(0, len(yc), (8192,), device=Xc.device, generator=gen)
        d = yc[i] - (Xc[i] @ beta[:-1] + beta[-1])
        loss = torch.maximum((1 - alpha) * d, -alpha * d).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hist = _history(fc, ft, delay, w)
        return torch.cat([hist[i:i + 512] @ beta[:-1] / 10 + beta[-1]
                          for i in range(0, len(hist), 512)])


# ── Metrics ──────────────────────────────────────────────────────────────
def summarise(lo, hi, y, valid, groups, day, peak, onset, alpha, n_days):
    """Sums (not means) so that any subgroup or bootstrap can be formed later.

    Returns cells[day, peak, stratum, (n, covered, width, winkler)], onset sums and the
    width the method would need for exactly 1 - alpha coverage on this test set.
    """
    covered = ((y >= lo) & (y <= hi))
    width = np.clip(hi - lo, 0, None)
    wink = width + (2 / alpha) * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))
    code = ((day[:, None] * 2 + peak[:, None]) * 4 + groups)[valid]
    size = n_days * 2 * 4
    cells = np.stack([np.bincount(code, weights=w, minlength=size) for w in
                      (np.ones(len(code)), covered[valid], width[valid], wink[valid])], -1)
    sel = valid & onset
    onset_sum = np.array([sel.sum(), covered[sel].sum(), width[sel].sum(), wink[sel].sum()], float)
    excess = np.maximum(lo - y, y - hi)[valid]
    matched = float(width[valid].mean() + 2 * np.quantile(excess, 1 - alpha))
    return cells.reshape(n_days, 2, 4, 4).astype(np.float64), onset_sum, matched
