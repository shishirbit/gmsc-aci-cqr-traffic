"""Data loading, chronological splits, road graph and sensor-failure masks."""
import pickle

import numpy as np
import pandas as pd

L = 12                       # input window (1 h)
H = 12                       # forecast horizon (1 h)
DAY = 288                    # 5-minute steps per day
SPLITS = (0.6, 0.7, 0.8)     # train | validation | calibration | test


class Data:
    def __init__(self, csv, graph):
        df = pd.read_csv(csv, index_col=0)
        self.X = df.values.astype(np.float32)
        self.T, self.N = self.X.shape
        self.M = (self.X > 0).astype(np.float32)          # zero speed = missing
        stamps = pd.to_datetime(df.index)
        self.tod = ((stamps.hour * 60 + stamps.minute) // 5).to_numpy().astype(np.int64)
        self.dow = stamps.dayofweek.to_numpy().astype(np.int64)
        self.day = ((stamps - stamps[0]).days).to_numpy().astype(np.int64)
        a, b, c = (int(self.T * s) for s in SPLITS)
        self.bounds = dict(train=(0, a), val=(a, b), cal=(b, c), test=(c, self.T))
        obs = self.X[:a][self.M[:a] > 0]
        self.mu, self.sd = float(obs.mean()), float(obs.std())
        self.A = load_graph(graph, self.N)
        self.A_hat = row_norm(self.A + np.eye(self.N, dtype=np.float32))
        off = self.A.copy()
        np.fill_diagonal(off, 0)
        self.A_nb = row_norm(off)

    def origins(self, split):
        """Index of the last input step of every window whose targets stay inside the split."""
        lo, hi = self.bounds[split]
        return np.arange(lo + L - 1, hi - H)


def row_norm(A):
    return (A / np.clip(A.sum(1, keepdims=True), 1e-8, None)).astype(np.float32)


class _SafeUnpickler(pickle.Unpickler):
    """The DCRNN graph files are pickles; allow only the types they need."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy', 'ndarray'), ('numpy', 'dtype'), ('_codecs', 'encode'),
               ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'blocked {module}.{name}')
        return super().find_class(module, name)


def load_graph(path, n):
    if str(path).endswith('.npy'):
        A = np.load(path)
    else:
        with open(path, 'rb') as f:
            A = _SafeUnpickler(f, encoding='latin1').load()[2]
    A = np.asarray(A, dtype=np.float32)
    assert A.shape == (n, n), f'graph is {A.shape}, data has {n} sensors'
    return A


# ── Failure scenarios ────────────────────────────────────────────────────
# Every scenario except 'window_block' is drawn once on the (time, sensor)
# grid, so overlapping windows see the same failures.
SCENARIOS = ['clean', 'mcar20', 'mcar40', 'window_block', 'burst', 'random_outage', 'cluster_outage']
CAL_SCENARIOS = ['clean', 'mcar20', 'mcar40', 'window_block']   # used to build score banks
RATE = 0.2


def cluster(A, size, rng):
    """Connected set of sensors grown breadth-first on the road graph."""
    und = (A + A.T) > 0
    chosen, frontier, free = [], [], np.ones(len(A), bool)
    while len(chosen) < size:
        if not frontier:
            frontier = [int(rng.choice(np.flatnonzero(free)))]
            free[frontier[0]] = False
        node = frontier.pop(0)
        chosen.append(node)
        for j in rng.permutation(np.flatnonzero(und[node] & free)):
            free[j] = False
            frontier.append(int(j))
    return np.array(chosen)


def failure_mask(data, scenario, seed):
    """(T, N) array, 0 where an injected failure hides the reading."""
    T, N = data.T, data.N
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    keep = np.ones((T, N), np.float32)
    if scenario.startswith('mcar'):
        keep = (rng.random((T, N)) >= int(scenario[4:]) / 100).astype(np.float32)
    elif scenario == 'burst':
        # two-state Markov chain per sensor: mean burst 1 h, long-run missing rate 20 %
        stop, start = 1 / 12, (1 / 12) * RATE / (1 - RATE)
        down = rng.random(N) < RATE
        for t in range(T):
            u = rng.random(N)
            down = np.where(down, u >= stop, u < start)
            keep[t] = ~down
    elif scenario.endswith('outage'):
        t = 0
        while t < T:                       # episodes of 2 h to 24 h, back to back
            dur = int(rng.integers(24, 289))
            size = int(RATE * N)
            dead = (cluster(data.A, size, rng) if scenario == 'cluster_outage'
                    else rng.choice(N, size, replace=False))
            keep[t:t + dur, dead] = 0
            t += dur
    return keep


def window_block(n_windows, N, seed):
    """The submitted manuscript's scenario: 20 % of sensors, redrawn for every window."""
    rng = np.random.default_rng([seed, 99])
    keep = np.ones((n_windows, N), np.float32)
    for i in range(n_windows):
        keep[i, rng.choice(N, int(RATE * N), replace=False)] = 0
    return keep
