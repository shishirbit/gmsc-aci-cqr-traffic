"""Forecasting backbones. Common signature: forward(x, m, tod, dow) -> (B, H, N, C).

x, m  : (B, L, N) normalised speed and observation mask
C     : 1 for a point model, 6 for a quantile model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import H, L


class GCGRU(nn.Module):
    def __init__(self, d, out=1, hidden=64, drop=0.0):
        super().__init__()
        self.h, self.out = hidden, out
        self.register_buffer('A', torch.tensor(d.A_hat))
        self.inp = nn.Linear(2, hidden)
        self.gru = nn.GRUCell(2 * hidden, hidden)
        self.head = nn.Linear(hidden, H * out)
        self.do = nn.Dropout(drop)

    def forward(self, x, m, tod=None, dow=None):
        B, _, N = x.shape
        h = x.new_zeros(B * N, self.h)
        for t in range(L):
            f = self.inp(torch.stack([x[:, t], m[:, t]], -1))
            g = torch.einsum('ij,bjh->bih', self.A, f)
            h = self.gru(self.do(torch.cat([f, g], -1)).reshape(B * N, -1), h)
        y = self.head(self.do(h)).reshape(B, N, H, self.out)
        return y.permute(0, 2, 1, 3)


# ── DCRNN: diffusion-convolution GRU, encoder-decoder ────────────────────
class DiffConv(nn.Module):
    def __init__(self, n_in, n_out, K=2, n_supports=2):
        super().__init__()
        self.K = K
        self.lin = nn.Linear(n_in * (1 + K * n_supports), n_out)

    def forward(self, x, supports):
        terms = [x]
        for S in supports:
            z = x
            for _ in range(self.K):
                z = torch.einsum('ij,bjf->bif', S, z)
                terms.append(z)
        return self.lin(torch.cat(terms, -1))


class DCGRUCell(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.gate = DiffConv(n_in + hidden, 2 * hidden)
        self.cand = DiffConv(n_in + hidden, hidden)

    def forward(self, x, h, supports):
        r, u = torch.sigmoid(self.gate(torch.cat([x, h], -1), supports)).chunk(2, -1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), supports))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    def __init__(self, d, out=1, hidden=64):
        super().__init__()
        A = torch.tensor(d.A)
        for name, S in (('fwd', A), ('bwd', A.T)):
            self.register_buffer(name, S / S.sum(1, keepdim=True).clamp(min=1e-8))
        self.h, self.out = hidden, out
        self.enc = DCGRUCell(2, hidden)
        self.dec = DCGRUCell(1, hidden)
        self.proj = nn.Linear(hidden, out)

    def forward(self, x, m, tod=None, dow=None):
        B, _, N = x.shape
        S = (self.fwd, self.bwd)
        h = x.new_zeros(B, N, self.h)
        for t in range(L):
            h = self.enc(torch.stack([x[:, t], m[:, t]], -1), h, S)
        prev, ys = x.new_zeros(B, N, 1), []
        for _ in range(H):
            h = self.dec(prev, h, S)
            y = self.proj(h)
            ys.append(y)
            prev = y.mean(-1, keepdim=True)
        return torch.stack(ys, 1)


# ── Graph WaveNet ────────────────────────────────────────────────────────
class GraphWaveNet(nn.Module):
    def __init__(self, d, out=1, ch=32, skip=256):
        super().__init__()
        A = torch.tensor(d.A)
        for name, S in (('fwd', A), ('bwd', A.T)):
            self.register_buffer(name, S / S.sum(1, keepdim=True).clamp(min=1e-8))
        self.out = out
        self.e1 = nn.Parameter(torch.randn(d.N, 10))
        self.e2 = nn.Parameter(torch.randn(10, d.N))
        self.start = nn.Conv2d(2, ch, 1)
        self.dil = [1, 2, 1, 2, 1, 2, 1, 2]
        self.conv = nn.ModuleList(nn.Conv2d(ch, 2 * ch, (1, 2), dilation=(1, k)) for k in self.dil)
        self.gc = nn.ModuleList(nn.Conv2d(7 * ch, ch, 1) for _ in self.dil)
        self.sk = nn.ModuleList(nn.Conv2d(ch, skip, 1) for _ in self.dil)
        self.bn = nn.ModuleList(nn.BatchNorm2d(ch) for _ in self.dil)
        self.end1 = nn.Conv2d(skip, 512, 1)
        self.end2 = nn.Conv2d(512, H * out, 1)

    def forward(self, x, m, tod=None, dow=None):
        z = self.start(torch.stack([x, m], 1).transpose(2, 3))      # (B, ch, N, L)
        supports = (self.fwd, self.bwd, F.softmax(F.relu(self.e1 @ self.e2), 1))
        total = 0
        for k, conv, gc, sk, bn in zip(self.dil, self.conv, self.gc, self.sk, self.bn):
            res = z
            f, g = conv(F.pad(z, (k, 0))).chunk(2, 1)               # causal
            h = torch.tanh(f) * torch.sigmoid(g)
            total = total + sk(h)
            terms = [h]
            for S in supports:
                v = h
                for _ in range(2):
                    v = torch.einsum('ij,bcjt->bcit', S, v)
                    terms.append(v)
            z = bn(gc(torch.cat(terms, 1)) + res)
        y = self.end2(F.relu(self.end1(F.relu(total[..., -1:]))))   # (B, H*C, N, 1)
        B, _, N, _ = y.shape
        return y.reshape(B, H, self.out, N).permute(0, 1, 3, 2)


# ── STAEformer ───────────────────────────────────────────────────────────
class Block(nn.Module):
    def __init__(self, dim, heads=4, ff=256, drop=0.1):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Linear(ff, dim))
        self.do = nn.Dropout(drop)

    def forward(self, x):                          # attention over the second-last axis
        *lead, S, D = x.shape
        q, k, v = (t.reshape(*lead, S, self.heads, D // self.heads).transpose(-2, -3)
                   for t in self.qkv(x).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v).transpose(-2, -3).reshape(*lead, S, D)
        x = self.n1(x + self.do(self.o(a)))
        return self.n2(x + self.do(self.ff(x)))


class STAEformer(nn.Module):
    def __init__(self, d, out=1, layers=3):
        super().__init__()
        self.out = out
        self.inp = nn.Linear(2, 24)
        self.tod = nn.Embedding(288, 24)
        self.dow = nn.Embedding(7, 24)
        self.ada = nn.Parameter(nn.init.xavier_uniform_(torch.empty(L, d.N, 80)))
        dim = 24 * 3 + 80
        self.temporal = nn.ModuleList(Block(dim) for _ in range(layers))
        self.spatial = nn.ModuleList(Block(dim) for _ in range(layers))
        self.head = nn.Linear(L * dim, H * out)

    def forward(self, x, m, tod, dow):
        B, _, N = x.shape
        z = torch.cat([self.inp(torch.stack([x, m], -1)),
                       self.tod(tod)[:, :, None].expand(-1, -1, N, -1),
                       self.dow(dow)[:, :, None].expand(-1, -1, N, -1),
                       self.ada[None].expand(B, -1, -1, -1)], -1)    # (B, L, N, D)
        z = z.transpose(1, 2)
        for blk in self.temporal:
            z = blk(z)
        z = z.transpose(1, 2)
        for blk in self.spatial:
            z = blk(z)
        y = self.head(z.transpose(1, 2).reshape(B, N, -1))
        return y.reshape(B, N, H, self.out).permute(0, 2, 1, 3)


BACKBONES = dict(gcgru=GCGRU, dcrnn=DCRNN, gwnet=GraphWaveNet, staeformer=STAEformer)
