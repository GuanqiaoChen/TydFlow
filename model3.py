"""Effyic-Bora: a causal, multi-resolution state model for time series.

Token = one variate x one patch.  The same weights read a series at several patch sizes that divide Pm.  An observed patch corrects the
hidden state, a missing patch only propagates it, so forecasting is a run of missing patches at the end of the series.
Every hidden vector has an even half (unchanged when the series is mirrored) and an odd half (changes sign): forecast(-x) = -forecast(x)
with exchanged quantiles holds exactly.  Inference only.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cal import S as CAL_S, read as cal_read
from model import QS, RMSNorm, feats, periods, rope, season, stats, to_z

NP = len(QS) // 2           # quantile pairs around the median
NEAR = 0.5                  # a neighbouring lag replaces the period when its error over the last cycle is below this share of the period's error


@dataclass
class Config:
    D: int = 768
    layers: int = 24
    heads: int = 12
    ffn: int = 2048
    Pm: int = 32
    patches: tuple = (8, 16, 32)
    var_every: int = 4      # every n-th block also attends across the series of a group
    vlogn: int = 0          # sharpness of that attention grows with the size of the group
    sphase: int = 0         # queries and keys across series turn by an angle read from each row's own states
    roles: int = 3          # 0: forecast target, above 0: inputs with known future values
    phase: int = 4          # detected periods whose phase enters the rotary positions
    refine: int = 3         # steps of the location and scale update over the forecast
    copy: int = 1           # detected periods whose previous cycle can be copied
    nope: int = 2           # heads without positions
    cyc: int = 0            # 1: the output can also copy the mean of the last 8 and 16 cycles, 2: also of 32


class EqLin(nn.Module):
    """Parity-preserving linear map: even -> even, odd -> odd."""

    def __init__(self, i, o):
        super().__init__()
        self.e, self.d = nn.Linear(i // 2, o // 2, bias=False), nn.Linear(i // 2, o // 2, bias=False)

    def forward(self, x):
        a, b = x.chunk(2, -1)
        return torch.cat([self.e(a), self.d(b)], -1)


def even_view(x):
    """What an even quantity may read: the even half and the squared odd half."""
    a, b = x.chunk(2, -1)
    return torch.cat([a, b * b], -1)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.dh = c.heads, c.D // c.heads
        self.qkv = EqLin(c.D, 3 * c.D)
        self.o = EqLin(c.D, c.D)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.gate = nn.Linear(c.D, c.D)

    def split(self, x):
        """[B, L, D] -> q, k, v [B, h, L, dh]; every head has an even and an odd half."""
        B, L, _ = x.shape
        e, d = self.qkv(x).view(B, L, 2, 3, self.h, self.dh // 2).unbind(2)
        q, k, v = torch.cat([e, d], -1).permute(2, 0, 3, 1, 4)
        return self.qn(q), self.kn(k), v

    def merge(self, y, x):
        B, h, L, dh = y.shape
        y = y.transpose(1, 2).view(B, L, h, 2, dh // 2).transpose(2, 3).reshape(B, L, h * dh)
        return self.o(y * torch.sigmoid(self.gate(even_view(x))))


class TimeAttn(Attn):
    def __init__(self, c):
        super().__init__(c)
        self.nope = c.nope

    def forward(self, x, cos, sin):
        q0, k0, v = self.split(x)
        n = self.nope
        q, k = rope(q0, cos, sin).to(v.dtype), rope(k0, cos, sin).to(v.dtype)
        if n:
            q, k = torch.cat([q0[:, :n].to(v.dtype), q[:, n:]], 1), torch.cat([k0[:, :n].to(v.dtype), k[:, n:]], 1)
        return self.merge(F.scaled_dot_product_attention(q, k, v, is_causal=True), x)


class VarAttn(Attn):
    """Attention across the series of one group at the same patch position."""

    def __init__(self, c):
        super().__init__(c)
        self.lg = nn.Parameter(torch.ones(c.heads)) if c.vlogn else None
        self.sig = nn.Parameter(torch.zeros(c.heads, c.D)) if c.sphase else None
        K = self.dh // 4
        self.register_buffer("spd", 10000.0 ** (-torch.arange(K).float() / K) * (torch.arange(K) % 2), persistent=False)

    def angles(self, x, ok):
        """cos, sin [R, N, h, 2K]: a direction per row, averaged over the tokens so far from a readout of even quantities."""
        with torch.autocast(x.device.type, enabled=False):
            u = (even_view(x).float() @ self.sig.float().T) * ok[..., None]
            c = torch.arange(x.shape[1], device=x.device).float()[:, None] * self.spd.float()
            cc, cs = c.cos()[None, :, None], c.sin()[None, :, None]
            a, b = (u[..., None] * cc).cumsum(1), (u[..., None] * cs).cumsum(1)
            n = ok.cumsum(1).clamp(min=1)[..., None, None]
            re, im = 1 + (a * cc + b * cs) / n, (a * cs - b * cc) / n
            r = torch.rsqrt((re * re + im * im).clamp(min=1e-12))
            on = self.spd > 0
            re, im = torch.where(on, re * r, 1.0), torch.where(on, im * r, 0.0)
            return torch.cat([re, re], -1), torch.cat([im, im], -1)

    def forward(self, x, gi, gm, ok=None):
        G, V = gi.shape
        N, D = x.shape[1:]
        z = x[gi.flatten()].view(G, V, N, D).transpose(1, 2).reshape(G * N, V, D)
        q, k, v = self.split(z)
        if self.sig is not None:
            c, s = (t[gi.flatten()].view(G, V, N, self.h, -1).permute(0, 2, 3, 1, 4).flatten(0, 1) for t in self.angles(x, ok))
            q, k = rope(q, c, s), rope(k, c, s)
        if self.lg is not None:
            n = gm.sum(-1).float().clamp(min=1)
            sharp = (1 + torch.log(n / 16.0) / math.log(16.0)).clamp(min=0.05)
            q = q * (sharp[:, None].expand(G, N, 1, V).reshape(G * N, 1, V, 1) * self.lg[:, None, None])
        m = gm[:, None].expand(G, N, 1, V, V).reshape(G * N, 1, V, V)
        y = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=m)
        return self.merge(y, z).view(G, N, V, D).transpose(1, 2)


class EqMLP(nn.Module):
    """Gated feed-forward; the gate reads only even quantities, so parity is preserved."""

    def __init__(self, c):
        super().__init__()
        self.g = nn.Linear(c.D, c.ffn, bias=False)
        self.i, self.o = EqLin(c.D, c.ffn), EqLin(c.ffn, c.D)

    def forward(self, x):
        return self.o(F.silu(self.g(even_view(x))) * self.i(x))


class EqProj(nn.Module):
    """Residual projection from separate odd and even inputs to separate odd and even outputs."""

    def __init__(self, io, ie, hid, oo, oe):
        super().__init__()
        n = io + ie
        self.g = nn.Linear(n, hid)
        self.ve, self.vo = nn.Linear(n, hid // 2), nn.Linear(io, hid // 2, bias=False)
        self.oe, self.oo = nn.Linear(hid // 2, oe), nn.Linear(hid // 2, oo, bias=False)
        self.se, self.so = nn.Linear(n, oe), nn.Linear(io, oo, bias=False)

    def forward(self, o, e):
        n = torch.cat([e, o * o], -1)
        ge, go = F.silu(self.g(n)).chunk(2, -1)
        return self.oo(go * self.vo(o)) + self.so(o), self.oe(ge * self.ve(n)) + self.se(n)


def best_period(x, vis, per, K):
    """Among the detected periods, the K whose previous cycle predicts the row's own past best, and log(that error / mean deviation)."""
    R, T = x.shape
    n = vis.sum(1, keepdim=True).clamp(min=1)
    d = torch.where(vis, x.double(), 0.0)
    dev = (torch.where(vis, (d - d.sum(1, keepdim=True) / n).abs(), 0.0)).sum(1) / n[:, 0]
    t, e = torch.arange(T, device=x.device)[None], []
    for k in range(per.shape[1]):
        p = per[:, k:k + 1].round().long()
        j = t - p
        ok = vis & (p > 1) & (j >= 0) & vis.gather(1, j.clamp(min=0).expand(R, T))
        c = ok.sum(1)
        v = torch.where(ok, (d - d.gather(1, j.clamp(min=0).expand(R, T))).abs(), 0.0).sum(1) / c.clamp(min=1)
        e.append(torch.where(c >= 8, v, float("inf")))
    e, i = torch.stack(e, 1).sort(1)
    pb, eb = near_lag(d, vis, torch.where(torch.isfinite(e), per.gather(1, i), 0.0)[:, :K], e[:, :K])
    return pb, ((eb / dev.clamp(min=1e-12)[:, None]).clamp(max=20) + 0.02).log().float()


def near_lag(d, vis, pb, eb, R0=12):
    """The phase of some series starts to move by the same step every cycle.  If over the last cycle a neighbouring lag misses by less than NEAR
    times what the period misses, and the same lag also beat the period one cycle earlier, copy at that lag."""
    R, T = d.shape
    pb, eb = pb.clone(), eb.clone()
    last = torch.where(vis, torch.arange(T, device=d.device), -1).amax(1)
    for k in range(pb.shape[1]):
        p = pb[:, k].round().long()
        for r in torch.nonzero((p >= 5) & (last - 2 * p - R0 >= 0)).flatten().tolist():
            q, z = int(p[r]), int(last[r]) + 1
            w = min(R0, max(1, q // 5))
            t = torch.arange(z - q, z, device=d.device)
            l = torch.arange(q - w, q + w + 1, device=d.device)
            j = t[None] - l[:, None]
            ok = vis[r, t][None] & vis[r, j]
            if not bool((ok.sum(1) >= 0.8 * q).all()):
                continue
            m = torch.where(ok, (d[r, t][None] - d[r, j]).abs(), 0.0).sum(1) / ok.sum(1)
            b = int(m.argmin())
            if b not in (0, w, 2 * w) and m[b] < NEAR * m[w] and m[b] < 1.5 * eb[r, k]:
                u, h = t - q, int(l[b])
                if int(u[0]) - max(h, q) < 0:
                    continue
                g = vis[r, u] & vis[r, u - h] & vis[r, u - q]
                if int(g.sum()) < 0.8 * q or not bool((d[r, u] - d[r, u - h]).abs()[g].mean() < (d[r, u] - d[r, u - q]).abs()[g].mean()):
                    continue
                pb[r, k], eb[r, k] = float(l[b]), m[b]
    return pb, eb


def copy_causal(x, vis, per, P, K):
    """The copied cycle, token by token: every token ranks the candidate periods by how well they predicted the points up to its own patch and
    rates the choice by the same points.  Tokens from the last visible one on use the whole visible history.
    Returns values and masks [R, N, 2K, P] and the misfit [R, N, 2K]."""
    R, T = x.shape
    N, S = T // P, per.shape[1]
    d = torch.where(vis, x.double(), 0.0)
    d = torch.where(vis, d - d.gather(1, vis.float().argmax(1, keepdim=True)), 0.0)
    n = vis.cumsum(1).clamp(min=1)
    dev = (torch.where(vis, (d - d.cumsum(1) / n).abs(), 0.0).cumsum(1) / n)[:, P - 1::P]
    t, e = torch.arange(T, device=x.device)[None], []
    for k in range(S):
        p = per[:, k:k + 1].round().long()
        j = t - p
        ok = vis & (p > 1) & (j >= 0) & vis.gather(1, j.clamp(min=0).expand(R, T))
        c = ok.cumsum(1)[:, P - 1::P]
        v = torch.where(ok, (d - d.gather(1, j.clamp(min=0).expand(R, T))).abs(), 0.0).cumsum(1)[:, P - 1::P] / c.clamp(min=1)
        e.append(torch.where(c >= 8, v, float("inf")))
    e, i = torch.stack(e, 2).sort(2)
    e, i = e[..., :K], i[..., :K]
    v, o = season(x, vis, per, P, S)
    i2 = torch.stack([2 * i, 2 * i + 1], -1).flatten(2)[..., None].expand(-1, -1, -1, P)
    v, o = v.gather(2, i2), o.gather(2, i2) & torch.isfinite(e).repeat_interleave(2, 2)[..., None]
    rel = ((e / dev.clamp(min=1e-12)[..., None]).clamp(max=20) + 0.02).log().float().repeat_interleave(2, 2)
    pb, r0 = best_period(x, vis, per, K)
    v0, o0 = season(x, vis, pb, P, K)
    late = (torch.arange(N, device=x.device)[None] >= torch.where(vis, t, -1).amax(1, keepdim=True) // P)[..., None]
    return torch.where(late[..., None], v0, v), torch.where(late[..., None], o0, o), torch.where(late, r0.repeat_interleave(2, 1)[:, None], rel)


CYC = {1: (8, 16), 2: (8, 16, 32)}                                 # the means of cycles that cyc = 1 or 2 offers


def cyc_means(x, vis, pb, P, KS):
    """Where a sharp shape repeats with noise, the mean over many cycles is closer to the next cycle than the last one or the mean of four.  Period: the one of the period copy.
    For every token and K in KS: the mean of the last K cycles at the times of the next patch, valid from K/2 + 1 cycles on, and its misfit = log(error of the same mean, always
    one cycle ahead, over the points up to the token / mean deviation).  Values and masks [R, N, len(KS), P], misfit [R, N, len(KS)]."""
    R, T = x.shape
    N, dev_ = T // P, x.device
    t = torch.arange(T, device=dev_)
    p = pb[:, :1].round().long()
    q, on = p.clamp(min=1), p > 0
    d = torch.where(vis, x.double(), 0.0)
    d = torch.where(vis, d - d.gather(1, vis.float().argmax(1, keepdim=True)), 0.0)
    n = vis.cumsum(1).clamp(min=1)
    dev = (torch.where(vis, (d - d.cumsum(1) / n).abs(), 0.0).cumsum(1) / n)[:, P - 1::P]
    last = torch.where(vis, t, -1).cummax(1).values[:, P - 1::P, None]
    tau = torch.arange(P, T + P, device=dev_).view(1, N, P)
    s = tau - ((tau - last + q[..., None] - 1) // q[..., None]) * q[..., None]
    a, c, b, m, V, O, E = 0.0, 0, 0.0, 0, [], [], []
    for k in range(max(KS)):
        j = s - k * q[..., None]                                        # for the forecast patch
        ok = on[..., None] & (last >= 0) & (j >= 0)
        j = j.clamp(min=0).flatten(1)
        ok = ok & vis.gather(1, j).view(R, N, P)
        a, c = a + torch.where(ok, x.gather(1, j).view(R, N, P).double(), 0.0), c + ok.long()
        i = t[None] - (k + 1) * q                                       # the same mean one cycle ahead of every past point
        g = on & (i >= 0)
        i = i.clamp(min=0)
        g = g & vis.gather(1, i)
        b, m = b + torch.where(g, d.gather(1, i), 0.0), m + g.long()
        if k + 1 in KS:
            need = (k + 1) // 2 + 1
            u = vis & (m >= need)
            w = u.cumsum(1)[:, P - 1::P]
            e = torch.where(u, (d - b / m.clamp(min=1)).abs(), 0.0).cumsum(1)[:, P - 1::P] / w.clamp(min=1)
            V.append(a / c.clamp(min=1)), O.append((c >= need) & (w >= 8)[..., None])
            E.append(((e / dev.clamp(min=1e-12)).clamp(max=20) + 0.02).log().float())
    return torch.stack(V, 2), torch.stack(O, 2), torch.stack(E, 2)


def cal_copy(x, obs, v, ok, sd, P, K=21):
    """Calendar partners as sources for the output [R, N, 2S, P]: the partners of the forecast patch as they are, then moved by the mean
    difference between the series and its partner over the last K known patches.  Third result: how badly the moved partner fits those patches."""
    R, N, S, _ = v.shape
    x, m = x.view(R, N, 1, P).double(), obs.view(R, N, 1, P) & ok[..., :P]
    v = v.double()
    e = torch.where(m, x - v[..., :P], 0.0)
    n = m.sum(-1).double()

    def last(a):
        A = F.pad(a.cumsum(1), (0, 0, 1, 0)).transpose(1, 2)
        return A[..., 1:] - A.gather(2, j)
    k = (n > 0).long().cumsum(1).transpose(1, 2).contiguous()
    j = torch.searchsorted(F.pad(k, (1, 0)).contiguous(), (k - K).clamp(min=0), right=True) - 1
    c = last(n)
    d = (last(e.sum(-1)) / c.clamp(min=1)).transpose(1, 2)
    r = (last((e * e).sum(-1)) / c.clamp(min=1)).transpose(1, 2) - d * d
    has = (c > 0).transpose(1, 2)
    f, g = v[..., P:], ok[..., P:]
    q0 = torch.asinh((r + d * d).clamp(min=0).sqrt() / sd[..., None]).float()
    q1 = torch.asinh(r.clamp(min=0).sqrt() / sd[..., None]).float()
    return torch.cat([f, f + d[..., None]], 2), torch.cat([g & has[..., None], g & has[..., None]], 2), torch.cat([q0, q1], 2)


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.n1, self.t = RMSNorm(c.D), TimeAttn(c)
        self.has_v = i % c.var_every == c.var_every - 1
        if self.has_v:
            self.n2, self.v = RMSNorm(c.D), VarAttn(c)
        self.n3, self.f = RMSNorm(c.D), EqMLP(c)

    def forward(self, x, cos, sin, gi, gm, gsel, ok=None):
        x = x + self.t(self.n1(x), cos, sin)
        if self.has_v and gi is not None:
            y = self.v(self.n2(x), gi, gm, ok)
            y = y.reshape(-1, y.shape[2], y.shape[3])
            y = torch.cat([y, torch.zeros_like(y[:1])])
            x = x + y[gsel].to(x.dtype)
        return x + self.f(self.n3(x))


class EffyicBora(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        Pm, D = c.Pm, c.D
        self.inp = EqProj((3 + 2 * CAL_S) * Pm, (3 + 2 * CAL_S) * Pm, c.ffn, D // 2, D // 2)
        self.role = nn.Embedding(c.roles, D // 2)
        self.res = nn.Embedding(len(c.patches), D // 2)
        self.ft = EqProj(2, 2, 64, D // 2, D // 2)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.layers)])
        self.norm = RMSNorm(D)
        self.head = EqProj(D // 2, D // 2, D, (NP + 1) * Pm, NP * Pm)
        self.nc = 2 * c.copy + 2 * CAL_S                                # sources the output can copy
        self.cg = nn.Linear(D // 2, Pm * self.nc)
        self.cr = nn.Parameter(torch.zeros(self.nc))
        if c.cyc:
            self.cy = nn.Linear(D // 2, Pm * len(CYC[c.cyc]))
            self.cs = nn.Parameter(torch.zeros(len(CYC[c.cyc])))
        dq = D // c.heads // 2                                          # rotary pairs live inside each half of a head
        self.register_buffer("freq", 10000.0 ** (-torch.arange(0, dq, 2).float() / dq), persistent=False)

    def prep(self, x, obs, role, P, cal=None):
        """Everything a token reads besides its own patch. x [R, T] raw without NaN, obs [R, T] what may be seen.
        Returns location and scale [R, N] and the keyword inputs of states()."""
        c = self.c
        R, T = x.shape
        mu, sd = stats(x, obs, P, role == 1)
        per = periods(x, obs, c.phase)
        kw = {"feat": feats(mu, sd, obs, P), "per": per}
        v, o = cal_read(*cal, obs, P) if cal is not None else (torch.zeros(R, T // P, CAL_S, 2 * P, device=x.device),) * 2
        o = o.bool()
        kw["cal"] = (torch.where(o, to_z(v, mu[..., None, None], sd[..., None, None]), 0.0).clamp(-12, 12).float().flatten(2), o.float().flatten(2))
        a, b = copy_causal(x, obs, per, P, c.copy), cal_copy(x, obs, v, o, sd, P)
        cp = [a, b]
        if c.cyc:
            cp.append(cyc_means(x, obs, best_period(x, obs, per, c.copy)[0], P, CYC[c.cyc]))
        kw["cp"] = (torch.cat([u[0].double() for u in cp], 2), torch.cat([u[1] for u in cp], 2), torch.cat([u[2].float() for u in cp], 2))
        return mu, sd, kw

    def states(self, z, obs, role, gi=None, gm=None, gsel=None, feat=None, per=None, cal=None, cp=None):
        """z, obs [R, N, P] scaled values and observed mask (0 where hidden); P may be any of c.patches. Returns [R, N, D]."""
        R, N, P = z.shape
        k = self.c.Pm // P
        exo = (role > 0)[:, None, None]
        with torch.autocast(z.device.type, enabled=False):
            z, obs = z.float(), obs.float()
            zn, on, zp, op = torch.zeros_like(z), torch.zeros_like(obs), torch.zeros_like(z), torch.zeros_like(obs)
            zn[:, :-1], on[:, :-1] = z[:, 1:], obs[:, 1:]
            zp[:, 1:], op[:, 1:] = z[:, :-1], obs[:, :-1]
            o, e = torch.cat([z, zn * exo, cal[0], zp], -1), torch.cat([obs, on * exo, cal[1], op], -1)
            if k > 1:
                o, e = o.repeat_interleave(k, -1), e.repeat_interleave(k, -1)
            wt = self.role.weight.dtype
            od, ev = self.inp(o.to(wt), e.to(wt))
            ev = ev + self.role(role)[:, None] + self.res.weight[self.c.patches.index(P)]
            f = feat.to(wt)
            a, b = self.ft(f[..., :2], f[..., 2:])
            h = torch.cat([ev + b, od + a], -1)
        pos = torch.arange(N, device=z.device).float()[:, None] * self.freq[None]
        pos = pos[None].expand(R, -1, -1).clone()
        ph = torch.arange(N, device=z.device).double()[None, :, None] * P / per.clamp(min=1).double()[:, None]
        pos[..., -self.c.phase:] = (2 * math.pi * (ph - ph.floor()) * (per > 0)[:, None]).float()[..., :self.c.phase]
        pos = pos[:, None]
        pos = torch.cat([pos, pos], -1)                                 # same positions for the even and the odd half
        cos, sin = pos.cos(), pos.sin()
        ok = obs.any(-1).float() if self.c.sphase else None
        for b in self.blocks:
            h = b(h, cos, sin, gi, gm, gsel, ok)
        return self.norm(h)

    def decode(self, h, P):
        """Quantiles of the next patch [R, N, P, Q] in scaled space, non-decreasing by construction."""
        R, N, _ = h.shape
        with torch.autocast(h.device.type, enabled=False):
            ev, od = h.to(self.role.weight.dtype).chunk(2, -1)
            o, e = self.head(od, ev)
            k = self.c.Pm // P
            o = o.view(R, N, NP + 1, P, k).mean(-1)
            e = e.view(R, N, NP, P, k).mean(-1)
            med, b = o[:, :, :1], o[:, :, 1:]
            up = med + F.softplus(e + b).cumsum(2)
            lo = med - F.softplus(e - b).cumsum(2)
            return torch.cat([lo.flip(2), med, up], 2).transpose(2, 3)

    def side(self, h, P):
        """Log-weights of the copied sources [R, N, P, C]."""
        R, N, _ = h.shape
        with torch.autocast(h.device.type, enabled=False):
            e = h.to(self.role.weight.dtype).chunk(2, -1)[0]
            g = self.cg(e).view(R, N, P, -1, self.nc).mean(3).float()
            return torch.cat([g, self.cy(e).view(R, N, P, -1, len(CYC[self.c.cyc])).mean(3).float()], -1) if self.c.cyc else g

    def post(self, qb, cg, kw, mu, sd, sl=slice(None)):
        """Final quantiles in the units (mu, sd) of the tokens in sl; call again after the units were refined."""
        q, cv = qb.float(), kw["cp"]
        v, ok = [t[:, sl].transpose(2, 3) for t in cv[:2]]                                      # [R, N, P, C] raw
        z = torch.where(ok, to_z(v, mu[..., None, None], sd[..., None, None]), 0.0).clamp(-12, 12)
        g = (cg - F.softplus(torch.cat([self.cr, self.cs]) if self.c.cyc else self.cr) * cv[2][:, sl][:, :, None]).masked_fill(~ok, -1e4)        # sources that repeat badly count less
        w = torch.softmax(torch.cat([torch.zeros_like(g[..., :1]), g], -1), -1)
        med = q[..., q.shape[-1] // 2]
        return q + ((w[..., 0] - 1) * med + (w[..., 1:] * z).sum(-1))[..., None]               # the median moves to the blend, the spread stays
