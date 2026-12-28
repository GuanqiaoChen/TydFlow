"""Building blocks shared by the model and the forecaster: running location and scale, detection of periods, attention groups."""
import math

import numpy as np
import torch
import torch.nn as nn

QS = [0.01, 0.05] + [round(0.1 * i, 1) for i in range(1, 10)] + [0.95, 0.99]


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype)) * self.w.to(x.dtype)


def rope(x, cos, sin):  # x [B, h, N, d]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


def groups(gid, role):
    """Index tensors for attention inside groups of rows; groups of one row are left out.  Several small groups share one line of the table as long as they fit into the width of the
    largest group, and the mask keeps them apart."""
    u, cnt = torch.unique_consecutive(gid, return_counts=True)
    c, V = cnt.tolist(), int(cnt.max())
    if V < 2:
        return None, None, None
    st, big = np.cumsum(c) - c, sorted((j for j in range(len(c)) if c[j] > 1), key=lambda j: -c[j])
    room, at = [], []                                                    # first line with enough room, largest groups first
    for j in big:
        b = next((q for q, r in enumerate(room) if r >= c[j]), len(room))
        if b == len(room):
            room.append(V)
        at.append((b, V - room[b]))
        room[b] -= c[j]
    gi, lab = np.zeros((len(room), V), np.int64), np.full((len(room), V), -1, np.int64)
    for j, (b, o) in zip(big, at):
        gi[b, o:o + c[j]], lab[b, o:o + c[j]] = np.arange(st[j], st[j] + c[j]), j
    gi, lab = (torch.from_numpy(v).to(gid.device) for v in (gi, lab))
    ok, exo = lab >= 0, role[gi] > 0
    m = (lab[:, :, None] == lab[:, None, :]) & ok[:, None, :] & ~(exo[:, :, None] & ~exo[:, None, :])  # exogenous query cannot read state keys
    m = m | torch.eye(V, dtype=torch.bool, device=gid.device)[None]               # unused places stay finite
    inv = torch.full((len(gid),), gi.numel(), dtype=torch.long, device=gid.device)
    inv[gi[ok]] = torch.arange(gi.numel(), device=gid.device).view_as(gi)[ok]
    return gi, m[:, None], inv


def _fix(mu, sd):
    return torch.where(sd > 1e-6 * mu.abs() + 1e-12, sd, torch.where(mu.abs() > 0, mu.abs(), 1.0))


def scaler(x, ctx):
    """Mean / std over observed context points. x [R, T], ctx bool [R, T]. Returns [R, 1] each."""
    n = ctx.sum(1, keepdim=True).clamp(min=1)
    x0 = torch.where(ctx, x, 0.0).double()
    mu = x0.sum(1, keepdim=True) / n
    sd = (torch.where(ctx, (x0 - mu) ** 2, 0.0).sum(1, keepdim=True) / n).sqrt()
    return mu, _fix(mu, sd)


def stats(x, vis, P, exo=None):
    """Per-token location and scale [R, N] from the visible history points vis [R, T].

    Token i uses points of patches <= i only, and keeps the last value over missing patches (= the forecast part).
    Exogenous rows are known in advance, so they always use whole-row statistics."""
    R, T = x.shape
    N = T // P
    g_mu, g_sd = scaler(x, vis)
    v = vis.view(R, N, P)
    d = torch.where(vis, x.double() - g_mu, 0.0).view(R, N, P)       # centred first: keeps the running variance accurate
    n = v.sum(-1).cumsum(1).double()
    m = d.sum(-1).cumsum(1) / n.clamp(min=1)
    s2 = ((d ** 2).sum(-1).cumsum(1) / n.clamp(min=1) - m ** 2).clamp(min=0)
    mu = m + g_mu
    # with very few points the running variance is unreliable: shrink it towards the first patches' own spread
    sd = _fix(mu, s2.sqrt())
    # before the first observation: the statistics of the first observed patch (never of later data)
    i0 = (n > 0).float().argmax(1, keepdim=True)
    ar = torch.arange(N, device=x.device)[None]
    mu, sd = torch.where(ar < i0, mu.gather(1, i0), mu), torch.where(ar < i0, sd.gather(1, i0), sd)
    if exo is not None:
        mu, sd = torch.where(exo[:, None], g_mu, mu), torch.where(exo[:, None], g_sd, sd)
    return mu, sd


def refine(x, vis, zmed, mu, sd, P, exo=None, it=2):
    """Location and scale over runs of hidden patches, updated with the model's own medians (fixed-point iteration).

    zmed [R, N, P]: median of patch i+1 predicted at token i, in units of token i. Only the current hidden run counts, so
    statistics return to observed data as soon as a patch is visible again. Works in parallel over all runs."""
    R, T = x.shape
    N = T // P
    v = vis.view(R, N, P)
    va = v.any(-1)
    c, _ = scaler(x, vis)                                                # centring constant, only for numerical accuracy
    d = torch.where(vis, x.double() - c, 0.0).view(R, N, P)
    n, s1, s2 = v.sum(-1).cumsum(1).double(), d.sum(-1).cumsum(1), (d ** 2).sum(-1).cumsum(1)
    hid = ~va & (n > 0)
    if exo is not None:
        hid = hid & ~exo[:, None]
    if not bool(hid.any()):
        return mu, sd
    ar = torch.arange(N, device=x.device)[None].expand(R, N)
    last = torch.where(hid, 0, ar).cummax(1).values                      # last token that is not inside a hidden run
    m, s = mu, sd
    for _ in range(it):
        raw = from_z(zmed.clamp(-6, 6), m[..., None], s[..., None])      # patch i+1 seen from token i
        f = torch.zeros_like(raw)
        f[:, 1:] = raw[:, :-1]
        f = torch.where(hid[..., None], f - c[..., None], 0.0)
        g1, g2, gn = f.sum(-1).cumsum(1), (f ** 2).sum(-1).cumsum(1), (hid * P).double().cumsum(1)
        a1, a2, an = s1 + g1 - g1.gather(1, last), s2 + g2 - g2.gather(1, last), n + gn - gn.gather(1, last)
        mm = a1 / an.clamp(min=1)
        ss = _fix(mm + c, (a2 / an.clamp(min=1) - mm ** 2).clamp(min=0).sqrt())
        m, s = torch.where(hid, mm + c, mu), torch.where(hid, ss, sd)
    return m, s


def feats(mu, sd, vis, P):
    """[R, N, 4]: position of zero, change of level, change of scale, share of observed points."""
    pm, ps = torch.cat([mu[:, :1], mu[:, :-1]], 1), torch.cat([sd[:, :1], sd[:, :-1]], 1)
    f = torch.stack([torch.asinh(mu / sd), torch.asinh((mu - pm) / sd), torch.log(sd / ps),
                     vis.view(len(vis), -1, P).double().mean(-1)], -1)
    return f.clamp(-10, 10).float()


def periods(x, vis, slots, min_snr=10.0, min_acf=0.12, harm=4, over=8):
    """Dominant periods in steps [R, slots], strongest first, 0 where absent.

    1. peaks of a Hann-windowed spectrum over its local background propose candidates;
    2. each candidate is refined to the integer lag with the largest power summed over its first harmonics;
    3. the autocorrelation must peak at that lag (this removes trends, noise and smooth non-periodic series)."""
    R, T = x.shape
    if T < 24:                                                               # too short for any period test
        return torch.zeros(R, slots, device=x.device)
    with torch.autocast("cuda", enabled=False):
        w = vis.double()
        n = w.sum(1, keepdim=True).clamp(min=1)
        t = torch.arange(T, device=x.device, dtype=torch.float64)[None]
        x0 = torch.where(vis, x.double(), 0.0)
        mt, mx = (t * w).sum(1, keepdim=True) / n, x0.sum(1, keepdim=True) / n
        tc = (t - mt) * w
        y = (x0 - mx) * w
        y = y - (tc * y).sum(1, keepdim=True) / (tc ** 2).sum(1, keepdim=True).clamp(min=1e-9) * tc
        sd = ((y ** 2).sum(1, keepdim=True) / n).sqrt()
        y = (y / sd.clamp(min=1e-12)).clamp(-5, 5).float()
        nf = 2 * T
        Y = torch.fft.rfft(y, nf)
        W = torch.fft.rfft(w.float(), nf)
        ac = torch.fft.irfft(Y.real ** 2 + Y.imag ** 2, nf)[:, :T] / torch.fft.irfft(W.real ** 2 + W.imag ** 2, nf)[:, :T].clamp(min=8.0)
        ac = ac / ac[:, :1].clamp(min=1e-6)
        # window over the observed span of each row
        seen = vis.float()
        first = seen.argmax(1, keepdim=True).float()
        last = T - 1 - seen.flip(1).argmax(1, keepdim=True).float()
        span = (last - first + 1).clamp(min=8)
        hann = torch.sin(math.pi * ((t.float() - first + 0.5) / span).clamp(0, 1)) ** 2
        Z = torch.fft.rfft(y * hann, over * T)
        pw = Z.real ** 2 + Z.imag ** 2                                        # frequency grid 1 / (over * T)
        nz = over * T
        lp = torch.nn.functional.avg_pool1d(pw[:, None], over, over)[:, 0].clamp(min=1e-12).log()
        k = min(20, lp.shape[1] - 1)
        bg = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(lp[:, None], (k, k), mode="reflect"), 2 * k + 1, 1)[:, 0]
        bg = bg.repeat_interleave(over, 1)
        bg = torch.nn.functional.pad(bg, (0, pw.shape[1] - bg.shape[1]), value=1e9)
        f = torch.arange(pw.shape[1], device=x.device).float()
        p = nz / f.clamp(min=1)
        pk = (pw.clamp(min=1e-12).log() - bg > math.log(min_snr)) & (p >= 2.5) & (p <= span / 1.9)
        pk[:, 1:-1] &= (pw[:, 1:-1] >= pw[:, :-2]) & (pw[:, 1:-1] > pw[:, 2:])
        c = 4 * slots
        top, ix = torch.where(pk, pw, 0.0).topk(c, 1)
        fr = ix.clamp(min=1).float() / nz                                     # candidate frequency
        lag = (1 / (fr[..., None] + torch.linspace(-0.6, 0.6, 33, device=x.device) / span[..., None]).clamp(min=1 / T))
        lag = lag.round().clamp(2, T - 1)                                     # [R, c, 33]
        S = 0
        for h in range(1, harm + 1):
            g = h * nz / lag
            ok = g < pw.shape[1] - 2
            g = g.clamp(max=pw.shape[1] - 2)
            i0 = g.floor().long()
            r = g - i0
            S = S + ok * ((1 - r) * pw.gather(1, i0.flatten(1)).view_as(g) + r * pw.gather(1, i0.flatten(1) + 1).view_as(g))
        lag = lag.gather(-1, S.argmax(-1, keepdim=True))[..., 0]
        A = lambda l: ac.gather(1, l.round().clamp(0, T - 1).long())
        a0 = torch.maximum(A(lag), torch.maximum(A(lag - 1), A(lag + 1)))
        ok = (top > 0) & (a0 > min_acf) & (a0 > A(lag * 0.7)) & (a0 > A(lag * 1.3)) & (vis.sum(1, keepdim=True) >= 24)
        near = (1 / lag[:, :, None] - 1 / lag[:, None, :]).abs() < 1.8 / span[..., None]
        near &= torch.ones(c, c, dtype=torch.bool, device=x.device).tril(-1)
        for _ in range(2):
            ok = ok & ~(near & ok[:, None, :]).any(-1)
        o = torch.where(ok, torch.arange(c, device=x.device).expand(R, c), c).argsort(1)[:, :slots]
        return torch.where(ok, lag, 0.0).gather(1, o).float()


def season(x, vis, per, P, K=2, cyc=4):
    """Phase memory: what the series did at the phase of the NEXT patch, read only from points observed up to each token.

    For every token i and each of the K strongest periods: the latest observed cycle and the mean of the last `cyc` cycles at
    the times of patch i+1. Inside a hidden run the reading stays anchored to the last observation. Raw units.
    Returns values and masks, both [R, N, 2K, P]."""
    R, T = x.shape
    N = T // P
    t = torch.arange(T, device=x.device)
    last = torch.where(vis, t, -1).cummax(1).values[:, P - 1::P, None]          # [R, N, 1] last observed step of token i
    tau = torch.arange(P, T + P, device=x.device).view(1, N, P)                 # steps of patch i+1
    vs, os_ = [], []
    for k in range(K):
        p = per[:, k].round().long()[:, None, None]
        on = (p > 0) & (last >= 0)
        q = p.clamp(min=1)
        s = tau - ((tau - last + q - 1) // q) * q                               # same phase, not later than `last`
        tot = cnt = 0
        for c in range(cyc):
            j = s - c * q
            ok = on & (j >= 0)
            j = j.clamp(min=0).flatten(1)
            ok = ok & vis.gather(1, j).view(R, N, P)
            v = torch.where(ok, x.gather(1, j).view(R, N, P).double(), 0.0)
            if c == 0:
                vs.append(v), os_.append(ok)
            tot, cnt = tot + v, cnt + ok
        vs.append(tot / cnt.clamp(min=1)), os_.append(cnt > 0)
    return torch.stack(vs, 2), torch.stack(os_, 2)


def to_z(x, mu, sd):
    return torch.asinh((x.double() - mu) / sd).float()


def from_z(z, mu, sd):
    return torch.sinh(z.double().clamp(-15, 15)) * sd + mu
