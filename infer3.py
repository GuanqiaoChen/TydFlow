"""Forecasts of the multi-resolution model.  Every patch size reads the history once; their quantiles are averaged with weights that follow from the width of
their own 20-80% band, so a patch size that is less sure of a series counts less."""
import numpy as np
import torch

from cal import S as NCAL, lags, reader
from model import QS, from_z, groups, refine, to_z

DEC = [QS.index(round(0.1 * i, 1)) for i in range(1, 10)]
CAP = {8: 8192, 16: 8192, 32: 16384}                   # longest history (steps) each patch size reads
MINP = 8                                               # a patch size needs this many patches of history; the finest one always takes part
BANDW = 2.0                                            # weight of a patch size = (width of its 20-80% band) ^ -BANDW


@torch.no_grad()
def one_res(model, xs, H, P, freq, device):
    """xs: list of [V, L] arrays -> [n, 9, H, V]"""
    F, V, c, cap = -(-H // P), xs[0].shape[0], model.c, CAP[P]
    out = np.zeros((len(xs), len(DEC), H, V), np.float32)
    for i, a in enumerate(xs):
        n = max(1, -(-min(a.shape[1], cap) // P))
        n = min(2 ** int(np.ceil(np.log2(n))), max(1, cap // P))
        N, a_ = n + F, a[:, -min(n * P, cap):]
        b = np.full((V, N * P), np.nan, np.float32)
        b[:, n * P - a_.shape[1]:n * P] = a_
        x = torch.from_numpy(b).to(device)
        role = torch.zeros(V, dtype=torch.long, device=device)
        obs = torch.isfinite(x)
        x = torch.nan_to_num(x)
        lg = lags(freq)                                                    # calendar partners come from the whole series, not only from the window
        far = np.full((V, NCAL, N * P), np.nan, np.float32)
        rd = reader(a.shape[1], lambda u0, u1: a[:, u0:u1])
        for q in np.where((lg > 0) & (lg < a.shape[1]))[0]:
            far[:, q] = rd(a.shape[1] - n * P, a.shape[1] + F * P, int(lg[q]), V)
        cal = (torch.from_numpy(far).to(device), torch.from_numpy(np.repeat(lg[None], V, 0)).to(device))
        mu, sd, kw = model.prep(x, obs, role, P, cal)
        z = torch.where(obs, to_z(x, mu.repeat_interleave(P, 1), sd.repeat_interleave(P, 1)), 0.0)
        gi, gm, gs = groups(torch.zeros(V, dtype=torch.long, device=device), role) if V > 1 else (None, None, None)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            h = model.states(z.view(-1, N, P), obs.view(-1, N, P).float(), role, gi, gm, gs, **kw)
        fs = slice(n - 1, n - 1 + F)
        qb, cg, m0, s0 = model.decode(h[:, fs], P).float(), model.side(h[:, fs], P), mu[:, fs], sd[:, fs]
        q = model.post(qb, cg, kw, m0, s0, fs)
        if c.refine:                                                       # location and scale move with the model's own medians
            zm = torch.zeros(V, N, P, device=device)
            zm[:, fs] = q[..., len(QS) // 2]
            a0 = int(obs.view(V, N, P).any(-1)[:, :n].flip(1).float().argmax(1).max())        # trailing gaps before the forecast
            if a0 > 0:
                w = slice(n - 1 - min(a0, 64, n - 1), n - 1)
                zm[:, w] = model.post(model.decode(h[:, w], P).float(), model.side(h[:, w], P), kw, mu[:, w], sd[:, w], w)[..., len(QS) // 2]
            m1, s1 = refine(x, obs, zm, mu, sd, P, role > 0, c.refine)
            m0, s0 = m1[:, fs], s1[:, fs]
            q = model.post(qb, cg, kw, m0, s0, fs)
        out[i] = from_z(q[..., DEC], m0[..., None, None], s0[..., None, None]).float().flatten(1, 2)[:, :H].permute(2, 1, 0).cpu().numpy()
    return out


def predict3(model, xs, H, freq, device="cuda"):
    """xs: list of [V, L] arrays, NaN = missing -> deciles [n, 9, H, V]"""
    s = w = ref = None
    L = np.array([x.shape[1] for x in xs])
    for P in model.c.patches:
        ii = np.where((L >= MINP * P) | (P == min(model.c.patches)))[0]
        if not len(ii):
            continue
        q = one_res(model, [xs[i] for i in ii], H, P, freq, device)
        b = np.maximum((q[:, 7] - q[:, 1]).mean(1), 1e-12)                 # [n, V]
        if s is None:
            s, w, ref = np.zeros((len(xs),) + q.shape[1:], np.float32), np.zeros((len(xs), b.shape[1])), b.copy()
        f = np.clip(b / ref[ii], 1e-3, 1e3) ** -BANDW
        s[ii] += q * f[:, None, None].astype(np.float32)
        w[ii] += f
    s /= w[:, None, None].astype(np.float32)
    for i, x in enumerate(xs):                                             # a quantity that was never negative stays non-negative
        o = np.isfinite(x)
        pos = o.any(1) & (np.where(o, x, np.inf).min(1) >= 0)
        if pos.any():
            s[i][..., pos] = np.maximum(s[i][..., pos], 0)
    return s
