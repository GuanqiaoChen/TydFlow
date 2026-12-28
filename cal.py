"""Calendar memory.  Every token reads what the series did one day, one week, 51 / 52 / 53 weeks and 104 weeks before the steps it covers and before the
steps it has to forecast.  The distances follow from the sampling step alone; the values come from the full series, also from before the attention window.
No parameters here, and nothing a token could not know: a step whose calendar partner is still hidden goes back by further whole cycles."""
import re

import numpy as np
import torch

S = 6                                                                    # day, week, year - week, year, year + week, two years
MIN = {"ms": 1 / 60000, "l": 1 / 60000, "us": 1 / 6e7, "s": 1 / 60, "t": 1.0, "min": 1.0, "h": 60.0, "d": 1440.0, "w": 10080.0}
MON = {"m": 1, "ms": 1, "me": 1, "q": 3, "qs": 3, "qe": 3, "a": 12, "as": 12, "y": 12, "ys": 12, "ye": 12}


def lags(freq, k=1):
    """[S] whole steps of `k` times the sampling step, 0 where the distance does not exist"""
    o = np.zeros(S, np.int64)
    m = re.fullmatch(r"(\d*)\s*([A-Za-z]+)", str(freq).split("-")[0].strip())
    if not m:
        return o
    n, u = int(m[1] or 1) * k, m[2]
    if u.lower() in MON and not (u.islower() and u.lower() in ("m", "ms")):  # calendar months; lower-case "ms" is milliseconds
        y = 12 / (n * MON[u.lower()])
        if y >= 2 and y == int(y):
            o[3], o[5] = y, 2 * y
        return o
    if u == "B":                                                         # business days
        if n == 1:
            o[:] = (0, 5, 255, 260, 265, 520)
        return o
    if u.lower() not in MIN:
        return o
    p = n * MIN[u.lower()]

    def st(q):
        r = q / p
        return 0 if r < 2 or r > 1e8 or (r < 100 and abs(r - round(r)) > 1e-6) else int(round(r))
    w = 10080 / p
    o[0], o[1], o[3], o[5] = st(1440), st(10080), st(524160), st(1048320)
    if w >= 1 and o[3]:
        o[2], o[4] = round(o[3] - w), round(o[3] + w)
    return o


def reader(L, get):
    """far(a, e, lag): the series over [a - lag, e - lag), NaN outside [0, L).  get(u0, u1) -> [V, u1 - u0]"""
    def far(a, e, lag, V):
        out = np.full((V, e - a), np.nan, np.float32)
        u0, u1 = max(0, a - lag), min(L, e - lag)
        if u1 > u0:
            out[:, u0 - (a - lag):u1 - (a - lag)] = get(u0, u1)
        return out
    return far


def read(far, lag, vis, P):
    """far [R, S, T]: far[r, s, t] = value of the series at t - lag[r, s]; vis [R, T] what may be seen.
    Returns values and flags [R, N, S, 2P]: the partners of a token's own patch, then of the patch it forecasts."""
    R, S_, T = far.shape
    N = T // P
    t = torch.arange(T, device=far.device)
    o = torch.where(vis, t, -1).cummax(1).values[:, P - 1::P][:, :, None, None]            # last step a token knows
    tt = (torch.arange(N, device=far.device)[:, None] * P + torch.arange(2 * P, device=far.device)[None])[None, :, None]   # [1, N, 1, 2P]
    s = lag[:, None, :, None]
    s1 = s.clamp(min=1)
    m = (-torch.div(-(tt - o), s1, rounding_mode="floor")).clamp(min=1)               # whole cycles back until the partner is known
    ix = tt - (m - 1) * s1
    p = ix - s1                                                                            # the step it is read from; < 0: before the window
    ok = (s > 0) & (ix >= 0) & (ix < T) & (tt < T)
    g = ix.clamp(0, T - 1)
    v = far.gather(2, g.permute(0, 2, 1, 3).reshape(R, S_, -1)).view(R, S_, N, 2 * P).permute(0, 2, 1, 3)
    seen = vis.gather(1, p.clamp(0, T - 1).reshape(R, -1)).view(R, N, S_, 2 * P)
    ok = ok & ((p < 0) | seen) & torch.isfinite(v)
    return torch.where(ok, v, 0.0), ok
