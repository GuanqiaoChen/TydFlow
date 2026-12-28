"""Load the weights of one size and forecast groups of series (no pickle, no remote code). All sizes share this code and its rules."""
import hashlib
import json
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

from infer3 import predict3
from model3 import EffyicBora, Config

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text(encoding="utf8"))      # the sizes of the family, see models.json
DEFAULT = "316m"
MAX_HISTORY = 140_000                                   # steps of history that are kept per series
DAY, T0 = pd.Timedelta("1D"), pd.Timestamp("2001-01-01")


def fetch(size=DEFAULT):
    """Folder with the weights of one size.  Missing shards are downloaded from the first source in models.json that delivers the file whose SHA-256 is in index.json;
    a file with another content is never kept."""
    root = ROOT / "weights" / size
    for name, digest in json.loads((root / "index.json").read_text(encoding="utf8"))["files"].items():
        if (root / name).exists():
            continue
        if Path(name).name != name:
            raise ValueError(f"Invalid shard name: {name}")
        failed = []
        for source in MODELS[size]["sources"] * 3:                              # up to three rounds: a download that breaks off is tried again
            url, tmp = source.replace("{file}", name), root / (name + ".part")
            try:
                sha = hashlib.sha256()
                with urlopen(url, timeout=60) as src, tmp.open("wb") as out:
                    while block := src.read(1 << 20):
                        sha.update(block)
                        out.write(block)
                if sha.hexdigest() != digest:
                    raise ValueError("incomplete or changed file, SHA-256 differs")
                tmp.replace(root / name)
                break
            except (OSError, ValueError, HTTPException) as e:                   # unreachable, cut off or not the released file: next source
                tmp.unlink(missing_ok=True)
                failed.append(f"{url}: {e}")
        else:
            raise RuntimeError("No source delivered the released file\n" + "\n".join(failed))
    return root


def check(weights):
    """SHA-256 of every shard against index.json."""
    root = Path(weights)
    spec = json.loads((root / "index.json").read_text(encoding="utf8"))
    for name, digest in spec["files"].items():
        if (root / name).parent != root or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid shard: {name}")
    return spec


def load(size=DEFAULT, device="cpu", weights=None):
    """size: a key of models.json.  weights: another folder with the same layout, instead of the released one."""
    weights = weights or fetch(size)
    spec, sd = check(weights), {}
    for name in spec["files"]:
        part = load_file(str(Path(weights) / name), device="cpu")
        if sd.keys() & part.keys():
            raise ValueError("Duplicate tensor name")
        sd.update(part)
    cfg = Config(**spec["config"])
    cfg.patches = tuple(cfg.patches)
    model = EffyicBora(cfg)
    model.load_state_dict(sd, strict=True)
    shape = {k: spec["config"][k] for k in MODELS[size]["config"]}
    if shape != MODELS[size]["config"] or sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError(f"These weights are not the size {size}")
    spec["model"] = MODELS[size]["name"]
    return model.eval().to(device), spec


def _stack(xs):
    T = max(x.shape[1] for x in xs)
    return np.concatenate([np.pad(x, ((0, 0), (T - x.shape[1], 0)), constant_values=np.nan) for x in xs])


def _joint(model, xs, H, freq):
    """All series of one group are read together. xs: list of [V, L] -> [n, 9, H, V]"""
    n, V = len(xs), xs[0].shape[0]
    q = np.sort(predict3(model, [_stack(xs)], H, freq, str(next(model.parameters()).device)), 1)
    return q[0].reshape(9, H, n, V).transpose(2, 0, 1, 3)


# Rule for trending series: adapted from chronos-forecasting (chronos3/trend.py), Copyright Amazon.com, Inc. or its affiliates, Apache License 2.0
def _is_trending(x, min_r2=0.7, min_obs=8):
    enough = torch.isfinite(x.diff(dim=-1)).sum(-1) >= min_obs
    w = torch.isfinite(x).double()
    n, t, y = w.sum(-1, keepdim=True), torch.arange(x.shape[-1], dtype=torch.float64), x.double().nan_to_num(nan=0.0)
    dt = (t - (w * t).sum(-1, keepdim=True) / n.clamp(min=1)) * w
    dy = (y - (w * y).sum(-1, keepdim=True) / n.clamp(min=1)) * w
    total = (dy * dy).sum(-1)
    linear = (total > 0) & ((dt * dy).sum(-1) ** 2 / (dt * dt).sum(-1).clamp(min=1e-12) >= min_r2 * total)
    seen = torch.isfinite(x)
    latest = torch.where(seen, torch.arange(x.shape[-1]).expand_as(x), 0).cummax(dim=-1).values
    filled = torch.where(seen.cumsum(-1) > 0, x.gather(-1, latest), torch.nan)
    step = filled[:, 1:] - filled[:, :-1]
    ok = torch.isfinite(step) & seen[:, 1:]
    one_way = ((step >= 0) | ~ok).all(-1) | ((step <= 0) | ~ok).all(-1)
    return enough & (linear | (one_way & (((step != 0) & ok).sum(-1) * 2 >= ok.sum(-1))))


def _cumulate(q, x, mid=4):
    last = x.shape[-1] - 1 - torch.isfinite(x).flip(-1).int().argmax(dim=-1)
    start = x.gather(-1, last[:, None]).nan_to_num(nan=0.0)[:, :, None]
    m = q[:, mid:mid + 1]
    d = q - m
    return start + m.cumsum(-1) + d.sum(-1, keepdim=True).sign() * (d ** 2).cumsum(-1).sqrt()


def _trend(model, xs, H, freq, b):
    """Daily or coarser data: rows with a trend get the mean of the joint forecast and the summed forecast of their first differences."""
    n, V = len(xs), xs[0].shape[0]
    S = torch.from_numpy(_stack(xs))
    tr = _is_trending(S) & torch.isfinite(S[:, -1])
    if not tr.any():
        return b
    tr = tr.numpy().reshape(n, V)
    it = np.where(tr.any(1))[0]
    R = S.view(n, V, -1)[it].flatten(0, 1)
    dx = torch.cat([torch.full_like(R[:, :1], torch.nan), R.diff(dim=-1)], -1).numpy().reshape(len(it), V, -1)
    dq = torch.from_numpy(_joint(model, [np.asarray(a, np.float32) for a in dx], H, freq)).permute(0, 3, 1, 2).flatten(0, 1)
    cu = _cumulate(dq, R).view(len(it), V, 9, H).permute(0, 2, 3, 1).numpy()
    a = b.copy()
    a[it] = np.where(tr[it][:, None, None], (b[it] + cu) / 2, b[it])
    return a.astype(np.float32)


def _blocks(model, xs, H, freq, b, scales):
    """Sub-hourly data: the block means of the joint forecast move halfway towards the joint forecasts of the block-averaged series."""
    i = next((j for j, ch in enumerate(freq) if not ch.isdigit()), len(freq))
    u, t, c = (int(freq[:i] or 1), freq[i:]), 0, 0
    for K in scales:
        ys = []
        for x in xs:
            T = x.shape[1] // K * K
            z = x[:, x.shape[1] - T:].reshape(len(x), -1, K)
            f = np.isfinite(z)
            ys.append(np.where(f.sum(-1) * 2 >= K, np.where(f, z, 0).sum(-1) / np.maximum(f.sum(-1), 1), np.nan).astype(np.float32))
        if min(np.isfinite(v).sum(1).min() for v in ys) < 8:
            continue
        a = _joint(model, ys, -(-H // K), f"{u[0] * K}{u[1]}")[:, 4]
        g = np.arange(H) // K
        s = np.zeros((len(xs), g[-1] + 1, b.shape[3]))
        np.add.at(s, (slice(None), g), b[:, 4])
        t = t + (a - s / np.bincount(g)[None, :, None])[:, g]
        c += 1
    return b if c == 0 else (b + 0.5 * (t / (c + 1))[:, None]).astype(np.float32)


@torch.no_grad()
def forecast(model, histories, horizon, freq):
    """One group of series that end at the same time. histories: list of [variates, time] arrays (NaN = missing), freq: pandas alias of the sampling step.
    Returns deciles [series, 9, horizon, variates]. The same rules apply to every dataset; no dataset name is used."""
    xs = [np.atleast_2d(np.asarray(x, dtype=np.float32))[:, -MAX_HISTORY:] for x in histories]
    if not xs or horizon < 1 or any(x.shape[0] != xs[0].shape[0] or x.shape[1] == 0 for x in xs):
        raise ValueError("Expected nonempty [variates, time] histories and a positive horizon")
    q = _joint(model, xs, horizon, freq)
    step = (T0 + pd.tseries.frequencies.to_offset(freq)) - T0
    if step >= DAY:
        q = _trend(model, xs, horizon, freq, q)
    else:
        scales = [K for K in (2, 4, 8, 16) if DAY / step / K >= 24 and horizon >= 2 * K]
        q = _blocks(model, xs, horizon, freq, q, scales) if scales else q
    for i, x in enumerate(xs):                              # never negative before: no negative forecast; whole numbers before: whole numbers
        x = np.nan_to_num(x)
        q[i][..., (x >= 0).all(1)] = np.maximum(q[i][..., (x >= 0).all(1)], 0)
        w = (x == np.round(x)).all(1)
        q[i][..., w] = np.round(q[i][..., w])
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite forecast")
    return q


if __name__ == "__main__":
    model, info = load()
    ys = forecast(model, [np.sin(np.arange(96) * 2 * np.pi / 24)], 6, "h")
    print(info["model"], sum(p.numel() for p in model.parameters()), "parameters, shards verified, forecast", ys.shape)
