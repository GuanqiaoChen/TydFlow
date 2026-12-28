"""Run GIFT-Eval directly from the model. All 11 metrics are computed by GluonTS."""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from gluonts.ev.metrics import (MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE,
                                SMAPE, MeanWeightedSumQuantileLoss)
from gluonts.model import evaluate_forecasts
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality

from bora import DEFAULT, MAX_HISTORY, MODELS, ROOT, check, fetch, forecast, load
from gift.data import Dataset
from gift.validate_results import EXPECTED_COLUMNS, EXPECTED_DATASETS, METRIC_COLUMNS, validate_submission

REPO = "GuanqiaoChen/Effyic-Bora"
DATA_REV = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
Q = [i / 10 for i in range(1, 10)]
logging.getLogger("gluonts.model.forecast").setLevel(logging.ERROR)


def source(key):
    name, freq, term = key.split("/")
    raw = {"saugeen": "saugeenday", "kdd_cup_2018": "kdd_cup_2018_with_missing",
           "temperature_rain": "temperature_rain_with_missing", "car_parts": "car_parts_with_missing",
           "loop_seattle": "LOOP_SEATTLE", "sz_taxi": "SZ_TAXI", "m_dense": "M_DENSE"}.get(name, name)
    if name.startswith("m4_") or name in ("car_parts", "covid_deaths", "hospital", "restaurant",
                                           "temperature_rain", "bizitobs_application", "bizitobs_service"):
        return raw, term
    return f"{raw}/{freq}", term


def forecasts(model, ds, freq):
    """Deciles in the order of the dataset (one series after the other, its windows in time order).  Windows with the same index are forecast together,
    at most 128 series at a time, so no forecast can see a label of another window.  Labels are available only to the evaluator."""
    entries = [(np.atleast_2d(np.asarray(a["target"], dtype=np.float32))[:, -MAX_HISTORY:], a["target"].ndim, a["start"] + a["target"].shape[-1]) for a in ds.test_data.input]
    W, V, n = int(ds.windows), entries[0][0].shape[0], len(entries)
    if n % W:
        raise ValueError("Unexpected number of windows")
    size, out = max(1, 128 // V), [None] * n
    for w in range(W):
        rows = list(range(w, n, W))
        for i in range(0, len(rows), size):
            part = rows[i:i + size]
            for j, q in zip(part, forecast(model, [entries[r][0] for r in part], ds.prediction_length, freq), strict=True):
                out[j] = q
    for q, (_, dim, start) in zip(out, entries, strict=True):
        yield QuantileForecast(forecast_arrays=(q[..., 0] if dim == 1 else q).astype(np.float64), forecast_keys=list(map(str, Q)), start_date=start)


def score(key, model, label):
    name, term = source(key)
    ds = Dataset(name=name, term=term, to_univariate=False)
    metrics = [MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(),
               SMAPE(), MSIS(), RMSE(), NRMSE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=Q)]
    domain, variates = EXPECTED_DATASETS[key]
    if ds.target_dim != variates:
        raise ValueError(f"{key} has {ds.target_dim} variates, expected {variates}")
    frame = evaluate_forecasts(forecasts(model, ds, key.split("/")[1]), test_data=ds.test_data,
                               metrics=metrics, batch_size=512, axis=None, mask_invalid_label=True,
                               allow_nan_forecast=False, seasonality=get_seasonality(ds.freq))
    values = {"eval_metrics/" + k: float(v) for k, v in frame.iloc[0].items()}
    if set(values) != set(METRIC_COLUMNS) or not all(np.isfinite(v) for v in values.values()):
        raise ValueError(f"Unexpected metric output for {key}: {values}")
    return dict(dataset=key, model=label, domain=domain, num_variates=variates, **values)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.getenv("GIFT_EVAL"))
    p.add_argument("--download", action="store_true", help="Fetch the pinned public evaluation dataset")
    p.add_argument("--model", choices=list(MODELS), default=DEFAULT, help="Size of the family, see models.json")
    p.add_argument("--weights", type=Path, help="Another folder with weights of this size, instead of the released ones")
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--only", nargs="+", choices=list(EXPECTED_DATASETS))
    p.add_argument("--verify", action="store_true", help="Check all shards, forecast two configurations and compare them with the reference of this size")
    p.add_argument("--submission", action="store_true", help="Verify public access and generate the two-file entry")
    p.add_argument("--org", default="Effyic (Guanqiao Chen)")
    args = p.parse_args()
    args.weights = args.weights or fetch(args.model)
    if args.verify:
        args.only = args.only or ["ett1/W/short", "saugeen/M/short"]
        print("SHA-256 of", len(check(args.weights)["files"]), "shards correct")
    if args.submission and (args.only or args.device != "cuda"):
        p.error("Run the complete CUDA evaluation before packaging")
    if args.download:
        from huggingface_hub import snapshot_download
        args.data = Path(snapshot_download("Salesforce/GiftEval", repo_type="dataset",
                         revision=DATA_REV, local_dir=args.data, token=False))
    if not args.data:
        p.error("Specify --data, set GIFT_EVAL or use --download")
    os.environ["GIFT_EVAL"] = str(args.data.resolve())
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        p.error("Use BF16-capable CUDA, or --device cpu for checks")
    model, info = load(args.model, args.device, args.weights)
    label = info["model"]
    opts = [info, DATA_REV, args.device, torch.__version__]
    for script in sorted(ROOT.glob("*.py")) + sorted((ROOT / "gift").glob("*.*")):
        opts.append(hashlib.sha256(script.read_bytes()).hexdigest())
    key_hash = hashlib.sha256(json.dumps(opts, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.out / ".runs" / key_hash
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.only or EXPECTED_DATASETS:
        dest = cache / (key.replace("/", "__") + ".json")
        if not dest.exists():
            row = score(key, model, label)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False), encoding="utf8")
            tmp.replace(dest)
        row = json.loads(dest.read_text(encoding="utf8"))
        if row["dataset"] != key or row["model"] != label:
            raise ValueError(f"Invalid cached row: {dest}")
        print(key, row["eval_metrics/MASE[0.5]"], flush=True)
        rows.append(row)
    if args.verify:
        verify(rows, args.model)
    if args.only:
        print("Partial metrics saved at", cache)
        return
    out = cache / "metrics.csv"
    with out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, EXPECTED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("Full metrics", out)
    if args.submission:
        package(args, info, out)


def verify(rows, size, tol=0.005):
    """The same model on another GPU or CPU differs by rounding only."""
    ref = {r["dataset"]: r for r in csv.DictReader((ROOT / "reference" / size / "all_results.csv").open(encoding="utf8"))}
    for r in rows:
        for m in ("eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"):
            a, b = r[m], float(ref[r["dataset"]][m])
            print(f"{r['dataset']:24s} {m[13:]:34s} here {a:.6f}  reference {b:.6f}  difference {100 * (a / b - 1):+.3f}%")
            if abs(a / b - 1) > tol:
                raise SystemExit("DIFFERENT from the reference")
    print("VERIFIED")


def package(args, info, csv_file):
    """The two files of a leaderboard entry, only if the public code and the public weights are the ones that were evaluated."""
    import shutil
    from urllib.request import urlopen
    with urlopen(f"https://api.github.com/repos/{REPO}/commits/main", timeout=30) as response:
        commit = json.load(response)["sha"]
    index = f"weights/{args.model}/index.json"
    for name in ("evaluate.py", "bora.py", "model.py", "model3.py", "infer3.py", "cal.py", "models.json", index):
        with urlopen(f"https://raw.githubusercontent.com/{REPO}/{commit}/{name}", timeout=30) as response:
            if response.read().replace(b"\r\n", b"\n") != (ROOT / name).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"Local and public {name} differ")
    if json.loads((ROOT / index).read_text(encoding="utf8"))["files"] != info["files"]:
        raise ValueError("The evaluated weights are not the released ones")
    for source in MODELS[args.model]["sources"]:
        for name, digest in info["files"].items():
            with urlopen(source.replace("{file}", name), timeout=120) as response:
                if hashlib.sha256(response.read()).hexdigest() != digest:
                    raise ValueError(f"Public weights differ: {source.replace('{file}', name)}")
    cfg = dict(model=info["model"], model_type="pretrained", model_dtype="bfloat16", model_link=MODELS[args.model]["page"],
               code_link=f"https://github.com/{REPO}/tree/{commit}", org=args.org, testdata_leakage="No", replication_code_available="Yes")
    out = args.out / info["model"]
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(csv_file, out / "all_results.csv")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
    errors = validate_submission(out)
    if errors:
        raise ValueError(errors)
    print("Validated submission directory", out)


if __name__ == "__main__":
    run()

