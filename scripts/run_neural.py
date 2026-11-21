"""LOSO benchmark of the temporal neural detectors on raw signals, cached in the format of run_experiments.py.

  python scripts/run_neural.py --datasets wesad --archs resnet --methods cond report twohead raykar ds triad_cq triad --gpus 0 1 2 --procs 6
  python scripts/run_neural.py --datasets mphrc mphrc_all --archs resnet crnn tfm --methods cond triad --gpus 0 1 2 3 --procs 8

Each run is stored as results/runs/<dataset>/<q>/task/<arch>/<method>_s<seed>.{json,npz}.  Folds are distributed over
worker processes; every worker is pinned to one GPU (--gpus -1 runs on the CPU).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "runs")
PROC = os.path.join(ROOT, "data", "processed")
RAW_FILE = {"mphrc": "mphrc_raw16.npz", "mphrc_all": "mphrc_raw16.npz", "wesad": "wesad_raw16.npz", "sensecobot": "sensecobot_raw16.npz",
            "wdd": "wdd_raw.npz"}
WIN_S = {"wdd": 30.0}  # the opinion and subtraction stages of this corpus last about 30 s
_CACHE = {}


def normalize_channels(x, start, length, subj_r):
    """Standardize every participant and channel using that participant's unlabeled recordings."""
    x = np.where(np.isfinite(x), x, np.nan)
    for s in np.unique(subj_r):
        rows = np.concatenate([np.arange(start[k], start[k] + length[k]) for k in np.where(subj_r == s)[0]])
        mu = np.nanmean(x[rows], 0)
        sd = np.nanstd(x[rows], 0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        x[rows] = (x[rows] - np.where(np.isfinite(mu), mu, 0.0)) / sd
    x = np.clip(np.nan_to_num(x, nan=0.0), -8, 8).astype(np.float32)
    return x


def load_all(ds, win_s=60.0, hop_s=30.0):
    """TaskData plus the raw windows of every session (RawData)."""
    key = (ds, win_s, hop_s)
    if key in _CACHE:
        return _CACHE[key]
    from triad.evaluation import load_dataset
    from triad.net import RawData
    d = load_dataset(ds)
    n = len(d.subj)
    z = np.load(os.path.join(PROC, RAW_FILE[ds]), allow_pickle=True)
    fs = float(z["fs"])
    x, start, length = z["x"], z["start"], z["length"]
    sess_r, subj_r = z["session"].astype(str), z["subject"].astype(str)
    if "normalized" in z.files:  # compact archive: already z-scored per participant and channel (label-free)
        x = x.astype(np.float32)
    else:
        x = normalize_channels(x, start, length, subj_r)
    pos = {s: k for k, s in enumerate(sess_r)}
    L, hop = int(win_s * fs), int(hop_s * fs)
    W, ws = [], []
    for j, s in enumerate(d.session):
        k = pos.get(str(s))
        if k is None:
            continue
        a, T = int(start[k]), int(length[k])
        if T < L:  # short session: one zero-padded window
            w = np.zeros((L, x.shape[1]), np.float32)
            w[:T] = x[a:a + T]
            W.append(w); ws.append(j)
            continue
        for o in range(0, T - L + 1, hop):
            W.append(x[a + o:a + o + L]); ws.append(j)
    W = np.stack(W).transpose(0, 2, 1).copy()
    ws = np.array(ws)
    miss = np.setdiff1d(np.arange(n), ws)
    if len(miss):
        print(f"[{ds}] {len(miss)} sessions without raw signal get one all-zero window", flush=True)
        W = np.concatenate([W, np.zeros((len(miss),) + W.shape[1:], np.float32)])
        ws = np.concatenate([ws, miss])
    inp = RawData(W, ws, n)
    _CACHE[key] = (d, inp)
    return d, inp


BATCH, LR = 256, 2e-3


def make(method, arch, device, seed, epochs, K):
    from triad.net import NetCrowd, NetPosterior, NetSupervised, NetTwoHead, TriadMarginalNet, TriadNet
    kw = dict(arch=arch, K=K, epochs=epochs, device=device, seed=seed, batch=BATCH, lr=LR)
    if method == "cond":
        return NetSupervised("design", **kw)
    if method == "report":
        return NetSupervised("report", **kw)
    if method == "filter":
        return NetSupervised("filter", **kw)
    if method == "twohead":
        return NetTwoHead(**kw)
    if method == "raykar":
        return NetCrowd(**kw)
    if method == "ds":
        return NetPosterior("ds", **kw)
    if method == "triad_cq":
        return TriadNet(use_x=False, **kw)
    if method == "triad":
        return TriadNet(refresh=4, **kw)
    if method == "triad_noanchor":
        return TriadNet(anchor=False, **kw)
    if method == "itriad":
        return TriadMarginalNet(**kw)
    if method == "itriad_nomarg":
        return TriadMarginalNet(marginal=False, **kw)
    if method == "triad2s":
        return NetPosterior("triad", **kw)
    if method == "triadcq2s":
        return NetPosterior("triadcq", **kw)
    raise ValueError(method)


ALLOWED_GPUS = [int(g) for g in os.environ.get("TRIAD_GPUS", "").split(",") if g.strip()]


def _pick_device(gpu, tried):
    import torch
    if gpu < 0 or not torch.cuda.is_available():
        return "cpu"
    cand = [g for g in (ALLOWED_GPUS or [gpu]) if f"cuda:{g}" not in tried]
    best, free_best = None, 2.0e9  # need at least ~2 GB free
    for g in cand:
        try:
            free = torch.cuda.mem_get_info(g)[0]
        except Exception:
            continue
        if free > free_best:
            best, free_best = g, free
    return "cpu" if best is None else f"cuda:{best}"


def run_fold(args):
    ds, q, arch, method, seed, s, gpu, epochs, K, hop = args
    import torch
    torch.set_num_threads(2)
    win = WIN_S.get(ds, 60.0)
    d, inp = load_all(ds, win_s=win, hop_s=hop * win / 60.0)
    te = d.subj == s
    tr = ~te
    Q = d.Q_for([q])
    t0 = time.time()
    # the GPUs are shared with other users: start on the allowed GPU with the most free memory, and on an
    # out-of-memory error retry on the next best one (CPU as the last resort); results do not depend on the device
    tried = []
    while True:
        device = _pick_device(gpu, tried)
        try:
            torch.manual_seed(seed)
            m = make(method, arch, device, seed, epochs, K)
            m.fit(inp.subset(tr), d.cond[tr], d.design[tr], Q[tr], d.R[q][tr], d.subj[tr], X=d.X[tr])
            out = m.predict_logit(inp.subset(te))
            break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if not isinstance(e, torch.OutOfMemoryError) and "out of memory" not in str(e):
                raise
            tried.append(device)
            m = None
            torch.cuda.empty_cache()
            if device == "cpu":
                raise
    extra = {}
    src = m if hasattr(m, "pi_") else getattr(m, "triad_", None)
    if src is not None and hasattr(src, "pi_"):
        extra = dict(pi={str(k): float(v) for k, v in src.pi_.items()}, eta=float(src.eta_), eps_C=float(src.eps_C_),
                     eps_R=float(src.report_flip_rate(d.R[q][tr])), beta=float(src.beta_), sigma=float(src.sigma_))
    if gpu >= 0:
        del m
        torch.cuda.empty_cache()
    return s, out, extra, time.time() - t0


def run_one(pool, ds, q, arch, method, seed, gpus, epochs, K, hop, force=False):
    from triad.evaluation import load_dataset, metrics
    d_dir = os.path.join(OUT, ds, q, "task", arch)
    os.makedirs(d_dir, exist_ok=True)
    stem = os.path.join(d_dir, f"{method}_s{seed}")
    if os.path.exists(stem + ".json") and not force:
        return json.load(open(stem + ".json"))
    d = load_dataset(ds)
    subs = list(np.unique(d.subj))
    t0 = time.time()
    jobs = [(ds, q, arch, method, seed, s, gpus[k % len(gpus)], epochs, K, hop) for k, s in enumerate(subs)]
    res = list(pool.map(run_fold, jobs))
    scores = np.zeros(len(d.subj))
    extras = []
    for s, o, ex, _ in res:
        scores[d.subj == s] = o
        if ex:
            extras.append(ex)
    m = metrics(scores, d, q)
    out = dict(dataset=ds, q=q, level="task", family=arch, method=method, seed=seed, seconds=time.time() - t0,
               fold_seconds=float(np.mean([r[3] for r in res])), **m)
    if extras:
        out["triad"] = dict(pi={k: float(np.mean([e["pi"][k] for e in extras])) for k in extras[0]["pi"]},
                            eta=float(np.mean([e["eta"] for e in extras])), eps_C=float(np.mean([e["eps_C"] for e in extras])),
                            eps_R=float(np.mean([e["eps_R"] for e in extras])), beta=float(np.mean([e["beta"] for e in extras])),
                            sigma=float(np.mean([e["sigma"] for e in extras])))
    np.savez_compressed(stem + ".npz", scores=scores, session=d.session, subject=d.subj)
    json.dump(out, open(stem + ".json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["wesad", "sensecobot", "mphrc", "mphrc_all"])
    ap.add_argument("--archs", nargs="+", default=["resnet"])
    ap.add_argument("--methods", nargs="+", default=["cond", "report", "twohead", "raykar", "ds", "triad_cq", "triad"])
    ap.add_argument("--qs", default="primary")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--hop", type=float, default=30.0)
    ap.add_argument("--gpus", nargs="+", type=int, default=[-1])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from triad.evaluation import DATASETS
    with ProcessPoolExecutor(max_workers=a.procs, mp_context=mp.get_context("spawn")) as pool:
        for ds in a.datasets:
            qs = [DATASETS[ds]["primary"]] if a.qs == "primary" else (DATASETS[ds]["questionnaires"] if a.qs == "all" else a.qs.split(","))
            for q in qs:
                for arch in a.archs:
                    for method in a.methods:
                        r = run_one(pool, ds, q, arch, method, a.seed, a.gpus, a.epochs, a.K, a.hop, a.force)
                        extra = f" eta={r['triad']['eta']:.2f}" if "triad" in r and "eta" in r["triad"] else ""
                        print(f"{ds:10s} {q:10s} {arch:6s} {method:10s} {r.get('seconds', 0):7.1f}s ({r.get('fold_seconds', 0):.0f}s/fold) C={r['auc_C']:.3f} R={r['auc_R']:.3f} rho={r['rho']:.3f} cap={r['auc_agree']:.3f}{extra}", flush=True)
