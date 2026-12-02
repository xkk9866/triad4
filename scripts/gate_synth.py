"""Controlled benchmark with a known latent state: instrumented Fashion-MNIST / CIFAR-10.

Each participant u takes part in K = 8 conditions (4 calm, 4 stressors), twice each.  A condition is an instrument:
    S_uc ~ Bernoulli(sigmoid(logit pi_c + theta_u)),   theta_u ~ N(0, 0.5^2)     (person susceptibility)
and it also leaves a direct trace on the recording (the task signature):
    x = image(S) + gamma * P_c + 0.5 gamma * P_u + noise,
where image(S) is an image of a class in the positive group when S = 1 (Fashion-MNIST: classes 5-9, CIFAR-10: animals)
and of the negative group otherwise, P_c a fixed smooth colour pattern of the condition and P_u one of the
participant.  "Failed" stressors keep their stressor intent but have pi_c = 0.10.  The report is a measurement
    r = b_u + S + eps,  b_u ~ N(0, 1),  eps ~ N(0, sigma^2),
binarised by a within-participant median split for the methods that need binary labels.  60 training and 40 test
participants; every method is trained once (seed 0) and scored against the true state of the test participants.

    python scripts/gate_synth.py --data fmnist --gpu 0
writes results/gate/synth_<data>.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

VISION = os.path.join(ROOT, "data", "raw", "vision")          # cached arrays
DOWNLOAD = os.environ.get("GATE_DOWNLOAD", VISION)           # raw archives (extract outside network drives)
PI_CALM = [0.10, 0.15, 0.20, 0.10]
PI_STRESS = [0.85, 0.90, 0.80, 0.85]


def load_images(name):
    import torch
    import torchvision
    cache = os.path.join(VISION, f"{name}_small.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"]
    if name == "fmnist":
        ds = torchvision.datasets.FashionMNIST(DOWNLOAD, train=True, download=True)
        X = ds.data.float().div(255)[:, None]                       # [n, 1, 28, 28]
        X = torch.nn.functional.avg_pool2d(X, 2).repeat(1, 3, 1, 1)  # grey -> 3 channels, 14 x 14
        y = ds.targets.numpy()
        pos = y >= 5
    else:
        ds = torchvision.datasets.CIFAR10(DOWNLOAD, train=True, download=True)
        X = torch.tensor(ds.data).float().div(255).permute(0, 3, 1, 2)
        X = torch.nn.functional.avg_pool2d(X, 2)                     # 16 x 16
        y = np.array(ds.targets)
        pos = np.isin(y, [2, 3, 4, 5, 6, 7])                          # animals vs vehicles
    X = X.numpy().astype(np.float32)
    np.savez_compressed(cache, X=X, y=pos.astype(int))
    return X, pos.astype(int)


def smooth_pattern(rng, shape):
    c, h, w = shape
    g = rng.normal(size=(c, 4, 4))
    up = np.kron(g, np.ones((h // 4 + 1, w // 4 + 1)))[:, :h, :w]
    return (up - up.mean()) / (up.std() + 1e-8)


def make_corpus(images, labels, gamma, n_fail, sigma, seed=0, n_train=60, n_test=40, reps=2):
    rng = np.random.default_rng(seed)
    shape = images.shape[1:]
    pos_idx, neg_idx = np.where(labels == 1)[0], np.where(labels == 0)[0]
    pi = np.array(PI_CALM + PI_STRESS)
    intent = np.array([0] * 4 + [1] * 4)
    failed = np.zeros(8, bool)
    failed[4:4 + n_fail] = True
    pi[failed] = 0.10
    Pc = [smooth_pattern(rng, shape) for _ in range(8)]
    U = n_train + n_test
    Pu = [smooth_pattern(rng, shape) for _ in range(U)]
    theta = rng.normal(0, 0.5, U)
    b = rng.normal(0, 1, U)
    rows = []
    for u in range(U):
        for c in range(8):
            for _ in range(reps):
                lp = np.log(pi[c] / (1 - pi[c])) + theta[u]
                s = rng.random() < 1 / (1 + np.exp(-lp))
                img = images[rng.choice(pos_idx if s else neg_idx)]
                x = img + gamma * Pc[c] + 0.5 * gamma * Pu[u] + rng.normal(0, 0.1, shape)
                rows.append((u, c, int(s), x.reshape(-1), b[u] + s + rng.normal(0, sigma)))
    subj = np.array([r[0] for r in rows])
    cond = np.array([f"c{r[1]}" for r in rows])
    S = np.array([r[2] for r in rows])
    X = np.stack([r[3] for r in rows]).astype(np.float32)
    r = np.array([r[4] for r in rows])
    design = intent[[int(c[1:]) for c in cond]]
    R = np.full(len(r), np.nan)
    for u in range(U):
        m = subj == u
        med = np.median(r[m])
        R[m] = np.where(r[m] > med, 1.0, np.where(r[m] < med, 0.0, np.nan))
    test = subj >= n_train
    return dict(X=X, cond=cond, design=design, R=R, r=r, subj=subj, S=S, test=test, pi=pi, failed=failed)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(np.unique(y[ok])) == 2 else np.nan


def within_auc(S, s, cond, mask):
    v = [auc(S[mask & (cond == c)], s[mask & (cond == c)]) for c in np.unique(cond)]
    v = [a for a in v if np.isfinite(a)]
    return float(np.mean(v)) if v else np.nan


METHODS = ["Oracle", "Cond", "Report", "CoNAL", "WeaSEL", "SOP", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix",
           "GroupDRO", "GATE", "GATE-both", "GATE-noev"]


def run_cell(images, labels, gamma, n_fail, sigma, methods, h):
    import torch
    from gate.core import make_folds, train
    from gate.methods import build
    C = make_corpus(images, labels, gamma, n_fail, sigma)
    out = {}
    D, conds = make_folds(C["X"], C["cond"], C["design"], C["R"], C["r"], C["subj"], folds=[C["test"]])
    Doracle, _ = make_folds(C["X"], C["cond"], C["design"], C["S"].astype(float), C["r"], C["subj"], folds=[C["test"]])
    te = C["test"]
    for m in methods:
        mobj = build("Report" if m == "Oracle" else m)
        s, prm = train(mobj, Doracle if m == "Oracle" else D, seed=0, h=h)
        row = {"auc": auc(C["S"][te], s[te]), "within": within_auc(C["S"], s, C["cond"], te),
               "auc_design": auc(C["design"][te], s[te])}
        if hasattr(mobj, "efficacy"):
            pi_hat = mobj.efficacy(prm, D).mean(0).detach().cpu().numpy()
            order = [conds.index(f"c{k}") for k in range(8)]
            pi_hat = pi_hat[order]
            row["pi_hat"] = pi_hat.tolist()
            row["pi_mae"] = float(np.abs(pi_hat - C["pi"]).mean())
            if C["failed"].any():   # failed stressors ranked below working ones by the estimated efficacy
                st = np.arange(4, 8)
                row["fail_auc"] = auc((~C["failed"][st]).astype(int), pi_hat[st])
            row["eta"] = float(mobj.eta(prm).mean()) if hasattr(mobj, "eta") else np.nan
        out[m] = row
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fmnist")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--fails", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    images, labels = load_images(a.data)
    path = a.out or os.path.join(ROOT, "results", "gate", f"synth_{a.data}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for g, f, s in itertools.product(a.gammas, a.fails, a.sigmas):
        key = f"g{g}_f{f}_s{s}"
        done = res.get(key, {})
        todo = [m for m in a.methods if m not in done]
        if not todo:
            continue
        t0 = time.time()
        done.update(run_cell(images, labels, g, f, s, todo, a.h))
        res[key] = done
        json.dump(res, open(path, "w"), indent=1)
        print(key, f"{time.time() - t0:.0f}s", " ".join(f"{m}={done[m]['auc']:.3f}" for m in a.methods), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
