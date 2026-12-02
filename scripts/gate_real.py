"""Leave-one-participant-out scores of GATE and the baselines on the public stress corpora (single seed).

    python scripts/gate_real.py --datasets mphrc wesad --methods GATE Cond --gpu 0
writes results/gate/real/<dataset>/<method>.npy (one out-of-participant logit per session, in load_dataset order).
--flip k inverts the design intent of the k-th condition (intent-flip stress test) and writes to real_flip/.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

ALL = ["mphrc", "mphrc_all", "wesad", "sensecobot", "wdd", "cogload", "swell", "case"]
# Instrument rotation: every corpus with several self-report instruments of a related construct is trained on each
# instrument in turn and evaluated on the others (held out).  The first instrument is the primary one.
INSTR = {"mphrc": ["q_stai", "q_nasa", "q_arousal"], "mphrc_all": ["q_stai", "q_nasa", "q_arousal"],
         "wesad": ["q_stai6", "q_panas_na", "q_arousal"], "sensecobot": ["q_nasaA", "q_nasaB"],
         "swell": ["q_stress", "q_effort", "q_arousal"], "cogload": ["q_mental", "q_frustration"],
         "wdd": ["q_stress"], "case": ["q_arousal"]}


def train_q(d):
    return INSTR[d.name][0]


def get_data(name):
    import pickle
    cache = os.path.join(ROOT, "results", "gate", "cache", f"{name}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import warnings
    warnings.filterwarnings("ignore")
    from triad.evaluation import load_dataset
    d = load_dataset(name)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(d, open(cache, "wb"))
    return d


def flipped_design(d, k):
    conds = list(np.unique(d.cond))
    c = conds[k]
    des = d.design.copy()
    m = d.cond == c
    if (des[m] < 0).all():
        return None, c
    des[m] = 1 - des[m]
    return des, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--flip", type=int, nargs="*", default=None, help="condition indices to flip (empty = all)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rotate", action="store_true", help="train on every instrument of the corpus")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    from gate.core import make_folds, train
    from gate.methods import build
    jobs = []
    for ds in a.datasets:
        d = get_data(ds)
        if a.flip is None:
            jobs.append((ds, d, d.design, ""))
            continue
        ks = a.flip if a.flip else range(len(np.unique(d.cond)))
        for k in ks:
            design, c = flipped_design(d, k)
            if design is not None:
                jobs.append((ds, d, design, f"_flip{k}"))
    for ds, d, design, tag in jobs:
        for q0 in (INSTR[ds] if a.rotate else INSTR[ds][:1]):
            sub = "real_flip" if tag else "real"
            out_dir = os.path.join(ROOT, "results", "gate", sub, ds, q0)
            os.makedirs(out_dir, exist_ok=True)
            D, _ = make_folds(d.X, d.cond, design, d.R[q0], d.Q[:, d.qnames.index(q0)], d.subj)
            for meth in a.methods:
                path = os.path.join(out_dir, f"{meth}{tag}.npy")
                if os.path.exists(path) and not a.force:
                    continue
                t0 = time.time()
                mobj = build(meth)
                s, prm = train(mobj, D, seed=0, steps=a.steps)
                np.save(path, s)
                if hasattr(mobj, "efficacy"):   # estimated efficacy per condition (mean over folds)
                    np.save(path.replace(".npy", "_pi.npy"), mobj.efficacy(prm, D).mean(0).detach().cpu().numpy())
                print(f"{ds}{tag} {q0} {meth} {time.time() - t0:.1f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
