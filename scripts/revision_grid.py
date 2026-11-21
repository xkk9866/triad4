"""Single-seed (seed 0) LOSO grid of the revised paper, cached in the format of run_experiments.py.

    python scripts/revision_grid.py --block main      # 4 settings x LR: every baseline and TRIAD
    python scripts/revision_grid.py --block trees     # HGB / RF families
    python scripts/revision_grid.py --block ablation  # TRIAD ablations (LR)
    python scripts/revision_grid.py --block rest      # rest-referenced physiology (physiological-baseline practice)
    python scripts/revision_grid.py --block extra     # four further corpora (SWELL-KW, WESD, CogLoad, CASE)

Runs are stored as results/runs/<dataset>/<q>/<level>/<family>/<method>_s0.{json,npz}; level "task_rest" holds the
rest-referenced runs.  "itriad" is the TRIAD of the revised paper; "triad" is the cached first-submission detector.
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from triad.evaluation import DATASETS, load_dataset, loso, metrics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "runs")
MAIN = ["mphrc", "wesad", "sensecobot", "mphrc_all"]
EXTRA = ["swell", "wdd", "cogload", "case"]
BASE = ["cond", "report", "regress", "filter", "twohead", "ds", "raykar", "condmean"]
MLPS = ["mlp_ce", "mlp_gce", "mlp_sce", "mlp_forward", "mlp_coteach", "mlp_twohead"]
ABL = ["itriad+flat", "itriad+nomarg", "itriad+eta0", "itriad+eta1", "itriad+cq", "itriad+noanchor", "itriad+nocf", "itriad+noc",
       "itriad+noq", "itriad+noalpha", "itriad+a0", "itriad+a5", "itriad+a100", "itriad+student"]
BLOCKS = {
    "main": (MAIN, ["lr"], BASE + MLPS + ["itriad"], "task"),
    "trees": (MAIN, ["hgb", "rf"], ["cond", "report", "filter", "twohead", "ds", "raykar", "condmean", "itriad"], "task"),
    "ablation": (MAIN, ["lr"], ABL, "task"),
    "rest": (MAIN, ["lr"], ["cond", "report", "twohead", "ds", "raykar", "condmean", "itriad"], "task_rest"),
    "extra": (EXTRA, ["lr"], ["cond", "report", "regress", "filter", "twohead", "ds", "raykar", "condmean", "itriad"], "task"),
}
_DATA = {}


def data_for(ds, level):
    key = (ds, level)
    if key not in _DATA:
        _DATA[key] = load_dataset(ds, norm="rest" if level == "task_rest" else "all")
    return _DATA[key]


def run_one(ds, level, fam, method, n_jobs, force=False, seed=0, q=None):
    d = data_for(ds, level)
    q = q or DATASETS[ds]["primary"]
    d_dir = os.path.join(OUT, ds, q, level, fam)
    os.makedirs(d_dir, exist_ok=True)
    stem = os.path.join(d_dir, f"{method}_s{seed}")
    if os.path.exists(stem + ".json") and not force:
        return json.load(open(stem + ".json"))
    fam_used = None if method.startswith("mlp_") or method == "regress" else fam
    t0 = time.time()
    scores, extras = loso(method, d, q, clf_family=fam_used, seed=seed, n_jobs=n_jobs)
    m = metrics(scores, d, q)
    out = dict(dataset=ds, q=q, level=level, family=fam, method=method, seed=seed, seconds=time.time() - t0, **m)
    if extras and extras[0]:
        ks = extras[0]["pi"].keys()
        out["triad"] = dict(pi={str(k): float(np.mean([e["pi"][k] for e in extras])) for k in ks},
                            eps_C=float(np.nanmean([e["eps_C"] for e in extras])),
                            eps_R=float(np.nanmean([e["eps_R"] for e in extras])),
                            eta=float(np.nanmean([e.get("eta", np.nan) for e in extras])),
                            eta_folds=[float(e.get("eta", np.nan)) for e in extras],
                            n_x=float(np.nanmean([e.get("n_x", np.nan) for e in extras])))
    np.savez_compressed(stem + ".npz", scores=scores, session=d.session, subject=d.subj)
    json.dump(out, open(stem + ".json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", nargs="+", default=["main"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--n_jobs", type=int, default=28)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--q", default=None, help="train on this questionnaire instead of the primary one")
    a = ap.parse_args()
    for b in a.block:
        dss, fams, meths, level = BLOCKS[b]
        for ds in (a.datasets or dss):
            for fam in fams:
                for m in (a.methods or meths):
                    r = run_one(ds, level, fam, m, a.n_jobs, force=a.force, q=a.q)
                    print(f"[{b}] {ds:10s} {fam:4s} {m:18s} C={r['auc_C']:.3f} R={r['auc_R']:.3f} A={r['auc_agree']:.3f} "
                          f"rho={r['rho']:.3f}" + (f" eta={r['triad'].get('eta', float('nan')):.2f}" if 'triad' in r else "")
                          + f" ({r['seconds']:.0f}s)", flush=True)
    print("ALL DONE")
