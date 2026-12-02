"""LOSO grid of the paper (seed 0 for the deterministic learners, seeds 0-2 for RF and MLPs).

    python scripts/revision_grid.py --block main      # 4 settings x LR: every baseline and TRIAD
    python scripts/revision_grid.py --block trees     # HGB / RF families
    python scripts/revision_grid.py --block ablation  # TRIAD ablations (LR)
    python scripts/revision_grid.py --block rest      # rest-referenced physiology (physiological-baseline practice)
    python scripts/revision_grid.py --block extra     # four further corpora (SWELL-KW, Stress-and-Exercise, CogLoad, CASE)

Runs are stored as results/runs/<dataset>/<q>/<level>/<family>/<method>_s<seed>.{json,npz}; level "task_rest" holds
the rest-referenced runs.  "itriad" is TRIAD; "itriad+<flag>" its ablations.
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
# the two labelling conventions (condition-only, report-only) and the published baselines, grouped by what they do with
# the two labels: clean the design label (CL 2021, SimiFeat 2022) or treat both as annotators (Raykar 2010)
PUB = ["cond", "report", "cl", "simifeat", "raykar"]
LR_ONLY = set()  # every published baseline runs in every family
TREE = [m for m in PUB if m not in LR_ONLY]
BASE = PUB
# noise-robust losses on the report (MLP): GCE 2018, SCE 2019, forward correction 2017, co-teaching 2018,
# ANL-CE 2023, CE_eps+MAE 2024, JAL-CE 2025
MLPS = ["mlp_gce", "mlp_sce", "mlp_forward", "mlp_coteach", "mlp_anl", "mlp_eps", "mlp_jal"]
ABL = ["itriad+flat", "itriad+nomarg", "itriad+eta0", "itriad+eta1", "itriad+cq", "itriad+noanchor", "itriad+nocf", "itriad+noc",
       "itriad+noq", "itriad+noalpha", "itriad+a0", "itriad+student"]
BLOCKS = {
    "main": (MAIN, ["lr"], BASE + MLPS + ["itriad"], "task"),
    "trees": (MAIN, ["hgb", "rf"], TREE + ["itriad"], "task"),
    "ablation": (MAIN, ["lr"], ABL, "task"),
    "rest": (MAIN, ["lr"], PUB + ["itriad"], "task_rest"),
    # deployment-style preprocessing: each participant centred on their own resting windows only (no task window)
    "calib": (MAIN, ["lr"], PUB + ["itriad"], "task_calib"),
    # full MultiPhysio-HRC protocol with the day-2 industrial tasks carrying no design intent
    "nointent": (["mphrc_all_ni"], ["lr", "hgb", "rf"], PUB + ["itriad"], "task"),
    "extra": (EXTRA, ["lr"], PUB + ["itriad"], "task"),
    # report-only with the label definitions of the original MultiPhysio-HRC study
    "original": (["mphrc", "mphrc_all"], ["lr", "hgb", "rf"], ["report_reg", "report_three"], "task"),
}
_DATA = {}


def data_for(ds, level):
    key = (ds, level)
    if key not in _DATA:
        _DATA[key] = load_dataset(ds, norm={"task_rest": "rest", "task_calib": "calib"}.get(level, "all"))
    return _DATA[key]


def run_one(ds, level, fam, method, n_jobs, force=False, seed=0, q=None):
    d = data_for(ds, level)
    q = q or DATASETS[ds]["primary"]
    d_dir = os.path.join(OUT, ds, q, level, fam)
    os.makedirs(d_dir, exist_ok=True)
    stem = os.path.join(d_dir, f"{method}_s{seed}")
    if os.path.exists(stem + ".json") and not force:
        return json.load(open(stem + ".json"))
    fam_used = None if method.startswith("mlp_") else fam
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
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="seeds of the stochastic learners (RF, MLP)")
    a = ap.parse_args()
    for b in a.block:
        dss, fams, meths, level = BLOCKS[b]
        for ds in (a.datasets or dss):
            for fam in (a.families or fams):
                for m in (a.methods or meths):
                  if fam != "lr" and m in LR_ONLY:
                      continue
                  for seed in (a.seeds if fam == "rf" or m.startswith("mlp_") else [0]):  # LR and HGB are deterministic
                    r = run_one(ds, level, fam, m, a.n_jobs, force=a.force, seed=seed, q=a.q)
                    print(f"[{b}] {ds:10s} {fam:4s} {m:18s} s{seed} C={r['auc_C']:.3f} R={r['auc_R']:.3f} A={r['auc_agree']:.3f} "
                          f"rho={r['rho']:.3f}" + (f" eta={r['triad'].get('eta', float('nan')):.2f}" if 'triad' in r else "")
                          + f" ({r['seconds']:.0f}s)", flush=True)
    print("ALL DONE")
