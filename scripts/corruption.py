"""Real-data stress test: corrupt the experimenter's design, keep everything the participants produced.

Physiology and questionnaires are untouched; only what the protocol *claims* is changed, in one of two ways:

  flip    the design intent of one whole condition is inverted (a calm condition is declared a stressor, or a stressor
          is declared calm) -- one scenario per condition, i.e. "what if this manipulation had not done what the
          experimenter believed";
  log     every session is, with probability eps, logged under a random condition of the opposite intent -- protocol-log
          noise at the level of single sessions.

Every method is trained on the corrupted design and evaluated, leave-one-subject-out, against the *original* design
(AUC_C0), the report split (AUC_R), the agreement subset of the original design (AUC_cap0) and the held-out
questionnaires (AUC_H).  No latent state is constructed and no questionnaire is generated.

  python scripts/corruption.py --datasets mphrc wesad sensecobot --mode flip
  python scripts/corruption.py --datasets mphrc wesad sensecobot --mode log --eps 0.1 0.2 0.3
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.metrics import roc_auc_score

from triad.evaluation import DATASETS, load_dataset, loso

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HELD = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
        "sensecobot": ("q_nasaAB", []), "mphrc_all": ("q_stai", ["q_nasa", "q_arousal"])}


def _auc(y, s):
    ok = np.isfinite(y)
    if ok.sum() < 3 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok].astype(int), s[ok]))


def scenarios(d, mode, eps_list, seed=0):
    """Yield (tag, corrupted TaskData, info)."""
    if mode == "flip":
        for c in np.unique(d.cond):
            m = d.cond == c
            if not (d.design[m] >= 0).all():
                continue
            dd = copy.copy(d)
            dd.design = d.design.copy()
            dd.design[m] = 1 - d.design[m]
            if len(np.unique(dd.design[dd.design >= 0])) < 2:
                continue  # the corrupted design would have a single class left
            yield f"flip:{c}", dd, dict(cond=str(c), intent=int(d.design[m][0]), n=int(m.sum()))
    else:
        rng = np.random.default_rng(seed)
        conds = np.unique(d.cond)
        intent = {c: int(np.round(d.design[d.cond == c].mean())) for c in conds if (d.design[d.cond == c] >= 0).all()}
        pool = {k: np.array([c for c, v in intent.items() if v == k]) for k in (0, 1)}
        for eps in eps_list:
            dd = copy.copy(d)
            dd.design, dd.cond = d.design.copy(), d.cond.copy()
            hit = (rng.random(len(d.cond)) < eps) & (d.design >= 0)
            for j in np.where(hit)[0]:
                k = 1 - int(d.design[j])
                dd.cond[j] = rng.choice(pool[k])
                dd.design[j] = k
            yield f"log:{eps:.2f}", dd, dict(eps=float(eps), realised=float(hit.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["mphrc", "wesad", "sensecobot"])
    ap.add_argument("--mode", default="flip", choices=["flip", "log"])
    ap.add_argument("--eps", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    ap.add_argument("--family", default="lr")
    ap.add_argument("--methods", nargs="+", default=["cond", "report", "twohead", "filter", "ds", "raykar", "triadem", "triad+cq", "triad"])
    ap.add_argument("--n_jobs", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", f"corruption_{a.mode}_{a.family}.json")
    rows = json.load(open(out)) if os.path.exists(out) else []
    if a.force:
        rows = [r for r in rows if not (r["dataset"] in a.datasets and r["method"] in a.methods)]
    done = {(r["dataset"], r["scenario"], r["method"]) for r in rows}
    for ds in a.datasets:
        d = load_dataset(ds)
        q, held = HELD[ds]
        d0 = d.design.astype(float)
        d0[d0 < 0] = np.nan
        R = d.R[q]
        cap0 = np.where(np.isfinite(d0) & np.isfinite(R) & (d0 == R), d0, np.nan)
        for tag, dd, info in [("clean", d, {})] + list(scenarios(d, a.mode, a.eps)):
            for m in a.methods:
                if (ds, tag, m) in done:
                    continue
                sc, ex = loso(m, dd, q, clf_family=a.family, seed=0, n_jobs=a.n_jobs)
                row = dict(dataset=ds, scenario=tag, method=m, family=a.family, auc_C0=_auc(d0, sc), auc_R=_auc(R, sc),
                           auc_cap0=_auc(cap0, sc), **{f"auc_H_{h}": _auc(d.R[h], sc) for h in held}, **info)
                if ex and ex[0] and "pi" in ex[0]:
                    row["pi"] = {str(k): float(np.mean([e["pi"][k] for e in ex if k in e["pi"]])) for k in ex[0]["pi"]}
                    row["eps_C"] = float(np.mean([e["eps_C"] for e in ex]))
                    if "eta" in ex[0]:
                        row["eta"] = float(np.mean([e["eta"] for e in ex]))
                rows.append(row)
                json.dump(rows, open(out, "w"), indent=1)
                hs = " ".join(f"{row[f'auc_H_{h}']:.3f}" for h in held)
                print(f"{ds:10s} {tag:18s} {m:10s} C0={row['auc_C0']:.3f} R={row['auc_R']:.3f} cap0={row['auc_cap0']:.3f} H=[{hs}]", flush=True)
    print("saved", out)
