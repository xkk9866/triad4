"""Real-data stress test on every corpus: what if the experimenter had been wrong about one condition?

Physiology and questionnaires are untouched.  For each condition with a stated design intent in turn, that intent is
inverted (a calm condition is declared a stressor, or a stressor is declared calm), every method is retrained on the
altered design, leave-one-subject-out, and scored against the *original* design (AUC_C0), against the report split
(AUC_R) and against the held-out questionnaires.  The report-only model does not use the design and is the flat
reference.  Scores are cached so that paired participant-bootstrap intervals can be computed for the averages over
scenarios.

    python scripts/intent_flip.py                -> results/intent_flip/<corpus>.npz, results/intent_flip.json
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from corruption import scenarios
from triad.evaluation import _auc, load_dataset, loso

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "intent_flip")
PRIMARY = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "mphrc_all": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
           "sensecobot": ("q_nasaAB", []), "wdd": ("q_stress", []), "cogload": ("q_tlx", []), "case": ("q_arousal", []), "swell": ("q_stress", ["q_effort", "q_arousal"])}
METHODS = ["cond", "report", "twohead", "filter", "ds", "raykar", "condmean", "triadem", "itriad"]
REF = "itriad"  # the TRIAD of the revised paper; "triadem" is the first-submission detector (ablation)


def run(ds, family, n_jobs):
    d = load_dataset(ds)
    q, _ = PRIMARY[ds]
    f = os.path.join(OUT, f"{ds}_{family}.npz")
    S = dict(np.load(f, allow_pickle=True)) if os.path.exists(f) else {}
    for tag, dd, info in [("clean", d, {})] + list(scenarios(d, "flip", [])):
        for m in METHODS:
            k = f"{tag}|{m}"
            if k in S:
                continue
            if m == "report" and "clean|report" in S:
                S[k] = S["clean|report"]
                continue
            S[k] = loso(m, dd, q, clf_family=family, seed=0, n_jobs=n_jobs)[0]
            np.savez_compressed(f, **S)
        print(ds, tag, " ".join(f"{m}={_auc(np.where(d.design >= 0, d.design, np.nan).astype(float), S[f'{tag}|{m}']):.3f}" for m in METHODS), flush=True)
    return d, S


def summarise(ds, d, S, B=1000, seed=0):
    q, held = PRIMARY[ds]
    d0 = np.where(d.design >= 0, d.design, np.nan).astype(float)
    labels = {"C0": d0, "R": d.R[q]}
    for h in held:
        labels["H_" + h] = d.R[h]
    tags = sorted({k.split("|")[0] for k in S if not k.startswith("clean")})

    def stat(idx):
        o = {}
        for m in METHODS:
            for name, y in labels.items():
                v = [_auc(y[idx], S[f"{t}|{m}"][idx]) for t in tags]
                o[(m, name, "mean")] = float(np.nanmean(v))
                o[(m, name, "worst")] = float(np.nanmin(v))
                o[(m, name, "clean")] = _auc(y[idx], S[f"clean|{m}"][idx])
        return o

    full = stat(np.arange(len(d.subj)))
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    draws = [stat(np.concatenate([by[s] for s in rng.choice(subs, len(subs))])) for _ in range(B)]
    res = dict(n_flips=len(tags), flips=tags, methods={})
    for m in METHODS:
        e = {}
        for name in labels:
            for kind in ("clean", "mean", "worst"):
                e[f"{name}_{kind}"] = full[(m, name, kind)]
            if m != REF:
                for kind in ("mean", "worst"):
                    diff = np.array([x[(REF, name, kind)] - x[(m, name, kind)] for x in draws])
                    diff = diff[np.isfinite(diff)]
                    e[f"{name}_{kind}_triad_minus"] = dict(est=full[(REF, name, kind)] - full[(m, name, kind)],
                                                         ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])
        res["methods"][m] = e
    # per-flip detail for the two headline methods
    res["per_flip"] = {t: {m: dict(C0=_auc(d0, S[f"{t}|{m}"]), R=_auc(d.R[q], S[f"{t}|{m}"])) for m in METHODS} for t in tags}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(PRIMARY))
    ap.add_argument("--family", default="lr")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--out", default=None, help="summary JSON (default results/intent_flip_rev_<family>.json)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jf = a.out or os.path.join(ROOT, "results", f"intent_flip_rev_{a.family}.json")
    out = json.load(open(jf)) if os.path.exists(jf) else {}
    for ds in a.datasets:
        d, S = run(ds, a.family, a.n_jobs)
        out[ds] = summarise(ds, d, S)
        json.dump(out, open(jf, "w"), indent=1)
        r = out[ds]["methods"]
        print(f"== {ds}: {out[ds]['n_flips']} flips | " + " | ".join(
            f"{m} C0 {r[m]['C0_clean']:.3f}->{r[m]['C0_mean']:.3f} (worst {r[m]['C0_worst']:.3f}) R {r[m]['R_mean']:.3f}" for m in METHODS), flush=True)
        for m in ("cond", "raykar", "twohead"):
            e = r[m]
            print(f"   TRIAD - {m}: C0 mean {e['C0_mean_triad_minus']['est']:+.3f} {[round(x, 3) for x in e['C0_mean_triad_minus']['ci']]} "
                  f"worst {e['C0_worst_triad_minus']['est']:+.3f} {[round(x, 3) for x in e['C0_worst_triad_minus']['ci']]} "
                  f"R mean {e['R_mean_triad_minus']['est']:+.3f} {[round(x, 3) for x in e['R_mean_triad_minus']['ci']]}", flush=True)
