"""Metrics of the real-data runs under instrument rotation.

For every corpus and every training instrument q: AUC against the design (C), against the training report (R),
against each held-out instrument of the corpus (H: mean over the instruments the method was not trained on) and on the
sessions where design and report agree (A).  Corpus-level numbers average the rotations.  Participant bootstrap of
GATE minus each baseline on H (mean over rotations and held-out instruments).  Writes results/gate/<out>.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from gate_real import ALL, INSTR, get_data  # noqa: E402

METHODS = ["Cond", "Report", "CoNAL", "WeaSEL", "SOP", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix", "GroupDRO",
           "GeoCrowdNet-C", "CoNAL-C", "CCC-C", "GATE"]


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(y) & np.isfinite(s)
    if ok.sum() < 3 or len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok].astype(int), s[ok]))


def labels(d, q0, design=None):
    des = (d.design if design is None else design).astype(float)
    des[des < 0] = np.nan
    out = {"C": des, "R": d.R[q0]}
    for q in INSTR[d.name]:
        if q != q0:
            out["H:" + q] = d.R[q]
    agree = np.isfinite(des) & np.isfinite(out["R"]) & (des == out["R"])
    out["A"] = np.where(agree, des, np.nan)
    return out


def metric_set(s, lab):
    m = {k: auc(y, s) for k, y in lab.items()}
    h = [v for k, v in m.items() if k.startswith("H:")]
    m["H"] = float(np.mean(h)) if h else np.nan
    return m


def boot_pairs(pairs, subj, B=2000, seed=0):
    """pairs: list of (score_a, score_b, label); participant bootstrap of the mean AUC difference."""
    rng = np.random.default_rng(seed)
    S = np.unique(subj)
    idx = {s: np.where(subj == s)[0] for s in S}
    diffs = []
    for _ in range(B):
        ii = np.concatenate([idx[s] for s in rng.choice(S, len(S))])
        v = [auc(y[ii], a[ii]) - auc(y[ii], b[ii]) for a, b, y in pairs]
        v = [x for x in v if np.isfinite(x)]
        if v:
            diffs.append(np.mean(v))
    diffs = np.array(diffs)
    point = np.mean([auc(y, a) - auc(y, b) for a, b, y in pairs])
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def load_scores(sub, ds, q0, m, tag=""):
    p = os.path.join(ROOT, "results", "gate", sub, ds, q0, f"{m}{tag}.npy")
    return np.load(p) if os.path.exists(p) else None


def main(sub="real", methods=METHODS, out="real_metrics.json", B=0, ref="GATE"):
    res = {}
    for ds in ALL:
        d = get_data(ds)
        res[ds] = {"rot": {}}
        scores = {}
        for q0 in INSTR[ds]:
            lab = labels(d, q0)
            res[ds]["rot"][q0] = {}
            for m in methods:
                s = load_scores(sub, ds, q0, m)
                if s is None:
                    continue
                scores[(q0, m)] = s
                res[ds]["rot"][q0][m] = metric_set(s, lab)
        agg = {}
        for m in methods:
            rows = [res[ds]["rot"][q][m] for q in INSTR[ds] if m in res[ds]["rot"][q]]
            if rows:
                agg[m] = {k: float(np.nanmean([r[k] for r in rows])) if any(np.isfinite(r[k]) for r in rows) else np.nan
                          for k in ("C", "R", "H", "A")}
                agg[m]["R1"] = res[ds]["rot"][INSTR[ds][0]][m]["R"] if m in res[ds]["rot"][INSTR[ds][0]] else np.nan
        res[ds]["agg"] = agg
        if B and len(INSTR[ds]) > 1:
            for m in methods:
                if m == ref or m not in agg:
                    continue
                pairs = []
                for q0 in INSTR[ds]:
                    if (q0, ref) in scores and (q0, m) in scores:
                        lab = labels(d, q0)
                        pairs += [(scores[(q0, ref)], scores[(q0, m)], y) for k, y in lab.items() if k.startswith("H:")]
                agg[m]["boot_H"] = boot_pairs(pairs, d.subj, B)
    json.dump(res, open(os.path.join(ROOT, "results", "gate", out), "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(B=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    for ds, v in r.items():
        print(ds)
        for m, mm in v["agg"].items():
            print(f"  {m:12s} C={mm['C']:.3f} R1={mm['R1']:.3f} R={mm['R']:.3f} H={mm['H']:.3f} A={mm['A']:.3f}")
