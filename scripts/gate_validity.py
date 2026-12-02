"""Convergent and discriminant validity on MultiPhysio-HRC without circularity.

Every detector is trained on state anxiety (STAI-Y1).  Convergent validity uses only items no method was trained on:
SAM arousal, NASA-TLX mental demand and frustration, each as a within-participant partial Spearman correlation with the
detector score given physical demand.  Discriminant validity is the partial correlation with physical demand given
anxiety.  Participant bootstrap (B = 2000) of GATE minus every baseline.  Writes results/gate/validity.json.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from gate_eval import METHODS, load_scores  # noqa: E402
from gate_real import get_data  # noqa: E402

CONV = ["q_arousal", "q_mental", "q_frustration"]
QS = ["q_stai", "q_physical"] + CONV
B = 2000


def centred(v, subj):
    out = np.full(len(v), np.nan)
    for u in np.unique(subj):
        m = (subj == u) & np.isfinite(v)
        if m.sum() >= 2:
            out[m] = v[m] - v[m].mean()
    return out


def _res(y, x):
    X = np.c_[np.ones_like(x), x]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def pcorr(a, b, c):
    A, Bv, C = rankdata(a), rankdata(b), rankdata(c)
    return float(np.corrcoef(_res(A, C), _res(Bv, C))[0, 1])


def stats(s, Q, idx):
    out = {q: pcorr(s[idx], Q[q][idx], Q["q_physical"][idx]) for q in CONV}
    out["conv"] = float(np.mean([out[q] for q in CONV]))
    out["disc"] = pcorr(s[idx], Q["q_physical"][idx], Q["q_stai"][idx])
    out["stai"] = pcorr(s[idx], Q["q_stai"][idx], Q["q_physical"][idx])
    return out


def main():
    from triad.evaluation import load_dataset
    res = {}
    for ds in ["mphrc_all", "mphrc"]:
        d = get_data(ds)
        full = load_dataset(ds, questionnaires=QS)
        assert (full.session == d.session).all()
        subj = d.subj
        Q = {q: centred(full.Q[:, QS.index(q)], subj) for q in QS}
        ok = np.all([np.isfinite(Q[q]) for q in QS], 0)
        scores = {m: load_scores("real", ds, "q_stai", m) for m in METHODS}
        scores = {m: centred(s, subj) for m, s in scores.items() if s is not None}
        idx0 = np.where(ok)[0]
        r = {"n": int(ok.sum()), "rho_stai_physical": pcorr(Q["q_stai"][ok], Q["q_physical"][ok], np.zeros(ok.sum()))}
        for m, s in scores.items():
            r[m] = stats(s, Q, idx0)
        # participant bootstrap of GATE - baseline
        rng = np.random.default_rng(0)
        S = np.unique(subj[ok])
        pos = {u: idx0[subj[idx0] == u] for u in S}
        draws = {m: {"conv": [], "disc": []} for m in scores if m != "GATE"}
        for _ in range(B):
            ii = np.concatenate([pos[u] for u in rng.choice(S, len(S))])
            g = stats(scores["GATE"], Q, ii)
            for m in draws:
                b = stats(scores[m], Q, ii)
                draws[m]["conv"].append(g["conv"] - b["conv"])
                draws[m]["disc"].append(g["disc"] - b["disc"])
        for m, v in draws.items():
            for k in ("conv", "disc"):
                a = np.array(v[k])
                r[m][f"{k}_diff"] = r["GATE"][k] - r[m][k]
                r[m][f"{k}_ci"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        res[ds] = r
        print(ds, "rho(stai, physical)=%.3f" % r["rho_stai_physical"])
        for m in scores:
            x = r[m]
            extra = "" if m == "GATE" else " diff conv %+.3f [%+.3f,%+.3f] disc %+.3f [%+.3f,%+.3f]" % (
                x["conv_diff"], *x["conv_ci"], x["disc_diff"], *x["disc_ci"])
            print(f"  {m:12s} conv={x['conv']:+.3f} disc={x['disc']:+.3f} stai={x['stai']:+.3f}{extra}", flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "gate", "validity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
