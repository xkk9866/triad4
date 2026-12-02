"""Analyses of the paper that are not LOSO benchmarks.

  1. Variance decomposition of the primary report: participant, condition and residual shares (what a trait covariate
     could at most explain is the participant share).
  2. The paired comparison of the Introduction (Tower of Hanoi vs. rest on MultiPhysio-HRC).
  3. Efficacy of every condition with participant-bootstrap 95% intervals (the manipulation check TRIAD returns).
  4. Held-out ranking fidelity in the sensitivity analysis: Kendall tau between AUC_V and AUC_S across the published
     methods and TRIAD (replicate means of every cell).

    python scripts/revision_extras.py              -> results/revision_extras.json
    python scripts/revision_extras.py fidelity     -> recompute entry 4 only
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import kendalltau, ttest_rel

from triad.evaluation import DATASETS, load_dataset
from triad.model import TRIAD, _ScaledLR

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def variance_shares(d, q):
    v = d.Q[:, d.qnames.index(q)]
    ok = np.isfinite(v)
    v, s, c = v[ok], d.subj[ok], d.cond[ok]
    tot = np.var(v)
    # sequential sums of squares: participant means, then condition means of the participant-centred report
    pm = {k: v[s == k].mean() for k in np.unique(s)}
    vc = v - np.array([pm[k] for k in s])
    cm = {k: vc[c == k].mean() for k in np.unique(c)}
    res = vc - np.array([cm[k] for k in c])
    return dict(participant=float(1 - np.var(vc) / tot), condition=float((np.var(vc) - np.var(res)) / tot),
                residual=float(np.var(res) / tot))


def intro_example():
    d = load_dataset("mphrc")
    v = d.Q[:, d.qnames.index("q_stai")]
    a, b = [], []
    for s in np.unique(d.subj):
        h = v[(d.subj == s) & (d.cond == "hanoi")]
        r = v[(d.subj == s) & (d.cond == "rest")]
        if len(h) and len(r) and np.isfinite(h).all() and np.isfinite(r).all():
            a.append(h.mean()); b.append(r.mean())
    a, b = np.array(a), np.array(b)
    t = ttest_rel(a, b)
    return dict(n=int(len(a)), t=float(t.statistic), p=float(t.pvalue), df=int(len(a) - 1),
                same_or_less=int((a <= b).sum()), mean_hanoi=float(a.mean()), mean_rest=float(b.mean()))


def _fit_pi(d, q, idx):
    m = TRIAD(_ScaledLR(), tau=1.0, cross_fit=True, random_state=0)
    sub = np.concatenate(idx)
    # resampled participants get distinct identities so that each copy keeps its own baseline
    subj = np.concatenate([np.full(len(ix), f"b{k}") for k, ix in enumerate(idx)])
    m.fit(d.X[sub], d.cond[sub], d.design[sub], d.Q_for([q])[sub], d.R[q][sub], subj)
    return {str(c): float(v) for c, v in m.pi_.items()}


def efficacy_intervals(ds, B=200, n_jobs=28):
    d, q = load_dataset(ds), DATASETS[ds]["primary"]
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    full = _fit_pi(d, q, [by[s] for s in subs])
    rng = np.random.default_rng(0)
    draws = [[by[s] for s in rng.choice(subs, len(subs))] for _ in range(B)]
    boots = Parallel(n_jobs=n_jobs)(delayed(_fit_pi)(d, q, ix) for ix in draws)
    out = {}
    for c in full:
        vals = np.array([b[c] for b in boots if c in b])
        out[c] = dict(pi=full[c], lo=float(np.quantile(vals, 0.025)), hi=float(np.quantile(vals, 0.975)),
                      intent=int(np.round(np.mean(d.design[d.cond == c]))), n=int((d.cond == c).sum()))
    return out


def ranking_fidelity():
    import replicates
    rows = replicates.load("revision_sensitivity")
    cells = {}
    pub = {"cond", "report", "cl", "simifeat", "raykar", "itriad"}  # published methods, TRIAD
    for r in rows:
        if r["method"] in pub:
            cells.setdefault((r["kind"], r["eps_R"], r["level"]), []).append(r)
    out = {}
    for k, rs in cells.items():
        tau = kendalltau([r["auc_S"] for r in rs], [r["auc_V"] for r in rs]).correlation
        out[f"{k[0]}|{k[1]}|{k[2]}"] = float(tau)
    return out


if __name__ == "__main__":
    fn = os.path.join(ROOT, "results", "revision_extras.json")
    if sys.argv[1:] == ["fidelity"]:
        res = json.load(open(fn))
        res["fidelity"] = ranking_fidelity()
        json.dump(res, open(fn, "w"), indent=1)
        print({k: round(v, 2) for k, v in res["fidelity"].items()})
        sys.exit()
    res = dict(variance={}, intro=intro_example(), efficacy={}, fidelity=ranking_fidelity())
    for ds in ["mphrc", "wesad", "sensecobot", "mphrc_all", "swell", "wdd", "case", "cogload"]:
        res["variance"][ds] = variance_shares(load_dataset(ds), DATASETS[ds]["primary"])
        print(ds, res["variance"][ds], flush=True)
    print(res["intro"], flush=True)
    for ds in ["mphrc", "wesad", "sensecobot", "mphrc_all"]:
        res["efficacy"][ds] = efficacy_intervals(ds)
        print(ds, {c: (round(v["pi"], 2), round(v["lo"], 2), round(v["hi"], 2)) for c, v in res["efficacy"][ds].items()}, flush=True)
    json.dump(res, open(fn, "w"), indent=1)
    print({k: round(v, 2) for k, v in res["fidelity"].items()})
    print("ALL DONE")
