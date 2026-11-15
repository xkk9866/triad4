"""Non-inferiority (two one-sided tests) of TRIAD against each baseline from the cached LOSO scores.

For each comparison the participant-level paired bootstrap (2,000 resamples, seed 0) gives the distribution of
AUC(TRIAD) - AUC(baseline).  TRIAD is declared non-inferior at margin Delta when the lower end of the two-sided
(1 - 2 alpha) interval exceeds -Delta, which is the one-sided test of H0: diff <= -Delta at level alpha (and, together
with the upper end below +Delta, the TOST for equivalence).  The family of non-inferiority claims made in the paper is
corrected by Bonferroni: with k claims the interval is the two-sided (1 - 2 alpha / k) percentile interval.
We also report, for every comparison, the smallest margin at which non-inferiority would hold (minus the lower bound).

    python scripts/noninferiority.py            -> results/noninferiority.json, paper/tables/noninferiority.tex
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import norm

from triad.evaluation import _auc, _metric_labels, load_dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRIMARY = {"mphrc": "q_stai", "wesad": "q_stai6", "sensecobot": "q_nasaAB", "mphrc_all": "q_stai"}
LABEL = {"mphrc": "MultiPhysio-HRC", "wesad": "WESAD", "sensecobot": "SenseCobot", "mphrc_all": "MultiPhysio-HRC (day 1+2)"}
BASE = {"cond": "Condition-only (B1)", "twohead": "Two-head (B4)", "raykar": "Raykar (B8)", "ds": "Dawid--Skene (B7)",
        "filter": "Agreement filter (B6)", "report": "Report-only (B2)"}
METRICS = [("auc_C", "AUC$_C$"), ("auc_R", "AUC$_R$"), ("auc_agree", "AUC$_\\cap$")]
DELTA = 0.03  # declared margin (AUC points), see the paper's Section 6.1
ALPHA = 0.05


def scores(ds, method, fam="lr", q=None):
    q = q or PRIMARY[ds]
    z = np.load(os.path.join(ROOT, "results", "runs", ds, q, "task", fam, f"{method}_s0.npz"), allow_pickle=True)
    return z["scores"], z["session"]


def boot(sa, sb, d, q, metric, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    idx = {s: np.where(d.subj == s)[0] for s in subs}
    y = _metric_labels(d, q, metric)
    point = _auc(y, sa) - _auc(y, sb)
    out = []
    for _ in range(B):
        pick = rng.choice(subs, len(subs), replace=True)
        ii = np.concatenate([idx[s] for s in pick])
        a, b = _auc(y[ii], sa[ii]), _auc(y[ii], sb[ii])
        if np.isfinite(a) and np.isfinite(b):
            out.append(a - b)
    return point, np.array(out)


if __name__ == "__main__":
    rows = []
    for ds in ["mphrc", "wesad", "sensecobot", "mphrc_all"]:
        d = load_dataset(ds)
        q = PRIMARY[ds]
        st, sess = scores(ds, "triad")
        assert (sess == d.session).all()
        for b in BASE:
            sb, _ = scores(ds, b)
            for met, _ in METRICS:
                pt, dist = boot(st, sb, d, q, met)
                rows.append(dict(dataset=ds, baseline=b, metric=met, diff=float(pt), boot=dist.tolist()))
        print(ds, "done", flush=True)
    # family of claims: TRIAD vs B1 on the three datasets with a clean design, three label axes (WESAD's design axis and
    # agreement subset are at 1.000 for both methods and carry no information; they are kept in the family regardless)
    fam = [r for r in rows if r["baseline"] == "cond" and r["dataset"] != "mphrc_all"]
    k = len(fam)
    for r in rows:
        dist = np.array(r.pop("boot"))
        lo90, hi90 = np.percentile(dist, [100 * ALPHA, 100 * (1 - ALPHA)])
        a_b = ALPHA / k
        loB, hiB = np.percentile(dist, [100 * a_b, 100 * (1 - a_b)])
        lo95, hi95 = np.percentile(dist, [2.5, 97.5])
        sd = float(dist.std())
        # planning: participants needed for the corrected one-sided test to reach the margin with 80% power if the
        # true difference were zero (bootstrap SD scales as 1/sqrt(n)): n_req = n * ((z_{1-a/k} + z_{0.8}) sd / Delta)^2
        n_part = len(np.unique(load_dataset(r["dataset"]).subj))
        z = norm.ppf(1 - ALPHA / k) + norm.ppf(0.8)
        n_req = int(np.ceil(n_part * (z * sd / DELTA) ** 2)) if sd > 1e-6 else 0
        r.update(lo90=float(lo90), hi90=float(hi90), loB=float(loB), hiB=float(hiB), lo95=float(lo95), hi95=float(hi95),
                 min_margin=float(max(0.0, -lo90)), min_margin_bonf=float(max(0.0, -loB)), ni=bool(lo90 > -DELTA),
                 ni_bonf=bool(loB > -DELTA), ni_bonf_02=bool(loB > -0.02), ni_bonf_05=bool(loB > -0.05),
                 equiv=bool(lo90 > -DELTA and hi90 < DELTA), sd=sd, n_part=n_part, n_req=n_req)
    out = os.path.join(ROOT, "results", "noninferiority.json")
    json.dump(dict(delta=DELTA, alpha=ALPHA, k_family=k, rows=rows), open(out, "w"), indent=1)
    for r in rows:
        if r["baseline"] in ("cond", "twohead", "raykar"):
            print(f"{r['dataset']:10s} {r['baseline']:8s} {r['metric']:9s} diff={r['diff']:+.3f} 90%=[{r['lo90']:+.3f},{r['hi90']:+.3f}] "
                  f"bonf=[{r['loB']:+.3f},{r['hiB']:+.3f}] minmargin={r['min_margin']:.3f} NI={r['ni']} NIbonf={r['ni_bonf']}")
    # LaTeX: TRIAD vs B1 (the family of the claim) and vs the two strongest other baselines
    yn = lambda b: "yes" if b else "no"
    L = ["\\begin{tabular}{llccccccccc}", "\\toprule",
         " & & & & & \\multicolumn{2}{c}{min.\\ margin} & \\multicolumn{3}{c}{NI, corrected, at margin} & \\\\",
         "\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}",
         "Dataset & Metric & $\\Delta$ & 90\\% CI & Bonferroni CI & uncorr. & corr. & 0.02 & \\textbf{0.03} & 0.05 & $n$ for 0.03 \\\\", "\\midrule"]
    for ds in ["mphrc", "wesad", "sensecobot"]:
        for met, ml in METRICS:
            r = next(x for x in rows if x["dataset"] == ds and x["baseline"] == "cond" and x["metric"] == met)
            nreq = "--" if r["n_req"] == 0 else str(r["n_req"])
            L.append(f"{LABEL[ds] if met == 'auc_C' else ''} & {ml} & {r['diff']:+.3f} & [{r['lo90']:+.3f}, {r['hi90']:+.3f}] & "
                     f"[{r['loB']:+.3f}, {r['hiB']:+.3f}] & {r['min_margin']:.3f} & {r['min_margin_bonf']:.3f} & "
                     f"{yn(r['ni_bonf_02'])} & {yn(r['ni_bonf'])} & {yn(r['ni_bonf_05'])} & {nreq} \\\\")
        if ds != "sensecobot":
            L.append("\\addlinespace[2pt]")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(ROOT, "paper", "tables", "noninferiority.tex"), "w").write("\n".join(L) + "\n")
    print("saved", out)
