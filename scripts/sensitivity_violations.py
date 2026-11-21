"""Semi-synthetic sensitivity analysis of TRIAD's conditional-independence assumptions.

Starts from the structured semi-synthetic design of the paper (real MultiPhysio-HRC physiology and participants; six
synthetic conditions with efficacies (0.9, 0.85, pi_fail | 0.1, 0.12, 0.15), one failed stressor) and violates one
assumption at a time, with common random numbers: within a report-noise level eps_R, every violation level reuses the
same latent state S, conditions and noise draws, so differences between levels are due to the violation alone.

    demand   the condition acts on the report directly (demand characteristic):
             q = alpha_i + beta S + lam * beta * C + e,   C = design intent of the condition
    corr     report noise is correlated with physiological noise given the state:
             e = rho * u + sqrt(1 - rho^2) * N(0, 1),  u = a physiological nuisance (features projected on a direction
             orthogonal to the teacher, residualised to have equal sample means in the two states)
    xconf    the condition acts on physiology directly (movement / posture / task-specific response): the sessions
             of the failed stressor get a shift of omega SDs on a random fifth of the features, unrelated to S
    heldcorr as corr, and the held-out questionnaire shares the same physiological error component, so that the
             premise V independent of X given S of the held-out protocol fails

For every method and cell we record the deployed detector's LOSO AUC against S, the AUC of the training posterior
against S (latent-variable methods), AUC against the held-out questionnaire V, AUC on the design--report agreement
subset, and TRIAD's estimated efficacy of the failed stressor.

    python scripts/sensitivity_violations.py --kinds demand corr xconf heldcorr --eps_R 0.2 0.35
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from semi_synthetic import _shift_to_base_rate, beta_for_eps
from triad.evaluation import TaskData, load_dataset, loso, make_clf, make_method

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEVELS = {"demand": [0.0, 0.25, 0.5, 1.0], "corr": [0.0, 0.25, 0.5, 0.75], "xconf": [0.0, 0.5, 1.0, 2.0],
          "heldcorr": [0.0, 0.25, 0.5, 0.75]}
PIS = np.array([0.9, 0.85, 0.3, 0.1, 0.12, 0.15])
INTENT = np.array([1, 1, 1, 0, 0, 0])
NAMES = np.array(["stressA", "stressB", "stressFail", "calmA", "calmB", "calmC"])


def median_split(q, subj):
    R = np.full(len(q), np.nan)
    for s in np.unique(subj):
        m = subj == s
        med = np.median(q[m])
        R[m] = np.where(q[m] > med, 1.0, np.where(q[m] < med, 0.0, np.nan))
    return R


def base_draws(d, eps_R, seed):
    """Everything that does not depend on the violation: state, conditions, baselines, noise, confound direction."""
    rng = np.random.default_rng(seed)
    teacher = make_clf("lr").fit(d.X, np.where(d.design == 1, 1, 0))
    p = _shift_to_base_rate(teacher.predict_proba(d.X)[:, 1], PIS.mean())
    S = (rng.random(len(p)) < p).astype(int)
    p1, p0 = PIS / PIS.sum(), (1 - PIS) / (1 - PIS).sum()
    k = np.where(S == 1, rng.choice(6, size=len(S), p=p1), rng.choice(6, size=len(S), p=p0))
    # Residualising this projection on the binary state equalises its two sample means.
    # Higher moments can still vary by state. Mixing it into report error creates
    # a direct dependence of the report on physiology within the state.
    Xs = (d.X - d.X.mean(0)) / (d.X.std(0) + 1e-9)
    wt = teacher.est_.coef_.ravel()
    wt = wt / np.linalg.norm(wt)
    w = rng.normal(size=d.X.shape[1])
    w = w - (w @ wt) * wt
    u = Xs @ w
    u = u - np.polyval(np.polyfit(S, u, 1), S)
    u = (u - u.mean()) / u.std()
    subjects = np.unique(d.subj)
    alpha = dict(zip(subjects, rng.normal(0, 3.0, len(subjects))))
    a_i = np.array([alpha[s] for s in d.subj])
    alpha2 = dict(zip(subjects, rng.normal(0, 3.0, len(subjects))))
    a2_i = np.array([alpha2[s] for s in d.subj])
    n0, n2 = rng.normal(0, 1, len(S)), rng.normal(0, 1, len(S))
    feat = rng.random(d.X.shape[1]) < 0.2
    sign = np.where(rng.random(d.X.shape[1]) < 0.5, -1.0, 1.0)
    return dict(S=S, k=k, u=u, a_i=a_i, a2_i=a2_i, n0=n0, n2=n2, feat=feat, sign=sign, beta=beta_for_eps(eps_R),
                beta2=beta_for_eps(0.25))


def make_cell(d, b, kind, level):
    S, k = b["S"], b["k"]
    C = INTENT[k]
    cond = NAMES[k]
    e, e2 = b["n0"], b["n2"]
    if kind in ("corr", "heldcorr"):
        e = level * b["u"] + np.sqrt(1 - level ** 2) * b["n0"]
    if kind == "heldcorr":  # the held-out questionnaire shares the same physiological error component
        e2 = level * b["u"] + np.sqrt(1 - level ** 2) * b["n2"]
    q = b["a_i"] + b["beta"] * S + e
    if kind == "demand":
        q = q + level * b["beta"] * C
    q2 = b["a2_i"] + b["beta2"] * S + e2
    X = d.X.copy()
    if kind == "xconf" and level > 0:
        m = cond == "stressFail"
        X[np.ix_(m, b["feat"])] += level * b["sign"][b["feat"]][None, :]
    dd = TaskData("synthetic", X, cond, C, q[:, None], ["q_syn"], d.subj, d.session, feat_names=d.feat_names)
    R = median_split(q, d.subj)
    Qc = np.full(len(q), np.nan)
    for s in np.unique(d.subj):
        m = d.subj == s
        Qc[m] = q[m] - q[m].mean()
    dd.R["q_syn"], dd.Qc["q_syn"] = R, Qc
    V = median_split(q2, d.subj)
    return dd, S, V


def posterior_of(m):
    for att in ("gamma_", "mu_"):
        if hasattr(m, att):
            return np.asarray(getattr(m, att), float)
    return None


def _auc(y, s):
    ok = np.isfinite(y) & np.isfinite(s)
    return float(roc_auc_score(y[ok].astype(int), s[ok])) if ok.sum() > 3 and len(np.unique(y[ok])) == 2 else np.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mphrc")
    ap.add_argument("--kinds", nargs="+", default=["demand", "corr", "xconf", "heldcorr"])
    ap.add_argument("--eps_R", nargs="+", type=float, default=[0.2, 0.35])
    ap.add_argument("--methods", nargs="+", default=["cond", "report", "twohead", "ds", "raykar", "triad_cq", "triad"])
    ap.add_argument("--family", default="lr")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_jobs", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sensitivity_violations.json"))
    a = ap.parse_args()
    d = load_dataset(a.dataset)
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r["kind"], r["level"], r["eps_R"], r["method"]) for r in rows}
    cache = {}  # level-0 cells are identical across kinds (common random numbers): compute once
    for eR in a.eps_R:
        b = base_draws(d, eR, seed=a.seed * 1000 + int(100 * eR))
        for kind in a.kinds:
            for lev in LEVELS[kind]:
                dd, S, V = make_cell(d, b, kind, lev)
                agree = np.isfinite(dd.R["q_syn"]) & (dd.R["q_syn"] == dd.design)
                for meth in a.methods:
                    if (kind, lev, eR, meth) in done:
                        continue
                    key = (eR, meth) if lev == 0 and kind != "heldcorr" else None
                    if key is not None and key in cache:
                        row = dict(cache[key], kind=kind)
                    else:
                        # The archived sensitivity grid used the report-conditional likelihood
                        # for its "triad" row. Explicit "triadem" and "triadem_guarded" select
                        # the original first-sensor and CQ-referenced feature estimators.
                        estimator = meth
                        sc, ex = loso(estimator, dd, "q_syn", clf_family=a.family, seed=a.seed, n_jobs=a.n_jobs)
                        full = make_method(estimator, a.family, a.seed)
                        full.fit(dd.X, dd.cond, dd.design, dd.Q, dd.R["q_syn"], dd.subj)
                        post = posterior_of(full)
                        row = dict(kind=kind, level=lev, eps_R=eR, method=meth, auc_S=_auc(S.astype(float), sc),
                                   auc_V=_auc(V, sc), auc_R=_auc(dd.R["q_syn"], sc),
                                   auc_agree=_auc(np.where(agree, dd.design, np.nan).astype(float), sc),
                                   auc_post=_auc(S.astype(float), post) if post is not None else None)
                        if hasattr(full, "pi_"):
                            row["pi_hat"] = {str(c): float(v) for c, v in full.pi_.items()}
                            row["pi_true"] = {str(c): float(S[dd.cond == c].mean()) for c in np.unique(dd.cond)}
                        if key is not None:
                            cache[key] = row
                    rows.append(row)
                    json.dump(rows, open(a.out, "w"), indent=1)
                    print(f"eps_R={eR:.2f} {kind:8s} lev={lev:4.2f} {meth:9s} S={row['auc_S']:.3f} post={row['auc_post'] if row['auc_post'] is None else round(row['auc_post'], 3)} "
                          f"V={row['auc_V']:.3f} agree={row['auc_agree']:.3f}"
                          + (f" pi_fail={row['pi_hat'].get('stressFail', np.nan):.2f}" if "pi_hat" in row else ""), flush=True)
                # held-out ranking fidelity for this cell
                cell = [r for r in rows if r["kind"] == kind and r["level"] == lev and r["eps_R"] == eR]
                if len(cell) >= 3:
                    tau = kendalltau([r["auc_S"] for r in cell], [r["auc_V"] for r in cell]).correlation
                    print(f"   ranking fidelity (Kendall tau AUC_V vs AUC_S over {len(cell)} methods) = {tau:.2f}", flush=True)
    print("saved", a.out)
    print("ALL DONE")
