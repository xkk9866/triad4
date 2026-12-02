"""Semi-synthetic studies of the paper (three replicates per cell; --rep selects one).

Two generators with a known latent state S on real MultiPhysio-HRC physiology and participants:

  teacher    a classifier fitted to the real design gives P(S=1 | x); six synthetic conditions,
             one designed stressor fails (structured) or the design label is flipped at random (uniform).  Physiology
             depends on the synthetic condition only through S: the exclusion restriction holds by construction.
  inject     the real conditions and their real task physiology are kept; S is drawn per session from the efficacy
             of the real condition (designed stressors 0.85, the Tower of Hanoi pi_fail, calm conditions 0.10), and the
             state adds a shift of delta standard deviations to a random fifth of the features.  Physiology therefore
             carries task signatures unrelated to S *and* a state signature that no classifier defines.

Reports: q = alpha_i + beta S + N(0, 1), alpha_i ~ N(0, 3^2), beta set for a target report flip rate eps_R.

    python scripts/revision_semisynth.py --rep 0      -> results/revision_semisynth_s0.json (replicates 1, 2 likewise)
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from sklearn.metrics import roc_auc_score

from semi_synthetic import beta_for_eps, make_synthetic
from triad.evaluation import TaskData, load_dataset, loso, make_method

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
METHODS = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]


def _finish(d, X, cond, design, q, S):
    dd = TaskData("synthetic", X, cond, design, q[:, None], ["q_syn"], d.subj, d.session, feat_names=d.feat_names)
    R = np.full(len(q), np.nan)
    Qc = np.full(len(q), np.nan)
    for s in np.unique(d.subj):
        m = d.subj == s
        med = np.median(q[m])
        R[m] = np.where(q[m] > med, 1.0, np.where(q[m] < med, 0.0, np.nan))
        Qc[m] = q[m] - q[m].mean()
    dd.R["q_syn"], dd.Qc["q_syn"] = R, Qc
    ok = np.isfinite(R)
    info = dict(eps_R_emp=float((R[ok] != S[ok]).mean()), p_S=float(S.mean()),
                pi_true={str(c): float(S[cond == c].mean()) for c in np.unique(cond)})
    return dd, info


def make_inject(d, eps_R, pi_fail, delta, rng, fail="hanoi"):
    pis = {}
    for c in np.unique(d.cond):
        des = d.design[d.cond == c][0]
        pis[c] = (pi_fail if c == fail else 0.85) if des == 1 else 0.10
    S = (rng.random(len(d.subj)) < np.array([pis[c] for c in d.cond])).astype(int)
    k = max(3, d.X.shape[1] // 5)
    idx = rng.choice(d.X.shape[1], k, replace=False)
    shift = np.zeros(d.X.shape[1])
    shift[idx] = delta * rng.choice([-1.0, 1.0], k)
    X = d.X + S[:, None] * shift[None, :]
    alpha = dict(zip(np.unique(d.subj), rng.normal(0, 3.0, len(np.unique(d.subj)))))
    q = np.array([alpha[s] for s in d.subj]) + beta_for_eps(eps_R) * S + rng.normal(0, 1, len(S))
    return S, _finish(d, X, d.cond, d.design, q, S)


def run_cell(d, dd, S, info, meths, n_jobs, base):
    rows = []
    for m in meths:
        sc, ex = loso(m, dd, "q_syn", clf_family="lr", seed=0, n_jobs=n_jobs)
        full = make_method(m, "lr", 0)
        full.fit(dd.X, dd.cond, dd.design, dd.Q, dd.R["q_syn"], dd.subj)
        post = getattr(full, "gamma_", getattr(full, "mu_", getattr(full, "posterior_", None)))
        row = dict(base, method=m, auc_S=float(roc_auc_score(S, sc)),
                   auc_post=None if post is None else float(roc_auc_score(S, post)), **info)
        if hasattr(full, "pi_"):
            row["pi_hat"] = {str(c): float(v) for c, v in full.pi_.items()}
            row["eps_C_hat"] = float(full.eps_C_)
        if hasattr(full, "eta_"):
            row["eta"] = float(full.eta_)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("pi_true", "pi_hat")}, flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", default=["teacher_structured", "teacher_uniform", "inject"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--n_jobs", type=int, default=40)
    ap.add_argument("--rep", type=int, default=0, help="replicate: offsets every generator seed by 1000 * rep")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, "results", f"revision_semisynth_s{a.rep}.json")
    off = 1000 * a.rep
    d = load_dataset("mphrc", keep_windows=True)
    rows = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r["gen"], r.get("pi_fail"), r.get("eps_C"), r.get("delta"), r["eps_R"], r["method"]) for r in rows}
    for gen in a.gen:
        if gen == "teacher_structured":
            grid = [dict(pi_fail=pf, eps_R=eR) for pf in (0.5, 0.3) for eR in (0.2, 0.35)]
        elif gen == "teacher_uniform":
            grid = [dict(eps_C=eC, eps_R=eR) for eC in (0.05, 0.15, 0.30) for eR in (0.2, 0.35)]
        else:
            grid = [dict(pi_fail=pf, eps_R=eR, delta=dl) for dl in (0.25, 0.5) for pf in (0.5, 0.3) for eR in (0.2, 0.35)]
        for cell in grid:
            base = dict(gen=gen, pi_fail=cell.get("pi_fail"), eps_C=cell.get("eps_C"), delta=cell.get("delta"),
                        eps_R=cell["eps_R"], rep=a.rep)
            todo = [m for m in a.methods if (gen, base["pi_fail"], base["eps_C"], base["delta"], base["eps_R"], m) not in done]
            if not todo:
                continue
            if gen == "teacher_structured":  # fixed seeds of the structured-generator replicates
                rng = np.random.default_rng(off + int(10 * cell["eps_R"]) + 7 + int(100 * cell["pi_fail"]))
                dd, S, inf = make_synthetic(d, np.nan, cell["eps_R"], rng, mode="structured", pi_fail=cell["pi_fail"])
                info = dict(eps_R_emp=inf["eps_R_emp"], p_S=inf["p_S"], pi_true=inf["pi_true"])
            elif gen == "teacher_uniform":
                rng = np.random.default_rng(off + int(10 * cell["eps_R"]) + int(100 * cell["eps_C"]))
                dd, S, inf = make_synthetic(d, cell["eps_C"], cell["eps_R"], rng, mode="uniform")
                info = dict(eps_R_emp=inf["eps_R_emp"], eps_C_emp=inf["eps_C_emp"], p_S=inf["p_S"], pi_true=inf["pi_true"])
            else:
                rng = np.random.default_rng(off + int(1000 * cell["pi_fail"]) + int(10 * cell["eps_R"]) + int(100 * cell["delta"]))
                S, (dd, info) = make_inject(d, cell["eps_R"], cell["pi_fail"], cell["delta"], rng)
            rows += run_cell(d, dd, S, info, todo, a.n_jobs, base)
            json.dump(rows, open(a.out, "w"), indent=1)
    print("ALL DONE")
