"""Convergent and discriminant validity of every detector (multitrait reasoning, Campbell and Fiske 1959).

MultiPhysio-HRC asks after every task for state anxiety (STAI-Y1, the training questionnaire) and for the six NASA-TLX
items, among them physical demand, which is nearly unrelated to anxiety within participants on the full protocol.
A detector of the state should covary with anxiety and not with physical demand; a detector that has learned the
physiology of the tasks (movement, posture, exertion) covaries with physical demand.  For each detector we report the
within-participant partial Spearman correlations

    convergent    mean of rho(score, item | physical demand) over held-out state items (SAM arousal, NASA-TLX mental
                  demand, frustration); every detector is trained on STAI, so STAI itself is not a convergent item
    discriminant  rho(score, physical demand | anxiety)

and their participant-level bootstrap intervals, together with plain within-participant correlations with the
held-out questionnaires and per-condition means.  Scores are the cached LOSO scores of results/runs (seed means of
the stochastic families are averaged over seeds 0-2 at the level of the statistic).

    python scripts/discriminant.py        # writes results/discriminant.json
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import rankdata

from triad.evaluation import load_dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "results", "runs")
QS = ["q_stai", "q_physical", "q_nasa", "q_arousal", "q_mental", "q_temporal", "q_effort", "q_frustration", "q_valence"]
_TREE = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]
FAMS = {"lr": ["cond", "report", "cl", "simifeat", "raykar", "itriad", "mlp_gce", "mlp_sce",
               "mlp_forward", "mlp_coteach", "mlp_anl", "mlp_eps", "mlp_jal"],
        "hgb": _TREE, "rf": _TREE,
        "resnet": ["cond", "report", "raykar", "itriad"],
        "crnn": ["cond", "report", "raykar", "itriad"],
        "tfm": ["cond", "report", "raykar", "itriad"]}
STOCH = {"rf", "resnet", "crnn", "tfm"}
CONV = ["q_arousal", "q_mental", "q_frustration"]   # state items not used for training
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
    """Spearman partial correlation of a and b given c (rank residualisation)."""
    A, Bv, C = rankdata(a), rankdata(b), rankdata(c)
    return float(np.corrcoef(_res(A, C), _res(Bv, C))[0, 1])


def corr(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def load_scores(ds, fam, meth, session):
    seeds = (0, 1, 2) if (fam in STOCH or meth.startswith("mlp_")) else (0,)
    out = []
    for s in seeds:
        f = os.path.join(RUNS, ds, "q_stai", "task", fam, f"{meth}_s{s}.npz")
        if not os.path.exists(f):
            return None
        z = np.load(f, allow_pickle=True)
        pos = {k: i for i, k in enumerate(z["session"])}
        out.append(np.array([z["scores"][pos[k]] for k in session], float))
    return out


def stats(score_list, d, idx=None):
    """Statistics of one detector, averaged over its seeds; idx: bootstrap resample of session indices."""
    vals = []
    for s in score_list:
        sc = centred(s, d.subj)
        a, p = d.Qc["q_stai"], d.Qc["q_physical"]
        ok = np.isfinite(sc) & np.isfinite(a) & np.isfinite(p)
        ii = np.where(ok)[0] if idx is None else idx[ok[idx]]
        # convergent: items no method is trained on (SAM arousal, NASA-TLX mental demand, frustration), each given
        # physical demand; the training questionnaire (STAI) enters only as the control of the discriminant statistic
        conv = []
        for q in CONV:
            qc = d.Qc[q]
            okc = ok & np.isfinite(qc)
            kk = np.where(okc)[0] if idx is None else idx[okc[idx]]
            conv.append(pcorr(sc[kk], qc[kk], p[kk]))
        r = dict(conv=float(np.mean(conv)), conv_stai=pcorr(sc[ii], a[ii], p[ii]), disc=pcorr(sc[ii], p[ii], a[ii]))
        for q in QS:
            qc = d.Qc[q]
            okq = np.isfinite(sc) & np.isfinite(qc)
            jj = np.where(okq)[0] if idx is None else idx[okq[idx]]
            r[q] = corr(sc[jj], qc[jj])
        vals.append(r)
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def boot_index(d, rng):
    subs = np.unique(d.subj)
    pick = rng.choice(subs, len(subs), replace=True)
    return np.concatenate([np.where(d.subj == u)[0] for u in pick])


def per_condition(d, s):
    sc = centred(s, d.subj)
    out = {}
    for c in np.unique(d.cond):
        m = d.cond == c
        out[str(c)] = dict(score=float(np.nanmean(sc[m])), stai=float(np.nanmean(d.Qc["q_stai"][m])),
                           physical=float(np.nanmean(d.Qc["q_physical"][m])), design=int(d.design[m][0]))
    return out


ABL = ["itriad+noanchor", "itriad+noq", "itriad+noc", "itriad+nomarg", "itriad+eta0", "itriad+cq", "itriad+a0",
       "itriad+nocf", "itriad+noalpha"]


def ablations():
    """Point estimates and TRIAD-minus-ablation bootstrap intervals (500 resamples) for the TRIAD ablations."""
    path = os.path.join(ROOT, "results", "discriminant.json")
    res = json.load(open(path))
    for ds in ("mphrc_all", "mphrc"):
        d = load_dataset(ds, questionnaires=QS)
        rng = np.random.default_rng(1)
        idxs = [boot_index(d, rng) for _ in range(500)]
        full = load_scores(ds, "lr", "itriad", d.session)
        bf = [stats(full, d, ix) for ix in idxs]
        out = {}
        for m in ABL:
            sl = load_scores(ds, "lr", m, d.session)
            if sl is None:
                continue
            out[m] = stats(sl, d)
            bm = [stats(sl, d, ix) for ix in idxs]
            for k in ("conv", "disc"):
                dv = np.array([x[k] - y[k] for x, y in zip(bf, bm)])
                out[m][k + "_diff_ci"] = [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
            print(ds, m, f"{out[m]['conv']:+.3f}/{out[m]['disc']:+.3f}", flush=True)
        res[ds]["ablation"] = out
    json.dump(res, open(path, "w"), indent=1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ablation":
        return ablations()
    res = {}
    for ds in ("mphrc_all", "mphrc"):
        d = load_dataset(ds, questionnaires=QS)
        a, p = d.Qc["q_stai"], d.Qc["q_physical"]
        ok = np.isfinite(a) & np.isfinite(p)
        res[ds] = dict(q_corr_stai_physical=corr(a[ok], p[ok]), n_sessions=int(len(d.subj)),
                       n_participants=int(len(np.unique(d.subj))), fam={})
        rng = np.random.default_rng(0)
        idxs = [boot_index(d, rng) for _ in range(B)]
        for fam, meths in FAMS.items():
            S = {m: load_scores(ds, fam, m, d.session) for m in meths}
            S = {m: v for m, v in S.items() if v is not None}
            if "itriad" not in S or "cond" not in S:
                continue
            F = {}
            for m, sl in S.items():
                F[m] = stats(sl, d)
            # bootstrap of TRIAD minus every baseline (convergent and discriminant), and of each method's values
            bt = {m: [stats(S[m], d, ix) for ix in idxs[: (B if fam == "lr" else 500)]] for m in S}
            for m in S:
                for k in ("conv", "disc"):
                    v = np.array([b[k] for b in bt[m]])
                    F[m][k + "_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                    if m != "itriad":
                        dv = np.array([x[k] - y[k] for x, y in zip(bt["itriad"], bt[m])])
                        F[m][k + "_diff"] = float(F["itriad"][k] - F[m][k])
                        F[m][k + "_diff_ci"] = [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
            if fam == "lr":
                F["_per_condition"] = {m: per_condition(d, S[m][0]) for m in ("cond", "report", "itriad")}
            res[ds]["fam"][fam] = F
            print(ds, fam, " ".join(f"{m}:{F[m]['conv']:+.2f}/{F[m]['disc']:+.2f}" for m in S), flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "discriminant.json"), "w"), indent=1)
    print("ALL DONE")


if __name__ == "__main__":
    main()
