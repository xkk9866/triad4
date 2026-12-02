"""Pooled held-out validity across corpora, and a data-driven bound on the held-out protocol's assumption.

(1) Pooled test.  Every corpus with a sound design and at least one held-out questionnaire that is a separate
    instrument from the training questionnaire enters (declared rule): MultiPhysio-HRC day 1 (STAI -> NASA-TLX, SAM
    arousal), WESAD (STAI-6 -> PANAS negative affect, SAM arousal), SenseCobot (NASA-TLX A -> NASA-TLX B) and SWELL-KW
    (stress rating -> RSME mental effort, SAM arousal).  CogLoad's held-out items are subscales of its training
    composite (r = 0.82-0.83) and CASE's only other rating is valence, a different construct; Stress-and-Exercise has a
    single rating.  For TRIAD minus each baseline the statistic is the participant-weighted mean over corpora of the
    corpus mean held-out AUC difference; its interval resamples participants within each corpus (2,000 draws).

(2) Assumption bound.  The held-out ranking fails when the held-out questionnaire's error shares a physiological
    component with the training report (Section 6.6(d); Kendall tau between held-out and true rankings stays >= 0.36
    for a shared-error correlation of 0.25 and drops to <= 0.14 at 0.5).  We estimate, on the real data, how well
    physiology predicts the held-out questionnaire beyond participant and condition: two-way (participant + condition)
    residuals of the questionnaire are regressed on two-way residuals of the features with leave-one-subject-out ridge
    regression, and the statistic is the correlation between the out-of-fold prediction and the residual.  The state
    itself contributes to it, so it is an upper bound on the error component that physiology can predict.  The same
    statistic is computed on the semi-synthetic sensitivity cells, where the shared-error correlation is known, to
    express the bound on that scale.

    python scripts/heldout_pooled.py            -> results/heldout_pooled.json, paper/tables/heldout_pooled.tex
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

import revision_tables as T
from triad.evaluation import _auc, load_dataset

ROOT = T.ROOT
# sound designs with convergent held-out views (SenseCobot's physical-demand item is a discriminant item)
POOL = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
        "swell": ("q_stress", ["q_effort", "q_arousal"])}
BASE = list(T.PUB)  # the labelling conventions and the published baselines
FAMS = ["lr", "hgb", "rf"]
NB = 2000


def corpus_auc(d, held, ss, idx=None):
    """Mean over held-out questionnaires of the seed-mean AUC (on the resampled sessions idx)."""
    v = []
    for qe in held:
        y = d.R[qe] if idx is None else d.R[qe][idx]
        v.append(np.mean([_auc(y, s if idx is None else s[idx]) for s in ss]))
    return float(np.mean(v))


# Sensitivity to the inclusion rule: the full MultiPhysio-HRC protocol (failed design) in place of day 1.
POOL_ALL = {"mphrc_all": ("q_stai", ["q_nasa", "q_arousal"]), **{k: v for k, v in POOL.items() if k != "mphrc"}}


def pooled(fam, rng_seed=0, pool=None):
    rng = np.random.default_rng(rng_seed)
    pool = pool or POOL
    # methods with runs for this family on every corpus of the pool (the gradient-trained baselines are LR only)
    meths = [m for m in BASE + ["itriad"] if all(T.seed_scores(ds, m, fam, q=qt) is not None for ds, (qt, _) in pool.items())]
    base = [m for m in meths if m != "itriad"]
    corp = {}
    for ds, (qt, held) in pool.items():
        d = T.data(ds)
        ss = {m: T.seed_scores(ds, m, fam, q=qt) for m in meths}
        subs = np.unique(d.subj)
        by = {s: np.where(d.subj == s)[0] for s in subs}
        corp[ds] = dict(d=d, held=held, ss=ss, subs=subs, by=by, n=len(subs))
    N = sum(c["n"] for c in corp.values())
    point = {m: sum(c["n"] * corpus_auc(c["d"], c["held"], c["ss"][m]) for c in corp.values()) / N for m in meths}
    draws = {m: [] for m in meths}
    for _ in range(NB):
        acc = {m: 0.0 for m in meths}
        for c in corp.values():
            idx = np.concatenate([c["by"][s] for s in rng.choice(c["subs"], c["n"])])
            for m in meths:
                acc[m] += c["n"] * corpus_auc(c["d"], c["held"], c["ss"][m], idx)
        for m in meths:
            draws[m].append(acc[m] / N)
    out = dict(n_participants=N, corpora={ds: c["n"] for ds, c in corp.items()}, auc=point, diff={})
    t = np.asarray(draws["itriad"])
    for b in base:
        dlt = t - np.asarray(draws[b])
        lo, hi = np.quantile(dlt, [0.025, 0.975])
        loB, hiB = np.quantile(dlt, [0.025 / len(base), 1 - 0.025 / len(base)])
        out["diff"][b] = dict(diff=point["itriad"] - point[b], lo=float(lo), hi=float(hi), loB=float(loB), hiB=float(hiB),
                              p_le0=float(np.mean(dlt <= 0)))
    return out


# ---------------------------------------------------------------------------------------------- assumption bound
def twoway(a, subj, cond):
    """Residual of a (n,) or (n, p) array after additive participant and condition effects (alternating projections)."""
    a = np.array(a, float).reshape(len(subj), -1)
    a = np.where(np.isfinite(a), a, np.nanmean(a, 0))
    r = a - a.mean(0)
    for _ in range(50):
        for g in (subj, cond):
            for u in np.unique(g):
                m = g == u
                r[m] -= r[m].mean(0)
    return r


def predictability(X, v, subj, cond, ci=False):
    ok = np.isfinite(v)
    X, v, subj, cond = X[ok], v[ok], subj[ok], cond[ok]
    rx, rv = twoway(X, subj, cond), twoway(v, subj, cond).ravel()
    pred = np.full(len(rv), np.nan)
    for s in np.unique(subj):
        te = subj == s
        mdl = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(rx[~te], rv[~te])
        pred[te] = mdl.predict(rx[te])
    if not ci:
        return float(spearmanr(pred, rv).correlation)
    rng = np.random.default_rng(0)
    subs = np.unique(subj)
    by = {s: np.where(subj == s)[0] for s in subs}
    bs = []
    for _ in range(NB):
        idx = np.concatenate([by[s] for s in rng.choice(subs, len(subs))])
        bs.append(spearmanr(pred[idx], rv[idx]).correlation)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(stat=float(spearmanr(pred, rv).correlation), lo=float(lo), hi=float(hi), n=int(len(subs)))


def real_bounds():
    from triad.evaluation import DATASETS
    res = {}
    sets = dict(POOL, mphrc_all=("q_stai", ["q_nasa", "q_arousal"]))
    for ds, (_, held) in sets.items():
        d = T.data(ds)
        names = DATASETS[ds]["questionnaires"]
        assert d.Q.shape[1] == len(names)
        for qe in held:
            res[f"{ds}|{qe}"] = predictability(d.X, d.Q[:, names.index(qe)], d.subj, d.cond, ci=True)
    return res


def synthetic_scale(seeds=(0, 1, 2)):
    """The statistic on the semi-synthetic held-out questionnaire at known shared-error correlations."""
    import sensitivity_violations as SV
    d = load_dataset("mphrc")
    out = {}
    for lev in SV.LEVELS["heldcorr"]:
        vals = []
        for seed in seeds:
            for eR in (0.2, 0.35):
                b = SV.base_draws(d, eR, seed=seed * 1000 + int(100 * eR))
                S, k = b["S"], b["k"]
                e2 = lev * b["u"] + np.sqrt(1 - lev ** 2) * b["n2"]
                q2 = b["a2_i"] + b["beta2"] * S + e2
                vals.append(predictability(d.X, q2, d.subj, SV.NAMES[k]))
        out[str(lev)] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)))
    return out



# ---------------------------------------------------------------------------------------------- pooled non-inferiority
NI_CORPORA = ["mphrc", "sensecobot", "swell", "wdd", "case", "loadx"]   # sound designs whose design label is estimable


NI_SENS = {"+cogload": NI_CORPORA + ["cogload"], "+cogload+wesad": NI_CORPORA + ["cogload", "wesad"]}


def pooled_ni(fam="lr", ref="cond", margins=(0.01, 0.02, 0.03), corpora=None):
    """TRIAD minus B1 on AUC_C and AUC_R, participant-weighted over every sound design with an estimable design label
    (WESAD's is at 1.000; CogLoad is the negative control), stratified participant bootstrap, two one-sided tests with
    Bonferroni over the two axes (lower bound of the 1 - 2 * 0.05 / 2 interval)."""
    rng = np.random.default_rng(0)
    corp = []
    for ds in (corpora or NI_CORPORA):
        d, q = T.data(ds), T.DATASETS[ds]["primary"]
        st, sb = T.seed_scores(ds, "itriad", fam), T.seed_scores(ds, ref, fam)
        subs = np.unique(d.subj)
        corp.append(dict(ds=ds, d=d, q=q, st=st, sb=sb, subs=subs, by={s: np.where(d.subj == s)[0] for s in subs}, n=len(subs)))
    N = sum(c["n"] for c in corp)
    out = dict(n_participants=N, corpora={c["ds"]: c["n"] for c in corp})
    for met in ("C", "R"):
        def stat(idx_of):
            tot = 0.0
            for c in corp:
                y = T.labels(c["d"], c["q"], met)
                idx = idx_of(c)
                a = np.mean([_auc(y[idx], s[idx]) for s in c["st"]])
                b = np.mean([_auc(y[idx], s[idx]) for s in c["sb"]])
                tot += c["n"] * (a - b)
            return tot / N
        point = stat(lambda c: np.arange(len(c["d"].subj)))
        bs = [stat(lambda c: np.concatenate([c["by"][s] for s in rng.choice(c["subs"], c["n"])])) for _ in range(NB)]
        lo90, hi90 = np.quantile(bs, [0.05, 0.95])
        loB, hiB = np.quantile(bs, [0.05 / 2, 1 - 0.05 / 2])
        out[met] = dict(diff=float(point), lo90=float(lo90), hi90=float(hi90), loB=float(loB), hiB=float(hiB),
                        ni={str(m): bool(loB > -m) for m in margins})
    return out

if __name__ == "__main__":
    fn = os.path.join(ROOT, "results", "heldout_pooled.json")
    R = json.load(open(fn)) if os.path.exists(fn) else {}
    which = sys.argv[1:] or ["pooled", "bound", "scale"]
    if "pooled" in which:
        R["pooled"] = {fam: pooled(fam) for fam in FAMS}
        print(json.dumps({f: (None if v is None else {"N": v["n_participants"], **{b: [round(d[k], 3) for k in ("diff", "loB", "hiB")] for b, d in v["diff"].items()}})
                          for f, v in R["pooled"].items()}, indent=1))
    if "bound" in which:
        R["bound_real"] = real_bounds()
        print(json.dumps(R["bound_real"], indent=1))
    if "scale" in which:
        R["bound_synthetic"] = synthetic_scale()
        print(json.dumps(R["bound_synthetic"], indent=1))
    if "sens" in which:
        R["sens_heldout"] = {fam: pooled(fam, pool=POOL_ALL) for fam in FAMS}
        R["sens_ni"] = {k: {fam: pooled_ni(fam, corpora=c) for fam in FAMS} for k, c in NI_SENS.items()}
        print(json.dumps({f: {"N": v["n_participants"], **{b: [round(d[k], 3) for k in ("diff", "loB", "hiB")] for b, d in v["diff"].items()}}
                          for f, v in R["sens_heldout"].items()}, indent=1))
        print(json.dumps(R["sens_ni"], indent=1))
    if "ni" in which:
        R["pooled_ni"] = {fam: pooled_ni(fam) for fam in FAMS}
        print(json.dumps(R["pooled_ni"], indent=1))
    json.dump(R, open(fn, "w"), indent=1)
    print("ALL DONE")


def write_tables(R, out=os.path.join(ROOT, "paper", "tables")):
    """Supplementary tables: pooled held-out differences (S10), pooled non-inferiority per family (S11), and the bound
    on the held-out protocol's assumption (S12)."""
    sg = T.sgn
    famn = {"lr": "LR", "hgb": "HGB", "rf": "RF"}
    yes = lambda b: "yes" if b else "no"
    # pooled held-out AUC: methods as rows, pool x family as columns (best bold, second underlined, dagger: TRIAD above
    # the best baseline of the column in the stratified participant bootstrap)
    blocks = [("pooled", f"Three sound designs ({R['pooled']['lr']['n_participants']} part.)")]
    if "sens_heldout" in R:
        blocks.append(("sens_heldout", f"Full MP-HRC protocol in place of day~1 ({R['sens_heldout']['lr']['n_participants']} part.)"))
    meths = BASE + ["itriad"]
    cols = [(k, f) for k, _ in blocks for f in FAMS]
    val = {m: [R[k][f]["auc"].get(m, np.nan) for k, f in cols] for m in meths}
    dag = []
    for j, (k, f) in enumerate(cols):
        bb = max([m for m in BASE if np.isfinite(val[m][j])], key=lambda m: val[m][j])
        dag.append("$^{\\dagger}$" if R[k][f]["diff"][bb]["lo"] > 0 else "")
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         "Method & " + " & ".join(f"\\multicolumn{{{len(FAMS)}}}{{c}}{{{t}}}" for _, t in blocks) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + len(FAMS) * i}-{1 + len(FAMS) * (i + 1)}}}" for i in range(len(blocks))),
         " & " + " & ".join(famn[f] for _, f in cols) + " \\\\", "\\midrule"]
    for m in meths:
        cells = []
        for j in range(len(cols)):
            ranks = sorted({round(val[x][j], 3) for x in meths if np.isfinite(val[x][j])}, reverse=True)
            if not np.isfinite(val[m][j]):
                cells.append("--")
                continue
            v = round(val[m][j], 3)
            t = f"{val[m][j]:.3f}"
            t = "\\textbf{" + t + "}" if v == ranks[0] else ("\\underline{" + t + "}" if v == ranks[1] else t)
            cells.append(t + (dag[j] if m == "itriad" else ""))
        L.append(f"{T.NAMES[m]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "heldout_pooled.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    L = ["\\begin{tabular}{llccccc}", "\\toprule",
         "Family & Axis & $\\Delta$ & 90\\% interval & 95\\% interval & NI at 0.01 & NI at 0.02 / 0.03 \\\\", "\\midrule"]
    blocks = [(f"Six sound designs ({R['pooled_ni']['lr']['n_participants']} participants)", R["pooled_ni"])]
    for k, title in (("+cogload", "With CogLoad"), ("+cogload+wesad", "With CogLoad and WESAD")):
        if k in R.get("sens_ni", {}):
            blocks.append((f"{title} ({R['sens_ni'][k]['lr']['n_participants']} participants)", R["sens_ni"][k]))
    for i, (title, V) in enumerate(blocks):
        L.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for fam in FAMS:
            for met in ("C", "R"):
                x = V[fam][met]
                axis = "\\aucC" if met == "C" else "\\aucR"
                L.append(f"{famn[fam] if met == 'C' else ''} & {axis} & {sg(x['diff'])} & [{sg(x['lo90'])}, {sg(x['hi90'])}] & "
                         f"[{sg(x['loB'])}, {sg(x['hiB'])}] & {yes(x['loB'] > -0.01)} & {yes(x['loB'] > -0.02)} / {yes(x['loB'] > -0.03)} \\\\")
        if i < len(blocks) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "ni_pooled.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    hn = {"q_nasa": "NASA-TLX", "q_arousal": "SAM arousal", "q_panas_na": "PANAS neg.\\ affect", "q_nasaB": "NASA-TLX B",
          "q_effort": "RSME effort"}
    L = ["\\begin{tabular}{llcc}", "\\toprule", "Data & Held-out questionnaire & Statistic & 95\\% interval \\\\", "\\midrule"]
    for k, x in R["bound_real"].items():
        ds, qe = k.split("|")
        L.append(f"{T.DSN[ds]} & {hn[qe]} & {sg(x['stat'])} & [{sg(x['lo'])}, {sg(x['hi'])}] \\\\")
    L.append("\\midrule")
    # Kendall tau between held-out and true method rankings over the published baselines and TRIAD (min to max over
    # three replicates and two report-noise levels; computed from results/revision_sensitivity_s*.json)
    taus = {"0.0": "0.33 to 0.90", "0.25": "0.05 to 0.81", "0.5": "$-$0.33 to 0.05", "0.75": "$-$0.62 to $-$0.33"}
    for lev, x in R["bound_synthetic"].items():
        L.append(f"Semi-synthetic, $\\rho={float(lev):.2f}$ & Kendall $\\tau$: {taus[lev]} & {sg(x['mean'])} & "
                 f"[{sg(x['min'])}, {sg(x['max'])}]$^{{\\ast}}$ \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "heldout_bound.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__" and "tables" in sys.argv:
    write_tables(json.load(open(os.path.join(ROOT, "results", "heldout_pooled.json"))))
