"""Construct validity and generalisation across studies and individuals (results/construct_generalise.json).

The latent state of each corpus is the state its training questionnaire targets (state anxiety on MultiPhysio-HRC and
WESAD, mental effort on SenseCobot).  Its nomological network fixes in advance which held-out questionnaire should
converge with it and which should not: workload (NASA-TLX), arousal (SAM) and negative affect (PANAS) are related states
and should converge; physical demand is a demand of the task, not of the state, and a detector of the state should not
covary with it beyond the state (Campbell and Fiske's discriminant validity).  Physical demand is therefore never
averaged into a held-out AUC; it is reported as a partial correlation, on the full MultiPhysio-HRC protocol (given
anxiety) and on SenseCobot (given mental effort).

  runs        LR runs that train on workload or arousal instead of anxiety (MultiPhysio-HRC day 1 and days 1-2)
  constructs  per construct (logistic regression): the training construct (report axis), held-out workload, arousal and
              negative affect, their mean, and the physical-demand loadings; participant bootstrap of TRIAD against the
              best baseline of each column
  mtmm        construct swap: each method trained on anxiety, workload or arousal and scored against the other two and
              against physical demand; agreement of TRIAD's efficacies across training constructs
  crossstudy  random-effects (DerSimonian-Laird) estimate, between-protocol SD and 95% prediction interval for a new
              protocol of TRIAD minus each baseline, on the design and report axes (six protocols) and on the convergent
              held-out views (three protocols); leave-one-protocol-out coverage of the prediction interval
  persons     within-person held-out AUC (each LOSO test participant's own sessions): mean gain, share of participants
              with a gain, between-participant SD, 10th-90th percentile, and the Spearman correlation of the gain with the
              participant's design-report disagreement, participant bootstrap
  tables      paper/tables/{constructs,mtmm,crossstudy,persons}.tex

    python scripts/construct_generalise.py runs constructs mtmm crossstudy persons tables
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import spearmanr, t as tdist

import discriminant as D
import revision_tables as T
from triad.evaluation import _auc, load_dataset

ROOT = T.ROOT
OUT = os.path.join(ROOT, "results", "construct_generalise.json")
TDIR = os.path.join(ROOT, "paper", "tables")
METH = list(T.PUB) + ["itriad"]
BASE = list(T.PUB)
NB = 2000
QS = D.QS
# training construct of each corpus and its convergent held-out views
TRAIN = {"mphrc": "q_stai", "wesad": "q_stai6", "mphrc_all": "q_stai"}
CONV = {"workload": [("mphrc", "q_nasa"), ("mphrc_all", "q_nasa")],
        "arousal": [("mphrc", "q_arousal"), ("wesad", "q_arousal"), ("mphrc_all", "q_arousal")],
        "negative affect": [("wesad", "q_panas_na")]}
ANX = [("mphrc", "q_stai"), ("wesad", "q_stai6"), ("mphrc_all", "q_stai")]


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(key, val):
    R = load()
    R[key] = val
    json.dump(R, open(OUT, "w"), indent=1, default=float)


_D = {}


def data(ds):
    if ds not in _D:
        qs = QS if ds.startswith("mphrc") else None
        _D[ds] = load_dataset(ds, questionnaires=qs)
    return _D[ds]


def scores(ds, m, q, fam="lr"):
    """Seed scores of method m trained on questionnaire q, aligned to data(ds)."""
    d = data(ds)
    seeds = (0, 1, 2) if m.startswith("mlp_") or fam in T.STOCH else (0,)
    out = []
    for s in seeds:
        f = os.path.join(T.RUNS, ds, q, "task", fam, f"{m}_s{s}.npz")
        if not os.path.exists(f):
            return None
        z = np.load(f, allow_pickle=True)
        pos = {k: i for i, k in enumerate(z["session"])}
        out.append(np.array([z["scores"][pos[k]] for k in d.session], float))
    return out


def mauc(y, ss, idx=None):
    if ss is None:
        return np.nan
    return float(np.mean([_auc(y if idx is None else y[idx], s if idx is None else s[idx]) for s in ss]))


def draws(d, nb=NB, seed=0):
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    return [np.concatenate([by[s] for s in rng.choice(subs, len(subs))]) for _ in range(nb)]


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


# ----------------------------------------------------------------------------------------------------- runs
SWAP = {"q_stai": "anxiety", "q_nasa": "workload", "q_arousal": "arousal"}


def runs():
    import revision_grid as G
    for ds in ("mphrc", "mphrc_all"):
        for q in ("q_nasa", "q_arousal"):
            for m in METH:
                r = G.run_one(ds, "task", "lr", m, 26, q=q)
                print(ds, q, m, f"C={r['auc_C']:.3f} R={r['auc_R']:.3f}", flush=True)


# ----------------------------------------------------------------------------------------------- constructs
def _phys_loading(ds, ss, ctrl, idx=None):
    """Spearman partial correlation of the participant-centred score with physical demand given the training construct."""
    d = data(ds)
    phys = d.Qc["q_physical"] if ds.startswith("mphrc") else d.Qc["q_nasaB"]
    v = []
    for s in ss:
        sc = D.centred(s, d.subj)
        ok = np.isfinite(sc) & np.isfinite(phys) & np.isfinite(ctrl)
        ii = np.where(ok)[0] if idx is None else idx[ok[idx]]
        v.append(D.pcorr(sc[ii], phys[ii], ctrl[ii]))
    return float(np.mean(v))


def constructs():
    dsets = sorted({ds for cells in CONV.values() for ds, _ in cells} | {ds for ds, _ in ANX} | {"sensecobot"})
    Dr = {ds: draws(data(ds)) for ds in dsets}
    S = {ds: {m: scores(ds, m, TRAIN.get(ds, "q_nasaA")) for m in METH} for ds in dsets}
    groups = {"anxiety (training)": ANX, **CONV}
    out = {}

    def col_value(cells, m, b=None):
        vals = []
        for ds, q in cells:
            idx = None if b is None else Dr[ds][b]
            vals.append(mauc(data(ds).R[q], S[ds][m], idx))
        return float(np.mean(vals))

    for g, cells in list(groups.items()) + [("convergent mean", [c for k in CONV for c in CONV[k]])]:
        point = {m: col_value(cells, m) for m in METH}
        bb = max(BASE, key=lambda m: point[m])
        diff = [col_value(cells, "itriad", b) - col_value(cells, bb, b) for b in range(NB)]
        out[g] = dict(cells=cells, values=point, best_baseline=bb, diff=point["itriad"] - point[bb], ci=ci(diff))
        print(g, {m: round(v, 3) for m, v in point.items()}, bb, [round(x, 3) for x in ci(diff)], flush=True)
    # discriminant: loading on physical demand given the training construct (closer to zero is better)
    for ds, ctrl_q in (("mphrc_all", "q_stai"), ("sensecobot", "q_nasaA")):
        d = data(ds)
        ctrl = d.Qc[ctrl_q]
        point = {m: _phys_loading(ds, S[ds][m], ctrl) for m in METH}
        boot = {m: [_phys_loading(ds, S[ds][m], ctrl, Dr[ds][b]) for b in range(500)] for m in ("itriad", "cond")}
        out[f"physical | {ds}"] = dict(values=point, itriad_ci=ci(boot["itriad"]),
                                       itriad_minus_cond_ci=ci(np.array(boot["itriad"]) - np.array(boot["cond"])))
        print("physical", ds, {m: round(v, 3) for m, v in point.items()}, flush=True)
    save("constructs", out)


# ------------------------------------------------------------------------------------------------------ mtmm
def mtmm():
    out = {}
    for ds in ("mphrc", "mphrc_all"):
        d = data(ds)
        Dr = draws(d)
        r = {}
        for tq, tname in SWAP.items():
            S = {m: scores(ds, m, tq) for m in METH}
            if any(v is None for v in S.values()):
                print("missing runs", ds, tq, [m for m, v in S.items() if v is None])
                continue
            row = {}
            for hq, hname in SWAP.items():
                if hq == tq:
                    continue
                point = {m: mauc(d.R[hq], S[m]) for m in METH}
                bb = max(BASE, key=lambda m: point[m])
                diff = [mauc(d.R[hq], S["itriad"], Dr[b]) - mauc(d.R[hq], S[bb], Dr[b]) for b in range(NB)]
                row[hname] = dict(values=point, best_baseline=bb, diff=point["itriad"] - point[bb], ci=ci(diff))
            ctrl = d.Qc[tq]
            row["physical"] = dict(values={m: _phys_loading(ds, S[m], ctrl) for m in METH})
            pi = json.load(open(os.path.join(T.RUNS, ds, tq, "task", "lr", "itriad_s0.json")))["triad"]["pi"]
            row["pi"] = pi
            r[tname] = row
            print(ds, tname, {h: (v["best_baseline"], round(v["diff"], 3)) for h, v in row.items() if h not in ("physical", "pi")},
                  flush=True)
        names = list(r)
        agree = {}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                cs = sorted(set(r[a]["pi"]) & set(r[b]["pi"]))
                agree[f"{a}~{b}"] = float(spearmanr([r[a]["pi"][c] for c in cs], [r[b]["pi"][c] for c in cs]).correlation)
        out[ds] = dict(rows=r, pi_rank_agreement=agree)
    save("mtmm", out)


# ------------------------------------------------------------------------------------------------ crossstudy
NI6 = ["mphrc", "sensecobot", "swell", "wdd", "case", "loadx"]
HO3 = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
       "swell": ("q_stress", ["q_effort", "q_arousal"])}


def _dl(th, se):
    w = 1 / se ** 2
    mu_f = np.sum(w * th) / w.sum()
    Q = float(np.sum(w * (th - mu_f) ** 2))
    k = len(th)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    return float(tau2), float(np.sum(ws * th) / ws.sum()), float(1 / ws.sum())


def _predict(th, se):
    """Random-effects mean, its 95% CI, tau and the 95% prediction interval for a new protocol (Higgins, Thompson and
    Spiegelhalter 2009: t with k - 2 degrees of freedom)."""
    tau2, mu, vmu = _dl(th, se)
    k = len(th)
    half = tdist.ppf(0.975, max(k - 2, 1)) * np.sqrt(tau2 + vmu)
    return dict(mu=mu, ci=[mu - 1.96 * np.sqrt(vmu), mu + 1.96 * np.sqrt(vmu)], tau=float(np.sqrt(tau2)),
                pi=[float(mu - half), float(mu + half)], k=k)


def _protocol_effects(kind, base):
    th, se, names = [], [], []
    if kind in ("C", "R"):
        for ds in NI6:
            d, q = T.data(ds), T.DATASETS[ds]["primary"]
            st, sb = T.seed_scores(ds, "itriad", "lr"), T.seed_scores(ds, base, "lr")
            if sb is None:
                continue
            y = T.labels(d, q, kind)
            Dr = draws(d)
            th.append(mauc(y, st) - mauc(y, sb))
            se.append(float(np.std([mauc(y, st, ix) - mauc(y, sb, ix) for ix in Dr[:500]], ddof=1)))
            names.append(ds)
    else:
        for ds, (qt, views) in HO3.items():
            d = T.data(ds)
            st, sb = T.seed_scores(ds, "itriad", "lr", q=qt), T.seed_scores(ds, base, "lr", q=qt)
            if sb is None:
                continue
            Dr = draws(d)
            f = lambda idx=None: np.mean([mauc(d.R[h], st, idx) - mauc(d.R[h], sb, idx) for h in views])
            th.append(float(f()))
            se.append(float(np.std([f(ix) for ix in Dr[:500]], ddof=1)))
            names.append(ds)
    return np.array(th), np.array(se), names


def crossstudy():
    out = {}
    for kind in ("C", "R", "H"):
        r = {}
        for b in BASE:
            th, se, names = _protocol_effects(kind, b)
            if len(th) < 3:
                continue
            p = _predict(th, se)
            # leave-one-protocol-out: does the prediction interval from the other protocols cover the held-out one?
            cover = []
            for j in range(len(th)):
                keep = np.arange(len(th)) != j
                pj = _predict(th[keep], se[keep])
                cover.append(bool(pj["pi"][0] <= th[j] <= pj["pi"][1]))
            r[b] = dict(p, protocols=dict(zip(names, th.tolist())), se=dict(zip(names, se.tolist())), loo_cover=cover,
                        p_new_above=float(1 - tdist.cdf((0 - p["mu"]) / np.sqrt(p["tau"] ** 2 + ((p["ci"][1] - p["mu"]) / 1.96) ** 2),
                                                         max(len(th) - 2, 1))))
            print(kind, b, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}, "LOO", sum(cover), "/", len(cover),
                  flush=True)
        out[kind] = r
    save("crossstudy", out)


# --------------------------------------------------------------------------------------------------- persons
PERS = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
        "mphrc_all": ("q_stai", ["q_nasa", "q_arousal"])}


def _person_aucs(d, ss, views):
    """Per participant: mean over the convergent views of the within-person AUC (participants with both classes)."""
    out = {}
    for u in np.unique(d.subj):
        v = []
        for h in views:
            y = d.R[h]
            m = (d.subj == u) & np.isfinite(y)
            if m.sum() >= 2 and 0 < y[m].sum() < m.sum():
                a = np.mean([_auc(y[m], s[m]) for s in ss])
                if np.isfinite(a):
                    v.append(a)
        if v:
            out[u] = float(np.mean(v))
    return out


def persons():
    """Per regime, participants counted once: sound designs (MultiPhysio-HRC day 1, WESAD) and the mismatched design
    label (full MultiPhysio-HRC protocol)."""
    groups = {"sound": ["mphrc", "wesad"], "mismatch": ["mphrc_all"]}
    rng = np.random.default_rng(0)
    out = {}
    for gname, dss in groups.items():
        G = {b: [] for b in BASE}
        X = {b: [] for b in BASE}
        for ds in dss:
            qt, views = PERS[ds]
            d = T.data(ds)
            A = {m: _person_aucs(d, T.seed_scores(ds, m, "lr", q=qt), views) for m in METH}
            dz = np.where(d.design >= 0, d.design, np.nan).astype(float)
            R = d.R[qt]
            dis = {}
            for u in np.unique(d.subj):
                m = (d.subj == u) & np.isfinite(dz) & np.isfinite(R)
                dis[u] = float((dz[m] != R[m]).mean()) if m.any() else np.nan
            for b in BASE:
                for u in A["itriad"]:
                    if u in A[b] and np.isfinite(A["itriad"][u]) and np.isfinite(A[b][u]):
                        G[b].append(A["itriad"][u] - A[b][u])
                        X[b].append(dis[u])
        r = {}
        for b in BASE:
            g, x = np.array(G[b]), np.array(X[b])
            ok = np.isfinite(x)
            bm = [np.mean(g[rng.integers(0, len(g), len(g))]) for _ in range(NB)]
            rho = float(spearmanr(x[ok], g[ok]).correlation)
            bt = []
            for _ in range(NB):
                ii = rng.integers(0, ok.sum(), ok.sum())
                bt.append(spearmanr(x[ok][ii], g[ok][ii]).correlation)
            r[b] = dict(n=int(len(g)), mean=float(g.mean()), mean_ci=ci(bm), share_gain=float((g > 1e-9).mean()),
                        share_tie=float((np.abs(g) <= 1e-9).mean()), share_loss=float((g < -1e-9).mean()),
                        sd=float(g.std(ddof=1)), p10=float(np.quantile(g, 0.1)), p90=float(np.quantile(g, 0.9)),
                        rho_disagreement=rho, rho_ci=ci(bt))
            print("persons", gname, b, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r[b].items()}, flush=True)
        out[gname] = r
    save("persons", out)


# ---------------------------------------------------------------------------------------------------- tables
def _f(x, signed=False):
    if x is None or not np.isfinite(x):
        return "--"
    return (f"{x:+.3f}" if signed else f"{x:.3f}").replace("-", "$-$")


def _styled(vals, higher=True, key=None):
    v = np.array([np.nan if x is None else (key(x) if key else x) for x in vals], float)
    fin = sorted({round(x, 3) for x in v if np.isfinite(x)}, reverse=higher)
    out = []
    for x, raw in zip(v, vals):
        s = _f(raw, signed=key is not None)
        if np.isfinite(x) and fin and round(x, 3) == fin[0]:
            s = "\\textbf{" + s + "}"
        elif np.isfinite(x) and len(fin) > 1 and round(x, 3) == fin[1]:
            s = "\\underline{" + s + "}"
        out.append(s)
    return out


def tables():
    R = load()
    NM = T.NAMES
    dag = "$^{\\dagger}$"
    # ---- per construct (main text)
    C = R["constructs"]
    cols = ["anxiety (training)", "workload", "arousal", "negative affect", "convergent mean", "physical | mphrc_all",
            "physical | sensecobot"]
    L = ["\\begin{tabular}{lccccccc}", "\\toprule",
         " & Training & \\multicolumn{4}{c}{Held-out, convergent (AUROC)} & \\multicolumn{2}{c}{Physical demand, $\\rho$} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
         "Method & anxiety (3) & workload (2) & arousal (3) & neg.\\ affect (1) & mean (6) & MP-HRC full & SenseCobot \\\\",
         "\\midrule"]
    vals = {c: [C[c]["values"][m] for m in METH] for c in cols}
    sty = {c: (_styled(vals[c], key=abs, higher=False) if c.startswith("physical") else _styled(vals[c])) for c in cols}
    for i, m in enumerate(METH):
        cells = []
        for c in cols:
            s = sty[c][i]
            if m == "itriad" and not c.startswith("physical") and C[c]["ci"][0] > 0:
                s += dag
            cells.append(s)
        L.append(f"{NM[m]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "constructs.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- construct swap (supplement)
    M = R.get("mtmm")
    if M:
        L = ["\\begin{tabular}{lllcccc}", "\\toprule",
             "Protocol & Trained on & Scored on & \\triad & Best baseline & \\triad $-$ best [95\\% CI] & \\triad phys.\\ $\\rho$ \\\\",
             "\\midrule"]
        for ds, blk in M.items():
            first = True
            for tname, row in blk["rows"].items():
                for hname, v in row.items():
                    if hname in ("physical", "pi"):
                        continue
                    lab = {"mphrc": "MP-HRC day~1", "mphrc_all": "MP-HRC days~1--2"}[ds] if first else ""
                    first = False
                    L.append(f"{lab} & {tname} & {hname} & {_f(v['values']['itriad'])} & {_f(v['values'][v['best_baseline']])} "
                             f"({T.SHORT[v['best_baseline']]}) & {_f(v['diff'], True)} [{_f(v['ci'][0], True)}, {_f(v['ci'][1], True)}] & "
                             f"{_f(row['physical']['values']['itriad'], True)} \\\\")
            ag = ", ".join(f"{k.replace('~', '/')} {v:.2f}" for k, v in blk["pi_rank_agreement"].items())
            L.append(f" & \\multicolumn{{6}}{{l}}{{\\emph{{Rank agreement of \\triad's efficacies across training constructs: {ag}}}}} \\\\")
            L.append("\\midrule")
        L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TDIR, "mtmm.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- across protocols (supplement)
    X = R.get("crossstudy")
    if X:
        L = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Axis & \\triad minus & Protocols & Pooled [95\\% CI] & $\\hat\\tau$ & 95\\% prediction interval & LOO covered \\\\",
             "\\midrule"]
        axn = {"C": "Design label", "R": "Training report", "H": "Held-out, convergent"}
        for kind, blk in X.items():
            first = True
            for b, v in blk.items():
                L.append(f"{axn[kind] if first else ''} & {NM[b]} & {v['k']} & {_f(v['mu'], True)} [{_f(v['ci'][0], True)}, {_f(v['ci'][1], True)}] & "
                         f"{v['tau']:.3f} & [{_f(v['pi'][0], True)}, {_f(v['pi'][1], True)}] & {sum(v['loo_cover'])}/{len(v['loo_cover'])} \\\\")
                first = False
            L.append("\\midrule")
        L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TDIR, "crossstudy.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- individuals (supplement)
    P = R.get("persons")
    if P and "sound" in P:
        L = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Regime & \\triad minus & Mean gain [95\\% CI] & Gain / tie / loss & 10th--90th pct. & $\\rho$ with disagreement [95\\% CI] \\\\",
             "\\midrule"]
        rn = {"sound": "Sound designs", "mismatch": "Design label misses the state"}
        for g in ("sound", "mismatch"):
            for k, b in enumerate(BASE):
                v = P[g][b]
                lab = f"{rn[g]} ({v['n']})" if k == 0 else ""
                L.append(f"{lab} & {NM[b]} & {_f(v['mean'], True)} [{_f(v['mean_ci'][0], True)}, {_f(v['mean_ci'][1], True)}] & "
                         f"{100 * v['share_gain']:.0f} / {100 * v['share_tie']:.0f} / {100 * v['share_loss']:.0f}\\% & "
                         f"[{_f(v['p10'], True)}, {_f(v['p90'], True)}] & {_f(v['rho_disagreement'], True)} "
                         f"[{_f(v['rho_ci'][0], True)}, {_f(v['rho_ci'][1], True)}] \\\\")
            L.append("\\midrule")
        L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TDIR, "persons.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("tables written")


if __name__ == "__main__":
    for job in sys.argv[1:] or ["constructs", "mtmm", "crossstudy", "persons", "tables"]:
        {"runs": runs, "constructs": constructs, "mtmm": mtmm, "crossstudy": crossstudy, "persons": persons,
         "tables": tables}[job]()
