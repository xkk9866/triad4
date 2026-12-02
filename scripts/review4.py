"""Further analyses of the paper (Section S2 of the supplement and Table 12); results/review4.json.

  runs      leave-one-participant-out runs of the published baselines and TRIAD on the further corpora (LR family)
  audit     session labels of a recorded dataset (conditions known) against held-out questionnaires
  detector  deployed detectors on the further corpora and the mismatched codings: published baselines and TRIAD
  fpr       false positives on physically demanding, mentally light conditions at a locked 80% sensitivity
  efficacy  efficacy under codings x design-prior strengths, bootstrap intervals
  ceiling   the deployed detector against the same efficacies scored on the true conditions
  pooling   single-protocol precision by partial pooling (random effects, empirical Bayes)
  regime    sound designs and mismatched design labels side by side
  tables    tables (paper/tables/r4_*.tex, regime.tex)

    python scripts/review4.py runs audit detector fpr efficacy ceiling pooling regime tables
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

import revision_tables as T
from triad.evaluation import _auc, load_dataset, make_clf, make_method

ROOT = T.ROOT
OUT = os.path.join(ROOT, "results", "review4.json")
NB = 2000
PUB = list(T.PUB)
# corpus -> (training questionnaire, held-out views); "dev": used while the method was developed
VIEWS = {
    "mphrc": ("q_stai", ["q_nasa", "q_arousal"], "dev"),
    "wesad": ("q_stai6", ["q_panas_na", "q_arousal"], "dev"),
    "mphrc_all": ("q_stai", ["q_nasa", "q_arousal"], "dev"),
    "mphrc_all_ni": ("q_stai", ["q_nasa", "q_arousal"], "dev"),
    "swell": ("q_stress", ["q_effort", "q_arousal"], "ind"),
    "epistress": ("q_tlx", ["q_arousal"], "ind"),
    "cogload": ("q_mental", ["q_frustration"], "ind"),
}
VNAME = {"q_nasa": "NASA-TLX", "q_arousal": "arousal", "q_panas_na": "PANAS NA", "q_nasaB": "NASA-TLX B",
         "q_effort": "effort", "q_frustration": "frustration"}
LABELS = ["design", "report", "itriad"]
LNAME = {"design": "Design label", "report": "Own report, median split",
         "itriad": "\\textbf{\\triad} posterior"}


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(key, val):
    R = load()
    R[key] = val
    json.dump(R, open(OUT, "w"), indent=1, default=float)


_D = {}


def data(ds):
    if ds not in _D:
        _D[ds] = load_dataset(ds, questionnaires=list(dict.fromkeys([VIEWS[ds][0]] + VIEWS[ds][1]))
                              if ds in VIEWS else None)
    return _D[ds]


def draws(d, nb=NB, seed=0):
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    return [np.concatenate([by[s] for s in rng.choice(subs, len(subs))]) for _ in range(nb)]


def boot_diff(y, a, b, D):
    """AUROC(a) - AUROC(b) against y, with its participant-bootstrap distribution."""
    full = _auc(y, a) - _auc(y, b)
    dist = np.array([_auc(y[ix], a[ix]) - _auc(y[ix], b[ix]) for ix in D], float)
    return float(full), dist[np.isfinite(dist)]


def ci(dist, lo=0.025, hi=0.975):
    return [float(np.quantile(dist, lo)), float(np.quantile(dist, hi))]


# ------------------------------------------------------------------------------------------------ runs
def runs():
    import revision_grid as G
    new = ["simifeat"]
    todo = {"epistress": (None, ["cl"] + new),
            "cogload": ("q_mental", ["itriad", "cl", "raykar", "cond", "report"] + new),
            "swell": (None, new)}
    for ds, (q, meths) in todo.items():
        for m in meths:
            r = G.run_one(ds, "task", "lr", m, 26, q=q)
            print(ds, q, m, f"R={r['auc_R']:.3f}", flush=True)


# ---------------------------------------------------------------------------------------------------- audit
def session_labels(ds):
    d = data(ds)
    qt = VIEWS[ds][0]
    R = d.R[qt]
    dd = d.design.astype(float)
    dd[dd < 0] = 0.5  # no stated intent: neither label
    m = make_method("itriad", "lr", 0)
    Q = d.Q_for([qt])
    m.fit(d.X, d.cond, d.design, Q, R, d.subj)
    return dict(design=dd, report=np.where(np.isfinite(R), R, 0.5), itriad=m.gamma_,
                _pi={str(k): float(v) for k, v in m.pi_.items()})


def audit():
    out = {}
    for ds, (qt, held, kind) in VIEWS.items():
        d = data(ds)
        L = session_labels(ds)
        D = draws(d)
        r = dict(kind=kind, n=int(len(np.unique(d.subj))), views={}, pi=L.pop("_pi"))
        for h in held:
            y = d.R[h]
            v = {k: float(_auc(y, L[k])) for k in LABELS}
            diff = {}
            for k in LABELS:
                if k == "itriad":
                    continue
                dl, dist = boot_diff(y, L["itriad"], L[k], D)
                diff[k] = dict(diff=dl, ci=ci(dist))
            v["_diff"] = diff
            r["views"][h] = v
        out[ds] = r
        print(ds, {h: {k: round(v[k], 3) for k in LABELS} for h, v in r["views"].items()}, flush=True)
    # mean over the independent views with a joint bootstrap (participants resampled within each corpus)
    ind = [(ds, h) for ds, (qt, held, kind) in VIEWS.items() if kind == "ind" for h in held]
    Ls = {ds: session_labels(ds) for ds in {x for x, _ in ind}}
    Ds = {ds: draws(data(ds), seed=1) for ds in Ls}
    pooled = {}
    for k in LABELS:
        if k == "itriad":
            continue
        full = np.mean([_auc(data(ds).R[h], Ls[ds]["itriad"]) - _auc(data(ds).R[h], Ls[ds][k]) for ds, h in ind])
        dist = []
        for b in range(NB):
            dist.append(np.mean([_auc(data(ds).R[h][Ds[ds][b]], Ls[ds]["itriad"][Ds[ds][b]]) -
                                 _auc(data(ds).R[h][Ds[ds][b]], Ls[ds][k][Ds[ds][b]]) for ds, h in ind]))
        pooled[k] = dict(diff=float(full), ci=ci(np.array(dist)))
    out["_independent_mean"] = dict(views=ind, mean={k: float(np.mean([out[ds]["views"][h][k] for ds, h in ind])) for k in LABELS},
                                    diff=pooled)
    print("independent mean", out["_independent_mean"]["mean"], pooled, flush=True)
    save("audit", out)


# ------------------------------------------------------------------------------------------------- detector
DET = PUB + ["itriad"]


def run_scores(ds, m, q):
    ss = T.seed_scores(ds, m, "lr", q=q)
    return None if ss is None else ss[0]


def detector():
    out = {}
    ind_cells = []
    for ds, (qt, held, kind) in VIEWS.items():
        d = data(ds)
        S = {}
        for m in DET:
            f = os.path.join(T.RUNS, ds, qt, "task", "lr", f"{m}_s0.npz")
            if os.path.exists(f):
                z = np.load(f, allow_pickle=True)
                assert (z["session"] == d.session).all(), f
                S[m] = z["scores"]
        D = draws(d)
        r = dict(kind=kind, views={})
        for h in held:
            y = d.R[h]
            v = {m: float(_auc(y, s)) for m, s in S.items()}
            diff = {}
            for m in S:
                if m == "itriad":
                    continue
                dl, dist = boot_diff(y, S["itriad"], S[m], D)
                diff[m] = dict(diff=dl, ci=ci(dist), lo90=float(np.quantile(dist, 0.05)))
            v["_diff"] = diff
            r["views"][h] = v
            if kind == "ind":
                ind_cells.append((ds, h))
        out[ds] = r
        print(ds, {h: {m: round(x, 3) for m, x in v.items() if m != "_diff"} for h, v in r["views"].items()}, flush=True)
    # mismatched LOADX coding: AUROC against the mental-load coding
    dg, dt = T.data("loadx"), T.data("loadx_task")
    G = dg.design.astype(float)
    S = {m: run_scores("loadx_task", m, "q_md") for m in DET}
    S = {m: s for m, s in S.items() if s is not None}
    D = draws(dt)
    v = {m: float(_auc(G, s)) for m, s in S.items()}
    v["_diff"] = {m: dict(zip(("diff", "dist"), boot_diff(G, S["itriad"], S[m], D))) for m in S if m != "itriad"}
    for m in v["_diff"]:
        dist = v["_diff"][m].pop("dist")
        v["_diff"][m]["ci"] = ci(dist)
    out["loadx_task"] = dict(kind="mismatch", views={"mental-load coding": v})
    # mean over the independent views (joint bootstrap)
    Ss, Ds = {}, {}
    for ds, h in ind_cells:
        Ds[ds] = draws(data(ds), seed=1)
    pooled, means = {}, {}
    for m in DET:
        cells = []
        for ds, h in ind_cells:
            f = os.path.join(T.RUNS, ds, VIEWS[ds][0], "task", "lr", f"{m}_s0.npz")
            cells.append(np.load(f, allow_pickle=True)["scores"] if os.path.exists(f) else None)
        Ss[m] = cells
    for m in DET:
        if any(c is None for c in Ss[m]):
            continue
        means[m] = float(np.mean([_auc(data(ds).R[h], s) for (ds, h), s in zip(ind_cells, Ss[m])]))
        if m == "itriad":
            continue
        full = np.mean([_auc(data(ds).R[h], a) - _auc(data(ds).R[h], b)
                        for (ds, h), a, b in zip(ind_cells, Ss["itriad"], Ss[m])])
        dist = []
        for bb in range(NB):
            dist.append(np.mean([_auc(data(ds).R[h][Ds[ds][bb]], a[Ds[ds][bb]]) - _auc(data(ds).R[h][Ds[ds][bb]], b[Ds[ds][bb]])
                                 for (ds, h), a, b in zip(ind_cells, Ss["itriad"], Ss[m])]))
        dist = np.array(dist)
        pooled[m] = dict(diff=float(full), ci=ci(dist), lo90=float(np.quantile(dist, 0.05)))
    out["_independent_mean"] = dict(views=ind_cells, mean=means, diff=pooled)
    print("independent mean", means, {m: (round(p["diff"], 3), [round(x, 3) for x in p["ci"]]) for m, p in pooled.items()}, flush=True)
    save("detector", out)


# ------------------------------------------------------------------------------------------------------ FPR
FPR_SETS = {"mphrc_all": ("q_stai", ["manual-task"]), "loadx_task": ("q_md", ["shoulder", "march", "squat"])}


def fpr_one(d, s, qt, preset, sens=0.8):
    cond = np.asarray(d.cond)
    pre = np.isin(cond, preset)
    tgt = (d.design == 1) & ~pre & (d.R[qt] == 1)
    subs = np.unique(d.subj)
    thr = {}
    for u in subs:
        o = tgt & (d.subj != u)
        thr[u] = np.quantile(s[o], 1 - sens)
    th = np.array([thr[u] for u in d.subj])
    flag = s >= th
    return flag, tgt, pre


def fpr_stats(flag, tgt, pre, idx=None):
    ii = np.arange(len(flag)) if idx is None else idx
    t, p = tgt[ii], pre[ii]
    return float(flag[ii][t].mean()), float(flag[ii][p].mean())


def fpr():
    out = {}
    meths = PUB + ["itriad"]
    for ds, (qt, preset) in FPR_SETS.items():
        d = T.data(ds)
        D = draws(d)
        res = {}
        F = {}
        for m in meths:
            s = run_scores(ds, m, qt)
            if s is None:
                continue
            flag, tgt, pre = fpr_one(d, s, qt, preset)
            F[m] = flag
            se, fp = fpr_stats(flag, tgt, pre)
            res[m] = dict(sens=se, fpr=fp)
        for m in F:
            if m == "itriad":
                continue
            dist = np.array([fpr_stats(F["itriad"], tgt, pre, ix)[1] - fpr_stats(F[m], tgt, pre, ix)[1] for ix in D])
            res[m]["d_fpr"] = dict(diff=res["itriad"]["fpr"] - res[m]["fpr"], ci=ci(dist))
        out[ds] = dict(preset=preset, n_target=int(tgt.sum()), n_preset=int(pre.sum()), methods=res)
        print(ds, {m: (round(v["sens"], 2), round(v["fpr"], 2)) for m, v in res.items()}, flush=True)
    save("fpr", out)


# ------------------------------------------------------------------------------------------------- efficacy
EFF_SETS = {"mphrc_all": ("q_stai", "mphrc_all_ni", ["manual-task", "cobot-task"]),
            "loadx_task": ("q_md", "loadx_ni", ["shoulder", "march", "squat"])}
A_GRID = (5.0, 20.0, 50.0)
NB_EFF = 200


def fit_pi(ds, qt, a, draw=None):
    """Efficacies of the frozen estimator with design-prior strength a; draw = (session index, participant labels)
    of a participant bootstrap, in which a participant drawn twice enters as two participants."""
    d = data(ds) if ds in VIEWS else T.data(ds)
    ii, subj = (np.arange(len(d.subj)), d.subj) if draw is None else draw
    m = make_method("itriad", "lr", 0, pi_prior=a)
    m.fit(d.X[ii], d.cond[ii], d.design[ii], d.Q_for([qt])[ii], d.R[qt][ii], subj)
    return {str(k): float(v) for k, v in m.pi_.items()}


def labelled_draws(d, nb, seed):
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    out = []
    for _ in range(nb):
        pick = rng.choice(subs, len(subs))
        out.append((np.concatenate([by[s] for s in pick]),
                    np.concatenate([np.full(len(by[s]), f"{s}#{k}") for k, s in enumerate(pick)])))
    return out


def efficacy():
    out = {}
    for ds, (qt, ds_ni, disputed) in EFF_SETS.items():
        specs = [(c, a) for c in (ds, ds_ni) for a in A_GRID]
        d = T.data(ds)
        D = labelled_draws(d, NB_EFF, seed=2)
        point = {f"{c}|{a:g}": fit_pi(c, qt, a) for c, a in specs}
        jobs = [(c, a, b) for c, a in specs for b in range(NB_EFF)]
        res = Parallel(n_jobs=26)(delayed(fit_pi)(c, qt, a, D[b]) for c, a, b in jobs)
        boot = {}
        for (c, a, b), pi in zip(jobs, res):
            boot.setdefault(f"{c}|{a:g}", []).append(pi)
        conds = list(point[f"{ds}|20"].keys())
        intent = {c: int(np.round(d.design[np.asarray(d.cond) == c].mean())) for c in conds}
        rows = {}
        for c in conds:
            per = {}
            for k in point:
                v = np.array([p[c] for p in boot[k]])
                per[k] = dict(pi=point[k][c], ci=[float(np.quantile(v, .025)), float(np.quantile(v, .975))])
            lo = min(x["ci"][0] for x in per.values())
            hi = max(x["ci"][1] for x in per.values())
            flagged = intent[c] == 1 and all(x["pi"] < 0.5 for x in per.values())
            rows[c] = dict(intent=intent[c], disputed=c in disputed, specs=per, range=[lo, hi], flag=bool(flagged),
                           below_half=[k for k, x in per.items() if x["pi"] < 0.5])
        keys = list(point)
        rank = {f"{a}~{b}": float(spearmanr([point[a][c] for c in conds], [point[b][c] for c in conds]).correlation)
                for i, a in enumerate(keys) for b in keys[i + 1:]}
        out[ds] = dict(rows=rows, rank=rank, min_rank=float(min(rank.values())))
        print(ds, {c: (r["flag"], [round(x["pi"], 2) for x in r["specs"].values()]) for c, r in rows.items()},
              "min rank", round(out[ds]["min_rank"], 3), flush=True)
    save("efficacy", out)


# ---------------------------------------------------------------------- where the deployed detector loses
CEIL = {k: VIEWS[k] for k in ("mphrc", "wesad", "mphrc_all", "mphrc_all_ni")}


def _ceil_fold(ds, qt, s):
    d = data(ds)
    te, tr = d.subj == s, d.subj != s
    Q = d.Q_for([qt])
    est = make_method("itriad", "lr", 0)
    est.fit(d.X[tr], d.cond[tr], d.design[tr], Q[tr], d.R[qt][tr], d.subj[tr])
    P = est.condition_proba(d.X[te])
    out = dict(itriad=np.array([est.pi_.get(c, 0.5) for c in d.cond[te]]),
               acc=np.array(est.cond_classes_)[P.argmax(1)] == d.cond[te])
    return s, out


def ceiling():
    """TRIAD's efficacies scored on the true conditions of held-out participants (the detector's ceiling when
    physiology recognises the condition perfectly) against the deployed detector, and the condition head's accuracy."""
    out = {}
    for ds, (qt, held, kind) in CEIL.items():
        d = data(ds)
        res = Parallel(n_jobs=26)(delayed(_ceil_fold)(ds, qt, s) for s in np.unique(d.subj))
        P = {"itriad": np.zeros(len(d.subj))}
        acc = np.zeros(len(d.subj), bool)
        for s, o in res:
            for k in P:
                P[k][d.subj == s] = o[k]
            acc[d.subj == s] = o["acc"]
        r = dict(acc=float(acc.mean()), n_cond=int(len(np.unique(d.cond))), views={})
        for h in held:
            y = d.R[h]
            det = {"itriad": float(_auc(y, np.load(os.path.join(T.RUNS, ds, qt, "task", "lr", "itriad_s0.npz"))["scores"]))}
            r["views"][h] = dict(known={k: float(_auc(y, v)) for k, v in P.items()}, deployed=det)
        out[ds] = r
        print(ds, round(r["acc"], 3), r["views"], flush=True)
    save("ceiling", out)


# ------------------------------------------------------------------ single-protocol precision by partial pooling
NI6 = ["mphrc", "sensecobot", "swell", "wdd", "case", "loadx"]


def _dl(theta, se):
    """DerSimonian-Laird tau^2, pooled mean and its variance"""
    w = 1 / se ** 2
    mu_f = np.sum(w * theta) / w.sum()
    Q = np.sum(w * (theta - mu_f) ** 2)
    k = len(theta)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    return tau2, float(np.sum(ws * theta) / ws.sum()), float(1 / ws.sum()), float(Q)


def _qprofile_upper(theta, se, level=0.95):
    """upper end of the Q-profile interval for tau^2"""
    from scipy.optimize import brentq
    from scipy.stats import chi2
    k = len(theta)
    target = chi2.ppf((1 - level) / 2, k - 1)

    def gq(t2):
        w = 1 / (se ** 2 + t2)
        mu = np.sum(w * theta) / w.sum()
        return np.sum(w * (theta - mu) ** 2) - target
    if gq(0.0) < 0:
        return 0.0
    return float(brentq(gq, 0.0, 1.0))


def _eb(theta, se, tau2, mu, vmu):
    B = se ** 2 / (se ** 2 + tau2) if tau2 > 0 else np.ones_like(se)
    est = mu + (1 - B) * (theta - mu)
    var = (1 - B) * se ** 2 + B ** 2 * vmu
    return est, np.sqrt(var)


def pooling(nb=2000):
    out = {}
    for met in ("C", "R"):
        th, se, n = [], [], []
        for ds in NI6:
            d, q = T.data(ds), T.DATASETS[ds]["primary"]
            st, sb = T.seed_scores(ds, "itriad", "lr")[0], T.seed_scores(ds, "cond", "lr")[0]
            y = T.labels(d, q, met)
            dl, dist = boot_diff(y, st, sb, draws(d, nb))
            th.append(dl)
            se.append(float(np.std(dist, ddof=1)))
            n.append(int(len(np.unique(d.subj))))
        th, se = np.array(th), np.array(se)
        tau2, mu, vmu, Q = _dl(th, se)
        tau2u = _qprofile_upper(th, se)
        est, sd = _eb(th, se, tau2, mu, vmu)
        wu = 1 / (se ** 2 + tau2u)
        muu, vmuu = float(np.sum(wu * th) / wu.sum()), float(1 / wu.sum())
        estu, sdu = _eb(th, se, tau2u, muu, vmuu)
        rows = {}
        for i, ds in enumerate(NI6):
            raw = [th[i] - 1.96 * se[i], th[i] + 1.96 * se[i]]
            pp = [est[i] - 1.96 * sd[i], est[i] + 1.96 * sd[i]]
            ppu = [estu[i] - 1.96 * sdu[i], estu[i] + 1.96 * sdu[i]]
            rows[ds] = dict(n=n[i], diff=float(th[i]), se=float(se[i]), raw=raw, pooled=float(est[i]), pp=pp,
                            pooled_u=float(estu[i]), ppu=ppu, ni_raw=bool(raw[0] > -0.02), ni_pp=bool(pp[0] > -0.02),
                            ni_ppu=bool(ppu[0] > -0.02))
        out[met] = dict(tau2=tau2, tau2_upper=tau2u, mu=mu, mu_se=float(np.sqrt(vmu)), Q=Q, rows=rows)
        print(met, f"tau={np.sqrt(tau2):.4f} tau_up={np.sqrt(tau2u):.4f} mu={mu:+.4f}",
              {ds: (round(r["diff"], 3), [round(x, 3) for x in r["raw"]], [round(x, 3) for x in r["pp"]],
                    [round(x, 3) for x in r["ppu"]]) for ds, r in rows.items()}, flush=True)
    save("pooling", out)


# ------------------------------------------- G: the two regimes side by side (which component carries the gain)
REG = {"sound": [("mphrc", "q_stai", "q_nasa"), ("mphrc", "q_stai", "q_arousal"), ("wesad", "q_stai6", "q_panas_na"),
                 ("wesad", "q_stai6", "q_arousal")],
       "full": [("mphrc_all", "q_stai", "q_nasa"), ("mphrc_all", "q_stai", "q_arousal")]}
REG_M = list(PUB) + ["itriad"]


def regime(nb=2000):
    """Mean held-out AUC (LR) per regime and each row minus TRIAD, participant bootstrap stratified by corpus."""
    out = {}
    rng = np.random.default_rng(3)
    for reg, cells in REG.items():
        corp = {}
        for ds, qt, h in cells:
            d = T.data(ds)
            corp.setdefault(ds, dict(d=d, subs=np.unique(d.subj), by={s: np.where(d.subj == s)[0] for s in np.unique(d.subj)},
                                     S={m: T.seed_scores(ds, m, "lr", q=qt)[0] for m in REG_M}, views=[]))["views"].append(h)
        def stat(ix):
            v = {m: [] for m in REG_M}
            for ds, c in corp.items():
                ii = ix[ds]
                for h in c["views"]:
                    y = c["d"].R[h][ii]
                    for m in REG_M:
                        v[m].append(_auc(y, c["S"][m][ii]))
            return {m: float(np.mean(x)) for m, x in v.items()}
        full = stat({ds: np.arange(len(c["d"].subj)) for ds, c in corp.items()})
        bs = [stat({ds: np.concatenate([c["by"][s] for s in rng.choice(c["subs"], len(c["subs"]))]) for ds, c in corp.items()})
              for _ in range(nb)]
        r = {}
        for m in REG_M:
            dl = np.array([b[m] - b["itriad"] for b in bs])
            r[m] = dict(auc=full[m], diff=full[m] - full["itriad"], ci=ci(dl))
        out[reg] = dict(n_views=len(cells), rows=r)
        print(reg, {m: (round(v["auc"], 3), round(v["diff"], 3), [round(x, 3) for x in v["ci"]]) for m, v in r.items()}, flush=True)
    save("regime", out)


# ------------------------------------------------------------------------------------------------- tables
TDIR = os.path.join(ROOT, "paper", "tables")
CN = {"mphrc": "MP-HRC day~1", "wesad": "WESAD", "sensecobot": "SenseCobot", "mphrc_all": "Full MP-HRC",
      "mphrc_all_ni": "Full MP-HRC, no intent", "swell": "SWELL-KW", "epistress": "EPIStress", "cogload": "CogLoad"}
MN = {"cond": "Condition-only~\\cite{schmidt2018wesad}", "report": "Report-only~\\cite{bussolan2025multiphysio}",
      "cl": "Confident learning~\\cite{northcutt2021confident}", "simifeat": "SimiFeat~\\cite{zhu2022detecting}",
      "raykar": "Raykar et al.~\\cite{raykar2010learning}",
      "itriad": "\\textbf{\\triad}"}


def styled(vals, higher=True, key=None):
    """bold best, underline second (ties share the mark)"""
    v = np.array([np.nan if x is None else (key(x) if key else x) for x in vals], float)
    ok = np.isfinite(v)
    out = ["--" if not np.isfinite(x) else "" for x in v]
    if ok.sum() == 0:
        return out
    order = np.unique(np.round(v[ok], 3))
    order = order[::-1] if higher else order
    for i, x in enumerate(vals):
        if not np.isfinite(v[i]):
            continue
        s = f"{x:.3f}" if abs(x) >= 0 else ""
        s = s.replace("-", "$-$")
        r = np.round(v[i], 3)
        out[i] = f"\\textbf{{{s}}}" if r == order[0] else (f"\\underline{{{s}}}" if len(order) > 1 and r == order[1] else s)
    return out


PRETTY = {"stroopeasy": "Stroop easy", "stroophard": "Stroop hard", "hanoi": "Tower of Hanoi", "mat": "mental arithmetic",
          "n-back": "N-back", "vr-plank": "VR plank", "vr-job-sim": "VR job simulation", "manual-task": "manual task",
          "cobot-task": "cobot task"}


def tables():
    R = load()
    # ---- the deployed detector and the same efficacies on the true conditions
    E = R["ceiling"]
    L = ["\\begin{tabular}{llccc}", "\\toprule",
         "Setting & Held-out view & Condition head accuracy & Deployed & Conditions known \\\\", "\\midrule"]
    for ds, r in E.items():
        for k, (h, v) in enumerate(r["views"].items()):
            acc = f"{r['acc']:.2f} ({r['n_cond']})" if k == 0 else ""
            L.append(f"{CN[ds] if k == 0 else ''} & {VNAME[h]} & {acc} & {v['deployed']['itriad']:.3f} & {v['known']['itriad']:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "r4_ceiling.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- relabelling a recorded dataset: the labelling conventions and TRIAD's posterior
    A = R["audit"]
    dev = [(ds, h) for ds in ("mphrc", "wesad", "mphrc_all", "mphrc_all_ni") for h in VIEWS[ds][1]]
    ind = [(ds, h) for ds in ("swell", "epistress", "cogload") for h in VIEWS[ds][1]]
    main = ["design", "report", "itriad"]
    L = ["\\begin{tabular}{@{}c@{}}"]
    for panel, (cols, title, mean) in enumerate(((dev, "Development corpora", False),
                                                  (ind, "Independent corpora", True))):
        nc = len(cols) + int(mean)
        L += ["\\begin{tabular}{l" + "c" * nc + "}", "\\toprule", f" & \\multicolumn{{{nc}}}{{c}}{{{title}}} \\\\"]
        head1, head2, spans, last = ["Label"], [""], [], None
        for ds, h in cols:
            if ds != last:
                spans.append([CN[ds], 1])
            else:
                spans[-1][1] += 1
            head2.append(VNAME[h])
            last = ds
        head1 += [f"\\multicolumn{{{n}}}{{c}}{{{name}}}" if n > 1 else name for name, n in spans]
        if mean:
            head1.append("")
            head2.append("Mean")
        L += [" & ".join(head1) + " \\\\", " & ".join(head2) + " \\\\", "\\midrule"]
        cells = {k: [A[ds]["views"][h][k] for ds, h in cols] + ([A["_independent_mean"]["mean"][k]] if mean else [])
                 for k in main}
        colsty = [styled([cells[k][j] for k in main]) for j in range(nc)]
        for i, k in enumerate(main):
            L.append(LNAME[k] + " & " + " & ".join(colsty[j][i] for j in range(nc)) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        if panel == 0:
            L.append("\\\\[6pt]")
    L.append("\\end{tabular}")
    open(os.path.join(TDIR, "r4_audit.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- deployed detectors on the further corpora and the mismatched codings
    B = R["detector"]
    bcols = [("swell", "q_effort"), ("swell", "q_arousal"), ("epistress", "q_arousal"), ("cogload", "q_frustration"), ("mean", None),
             ("mphrc_all", "q_nasa"), ("mphrc_all", "q_arousal"), ("mphrc_all_ni", "q_nasa"), ("mphrc_all_ni", "q_arousal"),
             ("loadx_task", "mental-load coding")]
    L = ["\\begin{tabular}{lccccc|ccccc}", "\\toprule",
         " & \\multicolumn{5}{c|}{Independent corpora, consistent designs} & \\multicolumn{5}{c}{Mismatched design labels} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         " & \\multicolumn{2}{c}{SWELL-KW} & EPIStress & CogLoad & & \\multicolumn{2}{c}{Full MP-HRC} & \\multicolumn{2}{c}{no intent} & LOADX \\\\",
         "Method & effort & arousal & arousal & frustr. & Mean & NASA & SAM & NASA & SAM & mental \\\\", "\\midrule"]
    main = PUB + ["itriad"]
    vals = {m: [B["_independent_mean"]["mean"].get(m) if ds == "mean" else B[ds]["views"][h].get(m) for ds, h in bcols]
            for m in main}
    sty = [styled([vals[m][j] for m in main]) for j in range(len(bcols))]
    for i, m in enumerate(main):
        L.append(MN[m] + " & " + " & ".join(sty[j][i] for j in range(len(bcols))) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "r4_detector.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- false positives at a locked 80% sensitivity
    C = R["fpr"]
    meths = PUB + ["itriad"]
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         " & \\multicolumn{2}{c}{Full MP-HRC: manual task} & \\multicolumn{2}{c}{LOADX: physical exercises} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Method & Sensitivity & FPR & Sensitivity & FPR \\\\", "\\midrule"]
    cv = {m: [C["mphrc_all"]["methods"][m]["sens"], C["mphrc_all"]["methods"][m]["fpr"],
              C["loadx_task"]["methods"][m]["sens"], C["loadx_task"]["methods"][m]["fpr"]] for m in meths}
    s1, s3 = styled([cv[m][1] for m in meths], higher=False), styled([cv[m][3] for m in meths], higher=False)
    for i, m in enumerate(meths):
        dag = lambda k: "$^{\\dagger}$" if m == "itriad" and all(
            C[k]["methods"][b]["d_fpr"]["ci"][1] < 0 for b in PUB) else ""
        L.append(MN[m] + f" & {cv[m][0]:.2f} & {s1[i]}{dag('mphrc_all')} & {cv[m][2]:.2f} & {s3[i]}{dag('loadx_task')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "r4_fpr.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- efficacy under codings x prior strengths
    D = R["efficacy"]
    L = ["\\begin{tabular}{llccccccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{As coded, $a=$} & \\multicolumn{3}{c}{Without intent, $a=$} & Range of \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Corpus & Condition & 5 & 20 & 50 & 5 & 20 & 50 & 95\\% intervals \\\\", "\\midrule"]
    for ds, (qt, ds_ni, disputed) in EFF_SETS.items():
        rows = D[ds]["rows"]
        order = sorted(rows, key=lambda c: rows[c]["specs"][f"{ds}|20"]["pi"])
        for k, c in enumerate(order):
            r = rows[c]
            v = [r["specs"][f"{x}|{a:g}"]["pi"] for x in (ds, ds_ni) for a in A_GRID]
            name = PRETTY.get(c, c.replace("+", " + ").replace("nback", "2-back").replace("count", "counting")
                              .replace("stroop", "Stroop"))
            name = ("\\emph{" + name + "}") if r["disputed"] else name
            L.append(f"{CN.get(ds, 'LOADX') if k == 0 else ''} & {name} & " + " & ".join(f"{x:.2f}" for x in v) +
                     f" & {r['range'][0]:.2f}--{r['range'][1]:.2f} \\\\")
        L.append(f" & \\multicolumn{{8}}{{l}}{{\\emph{{Lowest rank correlation between specifications: {D[ds]['min_rank']:.2f}}}}} \\\\")
        if ds != list(EFF_SETS)[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "r4_efficacy.tex"), "w", encoding="utf-8").write("\n".join(L).replace("LOADX", "LOADX") + "\n")
    # ---- regimes side by side (main text): published methods and TRIAD
    G = R["regime"]
    fmt = lambda x: f"{x:+.3f}".replace("-", "$-$")
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         " & \\multicolumn{2}{c}{Sound designs (4 views)} & \\multicolumn{2}{c}{Design label misses the state (2 views)} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Method & AUC & \\triad minus method [95\\% interval] & AUC & \\triad minus method [95\\% interval] \\\\",
         "\\midrule"]
    order = PUB + ["itriad"]
    best = {k: sorted({round(G[k]["rows"][m]["auc"], 3) for m in order}, reverse=True) for k in ("sound", "full")}
    for m in order:
        cells = []
        for k in ("sound", "full"):
            v = G[k]["rows"][m]
            a = f"{v['auc']:.3f}"
            r3 = round(v["auc"], 3)
            a = f"\\textbf{{{a}}}" if r3 == best[k][0] else (f"\\underline{{{a}}}" if r3 == best[k][1] else a)
            dl = "--" if m == "itriad" else f"{fmt(-v['diff'])} [{fmt(-v['ci'][1])}, {fmt(-v['ci'][0])}]"
            cells += [a, dl]
        L.append(MN[m] + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "regime.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    # ---- partial pooling
    F = R["pooling"]
    iv = lambda a: f"[{fmt(a[0])}, {fmt(a[1])}]"
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Single protocol} & \\multicolumn{3}{c}{Partially pooled 95\\% interval} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
         "Axis & Protocol (part.) & $\\Delta$ & 95\\% interval & at $\\hat\\tau$ & at upper $\\tau$ & NI at 0.02 \\\\", "\\midrule"]
    for met, lab in (("C", "\\aucC"), ("R", "\\aucR")):
        for k, (ds, r) in enumerate(F[met]["rows"].items()):
            ni = ("yes" if r["ni_ppu"] else ("at $\\hat\\tau$" if r["ni_pp"] else "no"))
            L.append(f"{lab if k == 0 else ''} & {CN.get(ds, {'swell': 'SWELL-KW', 'wdd': 'Stress-and-Exercise', 'case': 'CASE', 'loadx': 'LOADX'}.get(ds, ds))} ({r['n']}) & "
                     f"{fmt(r['diff'])} & {iv(r['raw'])} & {iv(r['pp'])} & {iv(r['ppu'])} & {ni} \\\\")
        L.append(f" & \\multicolumn{{6}}{{l}}{{\\emph{{$\\hat\\tau={np.sqrt(F[met]['tau2']):.3f}$, upper 95\\% bound {np.sqrt(F[met]['tau2_upper']):.3f}; pooled mean {fmt(F[met]['mu'])}}}}} \\\\")
        if met == "C":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TDIR, "r4_pooling.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("tables written")


if __name__ == "__main__":
    for job in sys.argv[1:] or ["audit", "detector", "fpr", "efficacy", "ceiling", "pooling", "regime", "tables"]:
        {"runs": runs, "audit": audit, "detector": detector, "fpr": fpr, "efficacy": efficacy, "ceiling": ceiling,
         "pooling": pooling, "regime": regime, "tables": tables}[job]()
