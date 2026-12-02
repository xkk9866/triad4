"""Confounds under orthogonal control, on data not used to develop the method (results/orthogonal.json, tables/orthogonal.tex).

LOADX  Cognitive tasks (counting, N-back, Stroop) and physical exercises (march, shoulder press, squat) are crossed in a
       full factorial with rest (16 conditions, 20 participants).  For every detector, trained under the task-versus-rest
       coding (exercises labelled load) or under the mental-load coding, the *cognitive sensitivity* is the share of
       within-participant pairs at the same physical level in which the session with a cognitive task scores higher
       than the session without one; the *physical sensitivity* is the same share for exercise versus none at the same
       cognitive level (ties count one half).  A detector of mental load should have a high cognitive and a physical
       sensitivity near 0.5.  Manipulation check: NASA-TLX mental and physical demand by factor.
WDD    A psychological stress protocol (Stroop, trier mental challenge, opinion tasks, subtraction; baseline and rests
       calm) and aerobic and anaerobic cycling recorded with the same wristband in the same participants.  Every method
       is trained on the stress protocol of the other participants, without cycling, and scores the held-out
       participant's sessions; features are referenced to each participant's baseline rest.  wdd_efficacy: TRIAD's
       efficacies with the cycling sessions in training, coded as having no design intent and no report.  Reported: the share of
       within-participant pairs in which a stress task scores above a cycling session, and the share of cycling
       sessions flagged at a sensitivity of 80% on stress tasks.

    python scripts/orthogonal.py [loadx wdd tables]
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import revision_tables as T
from triad.evaluation import load_dataset, make_method

ROOT = T.ROOT
OUT = os.path.join(ROOT, "results", "orthogonal.json")
METH = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]
FAMS = ("lr", "hgb", "rf")
COG = ("count", "nback", "stroop")
PHY = ("march", "shoulder", "squat")
B = 2000


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def factors(cond):
    parts = [set(str(c).split("+")) for c in cond]
    cog = np.array([int(bool(p & set(COG))) for p in parts])
    phy = np.array([int(bool(p & set(PHY))) for p in parts])
    cog_lv = np.array([next(iter(p & set(COG)), "-") for p in parts])
    phy_lv = np.array([next(iter(p & set(PHY)), "-") for p in parts])
    return cog, phy, cog_lv, phy_lv


def pair_share(score, subj, pos, stratum):
    """per participant: share of pairs (pos=1 vs pos=0, same stratum) ordered by the score; ties count one half"""
    out = {}
    for u in np.unique(subj):
        acc = []
        for st in np.unique(stratum[subj == u]):
            m = (subj == u) & (stratum == st)
            a, b = score[m & (pos == 1)], score[m & (pos == 0)]
            if len(a) and len(b):
                d = a[:, None] - b[None, :]
                acc.append(((d > 0) + 0.5 * (d == 0)).ravel())
        if acc:
            out[u] = float(np.mean(np.concatenate(acc)))
    return out


def summarise(per, subs, rng):
    v = np.array([per[u] for u in subs])
    bt = rng.integers(0, len(subs), size=(B, len(subs)))
    return v, dict(mean=float(v.mean()), lo=float(np.quantile(v[bt].mean(1), .025)), hi=float(np.quantile(v[bt].mean(1), .975)))


# ------------------------------------------------------------------------------------------------------ LOADX
def loadx():
    out = {}
    raw = load_dataset("loadx", per_subject_norm=False)
    for ds in ("loadx_task", "loadx"):
        d = T.data(ds)
        assert (raw.session == d.session).all()
        cog, phy, cog_lv, phy_lv = factors(d.cond)
        res = {"check": {}}
        for q, name in (("q_md", "mental"), ("q_pd", "physical")):
            v = raw.Q[:, raw.qnames.index(q)]
            res["check"][name] = {f"cog{c}_phy{p}": float(np.nanmean(v[(cog == c) & (phy == p)])) for c in (0, 1) for p in (0, 1)}
        for fam in FAMS:
            res[fam] = {}
            rng = np.random.default_rng(0)
            P = {}
            for m in METH:
                ss = T.seed_scores(ds, m, fam, q="q_md")
                if ss is None:
                    continue
                pc = [pair_share(s, d.subj, cog, phy_lv) for s in ss]
                pp = [pair_share(s, d.subj, phy, cog_lv) for s in ss]
                subs = sorted(pc[0])
                P[m] = ({u: float(np.mean([x[u] for x in pc])) for u in subs}, {u: float(np.mean([x[u] for x in pp])) for u in subs})
            subs = sorted(P["itriad"][0])
            for m, (pc, pp) in P.items():
                _, c = summarise(pc, subs, rng)
                _, p = summarise(pp, subs, rng)
                res[fam][m] = dict(cognitive=c, physical=p)
            # TRIAD minus each method: cognitive sensitivity, and distance of the physical sensitivity from 0.5
            for m in P:
                if m == "itriad":
                    continue
                a = np.array([P["itriad"][0][u] - P[m][0][u] for u in subs])
                b = np.array([abs(P[m][1][u] - 0.5) - abs(P["itriad"][1][u] - 0.5) for u in subs])
                bt = rng.integers(0, len(subs), size=(B, len(subs)))
                res[fam][m]["triad_minus_cog"] = [float(a.mean()), float(np.quantile(a[bt].mean(1), .025)), float(np.quantile(a[bt].mean(1), .975))]
                res[fam][m]["physical_closer"] = [float(b.mean()), float(np.quantile(b[bt].mean(1), .025)), float(np.quantile(b[bt].mean(1), .975))]
            print(ds, fam, {m: (round(v["cognitive"]["mean"], 3), round(v["physical"]["mean"], 3)) for m, v in res[fam].items()}, flush=True)
        out[ds] = res
    return out


# -------------------------------------------------------------------------------------------------------- WDD
def wdd_data():
    s = pd.read_csv(os.path.join(ROOT, "data", "processed", "wdd_windows.csv"))
    e = pd.read_csv(os.path.join(ROOT, "data", "processed", "wdd_exercise_windows.csv"))
    e = e[e["subject"].isin(set(s["subject"]))].copy()
    e["dataset"], e["design"], e["q_stress"] = "wdd", -1, np.nan
    tmp = os.path.join(ROOT, "results", "_wdd_with_cycling.csv")
    pd.concat([s, e[[c for c in s.columns if c in e.columns]]], ignore_index=True).to_csv(tmp, index=False)
    d = load_dataset("wdd", csv_path=tmp, norm="calib")
    os.remove(tmp)
    return d


def _wdd_fold(m, fam, seed, d, u):
    cyc = np.isin(d.cond, ["aerobic", "anaerobic"])
    tr = (d.subj != u) & ~cyc
    te = d.subj == u
    meth = make_method(m, fam, seed)
    Q = d.Q_for(["q_stress"])
    meth.fit(d.X[tr], d.cond[tr], d.design[tr], Q[tr], d.R["q_stress"][tr], d.subj[tr])
    return u, meth.predict_logit(d.X[te])


def wdd(n_jobs=24):
    d = wdd_data()
    cyc = np.isin(d.cond, ["aerobic", "anaerobic"])
    stress = (d.design == 1) & ~cyc
    calm = (d.design == 0) & ~cyc
    subs = sorted(set(d.subj[cyc]) & set(d.subj[stress]))
    out = dict(n_participants=len(subs), n_cycling=int(cyc.sum()), n_stress=int(stress.sum()))
    for fam in FAMS:
        out[fam] = {}
        rng = np.random.default_rng(0)
        per = {}
        for m in METH:
            seeds = (0, 1, 2) if fam == "rf" else (0,)
            S = []
            for seed in seeds:
                res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_wdd_fold)(m, fam, seed, d, u)
                                                                  for u in np.unique(d.subj))
                sc = np.zeros(len(d.subj))
                for u, v in res:
                    sc[d.subj == u] = v
                S.append(sc)
            # pairs within participant: stress task vs cycling; stress task vs calm stage (sanity)
            pos = np.where(stress, 1, np.where(cyc, 0, -1))
            vc = [pair_share(s, d.subj, pos, np.zeros(len(s))) for s in S]
            pos2 = np.where(stress, 1, np.where(calm, 0, -1))
            vk = [pair_share(s, d.subj, pos2, np.zeros(len(s))) for s in S]
            flag = []
            for s in S:
                thr = np.quantile(s[stress], 0.2)
                flag.append(float(np.mean(s[cyc] > thr)))
            per[m] = {u: float(np.mean([x[u] for x in vc])) for u in subs}
            v, st = summarise(per[m], subs, rng)
            kk = [np.mean([x[u] for x in vk if u in x]) for u in subs]
            out[fam][m] = dict(stress_vs_cycling=st, stress_vs_calm=float(np.mean(kk)), cycling_flagged=float(np.mean(flag)))
            print("wdd", fam, m, round(st["mean"], 3), "calm", round(float(np.mean(kk)), 3), "flagged", round(float(np.mean(flag)), 3), flush=True)
        for m in METH:
            if m == "itriad":
                continue
            a = np.array([per["itriad"][u] - per[m][u] for u in subs])
            bt = rng.integers(0, len(subs), size=(B, len(subs)))
            out[fam][m]["triad_minus"] = [float(a.mean()), float(np.quantile(a[bt].mean(1), .025)), float(np.quantile(a[bt].mean(1), .975))]
    return out


def wdd_efficacy():
    """TRIAD's efficacies with every participant's cycling sessions in training, coded as having no design intent and
    no report: without a report the cycling efficacy stays at the prior of an unknown intent"""
    d = wdd_data()
    out = {}
    for name in ("itriad",):
        m = make_method(name, "lr", 0)
        m.fit(d.X, d.cond, d.design, d.Q_for(["q_stress"]), d.R["q_stress"], d.subj)
        out[name] = {str(k): float(v) for k, v in m.pi_.items()}
    print(out, flush=True)
    return out


# ----------------------------------------------------------------------------------------------------- tables
def _style(vals, key=None, higher=True):
    k = key or (lambda x: x)
    r = sorted({round(k(v), 3) for v in vals.values() if v is not None}, reverse=higher)
    out = {}
    for m, v in vals.items():
        if v is None:
            out[m] = "--"
            continue
        t = f"{v:.3f}"
        rv = round(k(v), 3)
        out[m] = "\\textbf{" + t + "}" if rv == r[0] else ("\\underline{" + t + "}" if len(r) > 1 and rv == r[1] else t)
    return out


def _factor_table(X, path, extra_cols=()):
    """methods x (cognitive, physical) per family, with optional further columns [(header, {method: value}, key, higher)]"""
    NM = dict(T.NAMES)
    cols = []
    for fam in FAMS:
        cols.append(({m: X[fam].get(m, {}).get("cognitive", {}).get("mean") for m in METH}, None, True))
        cols.append(({m: X[fam].get(m, {}).get("physical", {}).get("mean") for m in METH}, lambda x: abs(x - 0.5), False))
    for _, vals, key, higher in extra_cols:
        cols.append((vals, key, higher))
    st = [_style(v, k, h) for v, k, h in cols]
    head = ["\\multicolumn{2}{c}{LR}", "\\multicolumn{2}{c}{HGB}", "\\multicolumn{2}{c}{RF}"] + [h for h, *_ in extra_cols]
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         " & " + " & ".join(head) + " \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Method & " + " & ".join(["cog.", "phys."] * 3 + [""] * len(extra_cols)) + " \\\\", "\\midrule"]
    for m in METH:
        L.append(f"{NM[m]} & " + " & ".join(x[m] for x in st) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def tables():
    R = load()
    tdir = os.path.join(ROOT, "paper", "tables")
    # manuscript: LOADX under the task-versus-rest coding
    _factor_table(R["loadx"]["loadx_task"], os.path.join(tdir, "orthogonal.tex"))
    # supplement: the mental-load coding, and stress versus cycling on WDD
    W = R["wdd"]
    extra = []
    for fam in FAMS:
        extra.append((f"{fam.upper()}: order", {m: W[fam][m]["stress_vs_cycling"]["mean"] for m in METH}, None, True))
    _factor_table(R["loadx"]["loadx"], os.path.join(tdir, "orthogonal_sup.tex"), extra)
    print("tables written")


if __name__ == "__main__":
    R = load()
    for part in sys.argv[1:] or ["loadx", "wdd", "tables"]:
        if part == "tables":
            tables()
            continue
        R[part] = globals()[part]()
        json.dump(R, open(OUT, "w"), indent=1, default=float)
        print(part, "done", flush=True)
