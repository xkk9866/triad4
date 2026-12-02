"""Further analyses of the paper (results/review3.json).

  intent    full MultiPhysio-HRC protocol with the day-2 industrial tasks carrying no design intent (mphrc_all_ni):
            design, report and held-out AUCs per family, discriminant validity, participant-bootstrap differences
  construct held-out AUCs grouped by the construct of the held-out view (workload, arousal, negative affect,
            physical demand), and the pooled held-out test without the physical-demand view
  person    within-participant held-out AUC (each participant's own sessions), averaged over participants
  withintask same participant, same day-2 task, different repetitions: pairwise ranking concordance with continuous
            NASA-TLX and SAM arousal (ties in the questionnaire dropped, ties in the score count one half), for every
            method's deployed score and for TRIAD's within-person readout (itriad_rep, fitted leave-one-participant-out),
            with participant-bootstrap intervals and the readout's concordance with every questionnaire item
  calib     deployment-style preprocessing (participant centred on resting windows only) against the default
  gaps      each method's gap to the best method over the 21 held-out cells
  simple    TRIAD against the simpler published methods across the settings of the paper (Table S-simple)

    python scripts/review3.py [intent construct person withintask calib gaps loadx simple tables]
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

import discriminant as D
import heldout_pooled as HP
import revision_tables as T
from triad.evaluation import _auc, load_dataset

ROOT = T.ROOT
OUT = os.path.join(ROOT, "results", "review3.json")
METH = T.HO_METHODS  # the labelling conventions, the published baselines and TRIAD
CONSTRUCT = {("mphrc", "q_nasa"): "workload", ("mphrc_all", "q_nasa"): "workload",
             ("mphrc", "q_arousal"): "arousal", ("wesad", "q_arousal"): "arousal", ("mphrc_all", "q_arousal"): "arousal",
             ("wesad", "q_panas_na"): "negative affect", ("sensecobot", "q_nasaB"): "physical demand"}


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def run_scores(ds, m, fam, q, level="task", d=None):
    seeds = (0, 1, 2) if T.kind(m, fam) else (0,)
    out = []
    for s in seeds:
        f = os.path.join(T.RUNS, ds, q, level, fam, f"{m}_s{s}.npz")
        if not os.path.exists(f):
            if s == 0:
                return None
            continue
        z = np.load(f, allow_pickle=True)
        if d is not None:
            assert (z["session"] == d.session).all(), f
        out.append(z["scores"])
    return out


# ------------------------------------------------------------------------------------------------ intent coding
def intent():
    ds, qt, held = "mphrc_all_ni", "q_stai", ["q_nasa", "q_arousal"]
    d = T.data(ds)
    dq = load_dataset(ds, questionnaires=D.QS)
    res = {}
    for fam in ("lr", "hgb", "rf"):
        r = {}
        for m in METH:
            ss = run_scores(ds, m, fam, qt, d=d)
            if ss is None:
                continue
            v = dict(C=T.mauc(T.labels(d, qt, "C"), ss), R=T.mauc(d.R[qt], ss),
                     **{h: T.mauc(d.R[h], ss) for h in held})
            st = D.stats(ss, dq)
            v.update(conv=st["conv"], disc=st["disc"])
            r[m] = v
        res[fam] = r
    # participant bootstrap of TRIAD minus every baseline on the two held-out questionnaires (LR)
    draws = T.boot_draws(d)
    sig = {}
    t = run_scores(ds, "itriad", "lr", qt, d=d)[0]
    for b in [m for m in METH if m != "itriad"]:
        sb = run_scores(ds, b, "lr", qt, d=d)[0]
        for h in held:
            dlt, diffs = T.paired(d, d.R[h], t, sb, draws)
            k = 2 * (len(METH) - 1)
            sig[f"{b}|{h}"] = dict(diff=dlt, lo=float(np.quantile(diffs, 0.025 / k)), hi=float(np.quantile(diffs, 1 - 0.025 / k)))
    pi = json.load(open(os.path.join(T.RUNS, ds, qt, "task", "lr", "itriad_s0.json")))["triad"]["pi"]
    # discriminant-validity intervals for TRIAD minus B1 (LR)
    rng = np.random.default_rng(0)
    sB1, sT = run_scores(ds, "cond", "lr", qt, d=d), run_scores(ds, "itriad", "lr", qt, d=d)
    bc, bd = [], []
    for _ in range(500):
        idx = D.boot_index(dq, rng)
        a, b = D.stats(sT, dq, idx), D.stats(sB1, dq, idx)
        bc.append(a["conv"] - b["conv"])
        bd.append(a["disc"] - b["disc"])
    disc_ci = dict(conv=[float(np.quantile(bc, .025)), float(np.quantile(bc, .975))],
                   disc=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))])
    return dict(families=res, sig=sig, pi={k: pi[k] for k in ("manual-task", "cobot-task")}, disc_ci=disc_ci)


# --------------------------------------------------------------------------------------------- per construct
def construct():
    H = T.heldout_values()
    out = {}
    groups = {}
    for (ds, qe, fam), v in H.items():
        groups.setdefault(CONSTRUCT[(ds, qe)], []).append(v)
    for g, rows in groups.items():
        out[g] = dict(n=len(rows), mean={m: float(np.mean([r[m] for r in rows])) for m in METH},
                      best={m: int(sum(r[m] >= max(r.values()) - 5e-4 for r in rows)) for m in METH})
    rows = [v for (ds, qe, fam), v in H.items() if CONSTRUCT[(ds, qe)] != "physical demand"]
    out["without physical demand"] = dict(n=len(rows), mean={m: float(np.mean([r[m] for r in rows])) for m in METH},
                                          worst={m: float(max(max(r.values()) - r[m] for r in rows)) for m in METH})
    pool = {k: v for k, v in HP.POOL.items() if k != "sensecobot"}
    out["pooled without physical demand"] = {fam: HP.pooled(fam, pool=pool) for fam in ("lr", "hgb", "rf")}
    return out


# ------------------------------------------------------------------------------------------ within participant
SETS = {"mphrc": ("q_stai", ["q_nasa", "q_arousal"]), "wesad": ("q_stai6", ["q_panas_na", "q_arousal"]),
        "mphrc_all": ("q_stai", ["q_nasa", "q_arousal"])}


def person_auc(y, s, subj):
    v = []
    for u in np.unique(subj):
        m = (subj == u) & np.isfinite(y) & np.isfinite(s)
        if m.sum() >= 2 and 0 < y[m].sum() < m.sum():
            a = _auc(y[m], s[m])
            if np.isfinite(a):
                v.append(a)
    return float(np.mean(v)), len(v)


def person():
    out = {}
    for ds, (qt, held) in SETS.items():
        d = T.data(ds)
        r = {}
        for h in held:
            for m in METH:
                ss = run_scores(ds, m, "lr", qt, d=d)
                a, n = person_auc(d.R[h], ss[0], d.subj)
                r.setdefault(h, {})[m] = a
                r[h]["n"] = n
        out[ds] = r
    return out


# --------------------------------------------------------------------------------------------- within task
REP_ITEMS = ["q_stai", "q_nasa", "q_mental", "q_physical", "q_temporal", "q_performance", "q_effort", "q_frustration",
             "q_valence", "q_arousal", "q_dominance"]


def readout_scores(ds="mphrc_all", qt="q_stai"):
    """TRIAD's within-person readout of every session, fitted on the other participants (the RepetitionReadout that
    InstrumentTriad.fit stores as rep_; it does not depend on the latent EM)."""
    from triad.itriad import RepetitionReadout
    d = T.data(ds)
    q = d.Q_for([qt])[:, 0]
    sc = np.full(len(d.subj), np.nan)
    for u in np.unique(d.subj):
        tr = d.subj != u
        r = RepetitionReadout().fit(d.X[tr], q[tr], d.subj[tr], d.cond[tr])
        sc[d.subj == u] = r.score(d.X[d.subj == u])
    return sc


REVERSED = ("q_valence", "q_dominance")  # pleasure and control: lower under strain, reverse-coded


def _rep_index(d):
    import re
    return np.array([int(re.search(r"_r(\d)$", x).group(1)) if re.search(r"_r(\d)$", x) else 0 for x in d.session], float)


def _pairs(d, v, S, meths, rep=None, only=None):
    """per participant, the concordance records of the repetition pairs; only="rose" / "fell": the pairs in which the
    rating rose / fell from the earlier to the later repetition (rep: repetition index)"""
    per = {}
    for u in np.unique(d.subj):
        for c in ("manual-task", "cobot-task"):
            idx = np.where((d.subj == u) & (d.cond == c) & np.isfinite(v))[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    i, j = idx[a], idx[b]
                    if v[i] == v[j]:
                        continue
                    sgn = np.sign(v[i] - v[j])
                    if only is not None:
                        rose = sgn == np.sign(rep[i] - rep[j])
                        if (only == "rose") != bool(rose):
                            continue
                    per.setdefault(u, []).append({m: (1.0 if np.sign(S[m][i] - S[m][j]) == sgn else
                                                      0.5 if S[m][i] == S[m][j] else 0.0) for m in meths})
    return per


def withintask(nb=10000):
    ds, qt = "mphrc_all", "q_stai"
    d = T.data(ds)
    raw = load_dataset(ds, per_subject_norm=False, questionnaires=REP_ITEMS)
    assert (raw.session == d.session).all()
    meths = METH + ["itriad_rep"]
    S = {m: run_scores(ds, m, "lr", qt, d=d)[0] for m in METH}
    S["itriad_rep"] = readout_scores(ds, qt)
    out = {}
    rng = np.random.default_rng(0)
    rep = _rep_index(d)
    for q in REP_ITEMS:
        v = raw.Q[:, raw.qnames.index(q)] * (-1.0 if q in REVERSED else 1.0)
        per = _pairs(d, v, S, meths)
        subs = sorted(per)
        conc = {m: np.array([np.mean([p[m] for p in per[u]]) for u in subs]) for m in meths}
        bt = rng.integers(0, len(subs), size=(nb, len(subs)))
        res = dict(n_participants=len(subs), n_pairs=int(sum(len(per[u]) for u in subs)),
                   conc={m: float(conc[m].mean()) for m in meths},
                   ci={m: [float(np.quantile(conc[m][bt].mean(1), .025)), float(np.quantile(conc[m][bt].mean(1), .975))]
                       for m in ("itriad", "itriad_rep")})
        for only in ("rose", "fell"):
            po = _pairs(d, v, S, meths, rep, only)
            res[only] = dict(n_pairs=int(sum(len(x) for x in po.values())),
                             conc={m: float(np.mean([np.mean([p[m] for p in po[u]]) for u in po])) for m in meths})
        for b in METH:
            dl = (conc["itriad_rep"] - conc[b])[bt].mean(1)
            res[f"itriad_rep-{b}"] = dict(diff=float((conc["itriad_rep"] - conc[b]).mean()),
                                          lo=float(np.quantile(dl, .025)), hi=float(np.quantile(dl, .975)))
        out[q] = res
    # where the deployed score's within-cell variation comes from: spread of the efficacy-weighted condition term
    # sum_k p(k|x) pi_k against the within-condition term, averaged over the repeated cells (one fit on all sessions)
    from triad.itriad import InstrumentTriad
    from scipy.special import expit
    m = InstrumentTriad(random_state=0)
    m.fit(d.X, d.cond, d.design, d.Q_for([qt]), d.R[qt], d.subj)
    P = m.condition_proba(d.X)
    f = m.det_.state_logit(d.X)
    route = P @ expit(m.ell_classes_)
    k = np.array([m.cond_classes_.index(c) for c in d.cond])
    known = expit(m.ell_classes_[k] + m.eta_ * (f - m.m_classes_[k]))
    cells = [np.where((d.subj == u) & (d.cond == c))[0] for u in np.unique(d.subj) for c in ("manual-task", "cobot-task")]
    cells = [c for c in cells if len(c) >= 2]
    out["spread"] = dict(route=float(np.mean([route[c].std() for c in cells])),
                         within=float(np.mean([known[c].std() for c in cells])), eta=float(m.eta_), n_cells=len(cells))
    return out


# ----------------------------------------------------------------------------------------- deployment-style
def calib():
    out = {}
    for ds, (qt, held) in SETS.items():
        dc, da = load_dataset(ds, norm="calib"), T.data(ds)
        r = {}
        for m in METH:
            sc = run_scores(ds, m, "lr", qt, level="task_calib", d=dc)
            sa = run_scores(ds, m, "lr", qt, d=da)
            if sc is None:
                continue
            r[m] = dict(calib={h: _auc(dc.R[h], sc[0]) for h in held} | {"C": _auc(T.labels(dc, qt, "C"), sc[0]),
                                                                         "R": _auc(dc.R[qt], sc[0])},
                        default={h: _auc(da.R[h], sa[0]) for h in held} | {"C": _auc(T.labels(da, qt, "C"), sa[0]),
                                                                           "R": _auc(da.R[qt], sa[0])})
        out[ds] = r
    return out


# ------------------------------------------------------------------------------------------------------ gaps
def gaps():
    H = T.heldout_values()
    gaps = {m: [] for m in METH}
    rows = []
    for (ds, qe, fam), v in H.items():
        best = max(v.values())
        for m in METH:
            gaps[m].append(best - v[m])
        rows.append(dict(ds=ds, q=qe, fam=fam, triad=v["itriad"], b1=v["cond"], b4=v["cl"]))
    out = dict(rows=rows, mean={m: float(np.mean([r[m] for r in H.values()])) for m in METH},
               worst={m: float(max(gaps[m])) for m in METH}, meangap={m: float(np.mean(gaps[m])) for m in METH})
    fail = [r for r in rows if r["ds"] == "mphrc_all"]
    sound = [r for r in rows if r["ds"] != "mphrc_all"]
    for name, rr in (("failed", fail), ("sound", sound)):
        out[name] = {k: float(np.mean([r[k] for r in rr])) for k in ("triad", "b1", "b4")}
    return out




# ----------------------------------------------------------------------------------------------------- LOADX
LOADX_CODINGS = {"loadx": "mental-load intent", "loadx_task": "task versus rest", "loadx_ni": "physical tasks without intent"}
PHYS = ("shoulder", "march", "squat")


def loadx(nb=2000):
    """LOADX under three codings: AUROC against the design and the mental-demand split (training report), AUROC
    against the physical-demand split, within-participant partial Spearman correlation with mental demand given
    physical demand (conv) and with physical demand given mental demand (disc); participant bootstrap of TRIAD minus
    each baseline; TOST of TRIAD minus B1 under the mental-load coding."""
    out = {}
    for ds in LOADX_CODINGS:
        d = T.data(ds)
        md, pdq = d.Qc["q_md"], d.Qc["q_pd"]
        dcog = T.data("loadx")
        assert (dcog.session == d.session).all()
        G = dcog.design.astype(float)  # mental-load coding, the label of a mental-load study
        rng = np.random.default_rng(0)
        subs = np.unique(d.subj)
        by = {s: np.where(d.subj == s)[0] for s in subs}
        draws = [np.concatenate([by[s] for s in rng.choice(subs, len(subs))]) for _ in range(nb)]
        res = {}
        for fam in ("lr", "hgb", "rf"):
            r = {}
            S = {}
            for m in METH:
                ss = run_scores(ds, m, fam, "q_md", d=d)
                if ss is None:
                    continue
                S[m] = np.mean([np.asarray(x, float) for x in ss], 0) if len(ss) > 1 else ss[0]

            def stat(s, idx=None):
                ii = np.arange(len(s)) if idx is None else idx
                sc = D.centred(s, d.subj)
                ok = np.isfinite(sc[ii]) & np.isfinite(md[ii]) & np.isfinite(pdq[ii])
                jj = ii[ok]
                return dict(C=_auc(T.labels(d, "q_md", "C")[ii], s[ii]), G=_auc(G[ii], s[ii]), R=_auc(d.R["q_md"][ii], s[ii]),
                            P=_auc(d.R["q_pd"][ii], s[ii]), conv=D.pcorr(sc[jj], md[jj], pdq[jj]),
                            disc=D.pcorr(sc[jj], pdq[jj], md[jj]))
            for m, s in S.items():
                r[m] = stat(s)
            if fam == "lr" and "itriad" in S:
                boot = {m: [stat(S[m], ix) for ix in draws] for m in S}
                diff = {}
                for m in S:
                    if m == "itriad":
                        continue
                    for k in ("R", "conv", "disc", "C", "G", "P"):
                        dl = np.array([a[k] - b[k] for a, b in zip(boot["itriad"], boot[m])], float)
                        dl = dl[np.isfinite(dl)]
                        kk = len(METH) - 1
                        diff[f"{m}|{k}"] = dict(diff=r["itriad"][k] - r[m][k], lo=float(np.quantile(dl, .025)),
                                                hi=float(np.quantile(dl, .975)), loB=float(np.quantile(dl, .025 / kk)),
                                                hiB=float(np.quantile(dl, 1 - .025 / kk)),
                                                lo90=float(np.quantile(dl, .05)), lo95=float(np.quantile(dl, .025)))
                r["_diff"] = diff
            res[fam] = r
        js = os.path.join(T.RUNS, ds, "q_md", "task", "lr", "itriad_s0.json")
        pi = json.load(open(js))["triad"]["pi"]
        out[ds] = dict(families=res, pi=pi, n=int(len(subs)),
                       md_mean={c: float(np.nanmean(d.Q[d.cond == c, 0])) for c in np.unique(d.cond)},
                       pd_mean={c: float(np.nanmean(d.Q[d.cond == c, 1])) for c in np.unique(d.cond)})
    return out


# ------------------------------------------------------------------------------ is a simpler method enough?
# the simpler published methods (condition-only training, confident learning, Raykar et al.) across settings
SIMPLE = ["cond", "cl", "simifeat", "raykar", "itriad"]


def simple(nb=2000):
    """TRIAD against condition-only training, confident learning and Raykar et al. across the settings of the
    paper (held-out AUCs, the full protocol, no intent, rest-only preprocessing, LOADX and same-task repetitions)."""
    allm = list(dict.fromkeys(METH + SIMPLE))
    H = {}
    for ds, (qt, views) in T.HELDOUT.items():
        d = T.data(ds)
        for qe, _ in views:
            for fam in ("lr", "hgb", "rf"):
                H[(ds, qe, fam)] = {m: T.mauc(d.R[qe], T.seed_scores(ds, m, fam, q=qt), T.kind(m, fam)) for m in allm}
    out = {m: {} for m in SIMPLE}
    for m in SIMPLE:
        cells = list(H.items())
        out[m]["all18"] = float(np.mean([v[m] for _, v in cells]))
        out[m]["sound12"] = float(np.nanmean([v[m] for (ds, _, _), v in cells if ds != "mphrc_all"]))
        out[m]["worst18"] = float(max(np.nanmax(list(v.values())) - v[m] for _, v in cells))
        out[m]["full_nasa"], out[m]["full_sam"] = H[("mphrc_all", "q_nasa", "lr")][m], H[("mphrc_all", "q_arousal", "lr")][m]
    # tasks without stated intent
    d = T.data("mphrc_all_ni")
    for m in SIMPLE:
        s = run_scores("mphrc_all_ni", m, "lr", "q_stai", d=d)[0]
        out[m]["ni_nasa"], out[m]["ni_sam"] = _auc(d.R["q_nasa"], s), _auc(d.R["q_arousal"], s)
    # rest-only preprocessing (logistic regression, seven views)
    vals = {m: [] for m in SIMPLE}
    for ds, (qt, held) in SETS.items():
        dc = load_dataset(ds, norm="calib")
        for m in SIMPLE:
            s = run_scores(ds, m, "lr", qt, level="task_calib", d=dc)[0]
            vals[m] += [_auc(dc.R[h], s) for h in held]
    for m in SIMPLE:
        out[m]["calib6"] = float(np.mean(vals[m]))
    # LOADX, task-versus-rest coding: agreement with the mental-load coding
    dt, dg = T.data("loadx_task"), T.data("loadx")
    G = dg.design.astype(float)
    for m in SIMPLE:
        s = run_scores("loadx_task", m, "lr", "q_md", d=dt)[0]
        out[m]["loadx_G"] = _auc(G, s)
        sc = D.centred(s, dt.subj)
        ok = np.isfinite(sc) & np.isfinite(dt.Qc["q_md"]) & np.isfinite(dt.Qc["q_pd"])
        out[m]["loadx_disc"] = D.pcorr(sc[ok], dt.Qc["q_pd"][ok], dt.Qc["q_md"][ok])
    # same task, repetitions (logistic regression)
    W = withintask_methods(SIMPLE)
    for m in SIMPLE:
        out[m]["wt_nasa"], out[m]["wt_sam"] = W["q_nasa"][m], W["q_arousal"][m]
    cis = {b: simple_ci(b, nb) for b in ("cl", "cond")}
    return dict(values=out, triad_minus=cis)


def simple_ci(base, nb=2000):
    """TRIAD minus one method: participant bootstrap, stratified by corpus for the sound-design mean (LR)."""
    rng = np.random.default_rng(0)
    corp = []
    for ds, (qt, views) in T.HELDOUT.items():
        d = T.data(ds)
        st = run_scores(ds, "itriad", "lr", qt, d=d)[0]
        sb = run_scores(ds, base, "lr", qt, d=d)[0]
        subs = np.unique(d.subj)
        corp.append(dict(ds=ds, d=d, st=st, sb=sb, views=[q for q, _ in views], subs=subs,
                         by={u: np.where(d.subj == u)[0] for u in subs}))
    diffs = {"sound": [], "full_nasa": [], "full_sam": []}
    for _ in range(nb):
        snd = []
        for c in corp:
            idx = np.concatenate([c["by"][u] for u in rng.choice(c["subs"], len(c["subs"]))])
            for q in c["views"]:
                y = c["d"].R[q][idx]
                dl = _auc(y, c["st"][idx]) - _auc(y, c["sb"][idx])
                if c["ds"] == "mphrc_all":
                    diffs["full_nasa" if q == "q_nasa" else "full_sam"].append(dl)
                else:
                    snd.append(dl)
        diffs["sound"].append(np.mean(snd))
    point = {"sound": np.mean([_auc(c["d"].R[q], c["st"]) - _auc(c["d"].R[q], c["sb"]) for c in corp if c["ds"] != "mphrc_all" for q in c["views"]])}
    c = [c for c in corp if c["ds"] == "mphrc_all"][0]
    point["full_nasa"] = _auc(c["d"].R["q_nasa"], c["st"]) - _auc(c["d"].R["q_nasa"], c["sb"])
    point["full_sam"] = _auc(c["d"].R["q_arousal"], c["st"]) - _auc(c["d"].R["q_arousal"], c["sb"])
    return {k: dict(diff=float(point[k]), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975))) for k, v in diffs.items()}


def withintask_methods(meths):
    """Same-task concordance per method; TRIAD's entry is its within-person readout, the output it provides for
    repetitions of one task by one person."""
    ds, qt = "mphrc_all", "q_stai"
    d = T.data(ds)
    raw = load_dataset(ds, per_subject_norm=False)
    S = {m: run_scores(ds, m, "lr", qt, d=d)[0] for m in meths}
    if "itriad" in S:
        S["itriad"] = readout_scores(ds, qt)
    out = {}
    for q in ("q_nasa", "q_arousal"):
        v = raw.Q[:, raw.qnames.index(q)]
        per = {}
        for u in np.unique(d.subj):
            for c in ("manual-task", "cobot-task"):
                idx = np.where((d.subj == u) & (d.cond == c) & np.isfinite(v))[0]
                for a in range(len(idx)):
                    for b in range(a + 1, len(idx)):
                        i, j = idx[a], idx[b]
                        if v[i] == v[j]:
                            continue
                        sg = np.sign(v[i] - v[j])
                        per.setdefault(u, []).append({m: (1.0 if np.sign(S[m][i] - S[m][j]) == sg else
                                                          0.5 if S[m][i] == S[m][j] else 0.0) for m in meths})
        out[q] = {m: float(np.mean([np.mean([p[m] for p in per[u]]) for u in per])) for m in meths}
    return out


# --------------------------------------------------------------------------------------------------- tables
# Layout of the accepted benchmark papers: methods as rows (TRIAD last), every cell the method's own value, best of a
# column in bold and second best underlined, a dagger on TRIAD's value when it beats the best baseline of the column
# in the participant bootstrap.
SH = T.SHORT
NM = dict(T.NAMES)
DAG = "$^{\\dagger}$"


def _f(x, signed=False):
    return (f"{x:+.3f}" if signed else f"{x:.3f}").replace("-", "$-$")


def _style(rows, cols, higher=True, key=None, nd=3):
    """{method: [formatted cell per column]}: best bold, second best underlined (key=abs for a loading that should be 0)."""
    key = key or (lambda x: x)
    out = {m: [] for m in rows}
    for c in cols:
        ranks = sorted({round(key(r[c]), nd) for r in rows.values() if r[c] is not None and np.isfinite(r[c])}, reverse=higher)
        for m, r in rows.items():
            if r[c] is None or not np.isfinite(r[c]):
                out[m].append("--")
                continue
            t = _f(r[c])
            v = round(key(r[c]), nd)
            out[m].append("\\textbf{" + t + "}" if v == ranks[0] else ("\\underline{" + t + "}" if len(ranks) > 1 and v == ranks[1] else t))
    return out


def _best_base(rows, c, higher=True):
    base = [m for m in rows if m != "itriad" and rows[m][c] is not None and np.isfinite(rows[m][c])]
    return (max if higher else min)(base, key=lambda m: rows[m][c])


def write_tables():
    R = load()
    I = R["intent"] if "intent" in R else json.load(open(os.path.join(ROOT, "results", "review3_intent.json")))
    tdir = os.path.join(ROOT, "paper", "tables")
    # no design intent for the industrial tasks
    F = I["families"]
    rows = {m: dict(C=F["lr"][m]["C"], R=F["lr"][m]["R"], n=F["lr"][m]["q_nasa"], a=F["lr"][m]["q_arousal"],
                    cv=F["lr"][m]["conv"], dc=F["lr"][m]["disc"],
                    hn=F["hgb"].get(m, {}).get("q_nasa", np.nan), ha=F["hgb"].get(m, {}).get("q_arousal", np.nan),
                    rn=F["rf"].get(m, {}).get("q_nasa", np.nan), ra=F["rf"].get(m, {}).get("q_arousal", np.nan))
            for m in METH}
    b = _style(rows, ["C", "R", "n", "a", "cv"])
    bd = _style(rows, ["dc"], higher=False, key=abs)
    bt = _style(rows, ["hn", "ha", "rn", "ra"])
    dag = {h: DAG if I["sig"][f"{_best_base(rows, k)}|{h}"]["lo"] > 0 else "" for h, k in (("q_nasa", "n"), ("q_arousal", "a"))}
    L = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
         " & \\multicolumn{6}{c}{Logistic regression} & \\multicolumn{2}{c}{Gradient boosting} & \\multicolumn{2}{c}{Random forest} \\\\",
         "\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
         "Method & \\aucC & \\aucR & NASA-TLX & SAM arousal & state & phys. & NASA-TLX & SAM arousal & NASA-TLX & SAM arousal \\\\", "\\midrule"]
    for m in METH:
        c = b[m]
        n = c[2] + (dag["q_nasa"] if m == "itriad" else "")
        a = c[3] + (dag["q_arousal"] if m == "itriad" else "")
        L.append(f"{NM[m]} & {c[0]} & {c[1]} & {n} & {a} & {c[4]} & {bd[m][0]} & " + " & ".join(bt[m]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(tdir, "nointent.tex"), "w").write("\n".join(L) + "\n")
    # the per-construct table is written by scripts/construct_generalise.py (tables/constructs.tex)
    # within participant and within task
    Pn, W = R["person"], R["withintask"]
    views = [("mphrc", "q_nasa"), ("mphrc", "q_arousal"), ("wesad", "q_panas_na"), ("wesad", "q_arousal"),
             ("mphrc_all", "q_nasa"), ("mphrc_all", "q_arousal")]
    rows = {m: {f"{d}|{q}": Pn[d][q][m] for d, q in views} | {"wn": W["q_nasa"]["conc"][m], "wa": W["q_arousal"]["conc"][m]}
            for m in METH}
    rows["itriad_rep"] = {f"{d}|{q}": np.nan for d, q in views} | {"wn": W["q_nasa"]["conc"]["itriad_rep"],
                                                                     "wa": W["q_arousal"]["conc"]["itriad_rep"]}
    cols = [f"{d}|{q}" for d, q in views] + ["wn", "wa"]
    b = _style(rows, cols)
    for k, q in ((6, "q_nasa"), (7, "q_arousal")):  # dagger: the readout above every baseline in the bootstrap
        if all(W[q][f"itriad_rep-{m}"]["lo"] > 0 for m in METH):
            b["itriad_rep"][k] += DAG
    hn = {"q_nasa": "NASA", "q_arousal": "SAM", "q_panas_na": "PANAS", "q_nasaB": "NASA~B"}
    L = ["\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
         " & \\multicolumn{6}{c}{Within-participant held-out AUC} & \\multicolumn{2}{c}{Same task, repetitions} \\\\",
         "\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}",
         " & \\multicolumn{2}{c}{MP-HRC day~1} & \\multicolumn{2}{c}{WESAD} & \\multicolumn{2}{c}{MP-HRC days~1--2} & \\multicolumn{2}{c}{MP-HRC day~2} \\\\",
         "Method & " + " & ".join(f"{hn[q]} ({Pn[d][q]['n']})" for d, q in views) +
         f" & NASA ({W['q_nasa']['n_participants']}) & SAM ({W['q_arousal']['n_participants']}) \\\\", "\\midrule"]
    for m in METH + ["itriad_rep"]:
        name = NM[m] if m != "itriad_rep" else "\\quad within-person readout"
        L.append(f"{name} & " + " & ".join(b[m]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(tdir, "withinperson.tex"), "w").write("\n".join(L) + "\n")
    # the readout against every questionnaire item (construct check of the repetition readout)
    IN = {"q_stai": "STAI (training)", "q_nasa": "NASA-TLX", "q_mental": "mental demand", "q_physical": "physical demand",
          "q_temporal": "temporal demand", "q_performance": "performance", "q_effort": "effort",
          "q_frustration": "frustration", "q_valence": "valence, reversed", "q_arousal": "SAM arousal",
          "q_dominance": "dominance, reversed"}
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         " & & & \\multicolumn{2}{c}{Within-person readout} & \\\\", "\\cmidrule(lr){4-5}",
         "Questionnaire item & Pairs (participants) & Deployed detector & All pairs (95\\% CI) & Rating rose & Best baseline \\\\",
         "\\midrule"]
    for q in REP_ITEMS:
        w = W[q]
        bb = max(METH[:-1] if METH[-1] == "itriad" else METH, key=lambda m: w["conc"][m])
        lo, hi = w["ci"]["itriad_rep"]
        L.append(f"{IN[q]} & {w['n_pairs']} ({w['n_participants']}) & {_f(w['conc']['itriad'])} & "
                 f"{_f(w['conc']['itriad_rep'])} ({_f(lo)}, {_f(hi)}) & {_f(w['rose']['conc']['itriad_rep'])} & "
                 f"{_f(w['conc'][bb])} ({SH[bb]}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(tdir, "repetition.tex"), "w").write("\n".join(L) + "\n")
    # deployment-style preprocessing
    K = R["calib"]
    rows = {}
    for m in METH:
        rows[m] = {f"{d}|{q}": K[d][m]["calib"][q] for d, q in views}
        rows[m]["mean"] = float(np.mean([rows[m][f"{d}|{q}"] for d, q in views]))
        rows[m]["dmean"] = float(np.mean([K[d][m]["default"][q] for d, q in views]))
        rows[m]["cC"] = K["mphrc_all"][m]["calib"]["C"]
    cols = [f"{d}|{q}" for d, q in views] + ["mean", "dmean"]
    b = _style(rows, cols)
    L = ["\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
         " & \\multicolumn{2}{c}{MP-HRC day~1} & \\multicolumn{2}{c}{WESAD} & \\multicolumn{2}{c}{MP-HRC days~1--2} & & \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Method & " + " & ".join(hn[q] for d, q in views) + " & Avg. & Avg., default \\\\", "\\midrule"]
    for m in METH:
        L.append(f"{NM[m]} & " + " & ".join(b[m]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(tdir, "calib.tex"), "w").write("\n".join(L) + "\n")
    out_calib = {m: dict(mean=rows[m]["mean"], dmean=rows[m]["dmean"]) for m in METH}
    # LOADX under the mental-load and the task-versus-rest coding
    if "loadx" in R:
        X = R["loadx"]
        S, Tk = X["loadx"]["families"], X["loadx_task"]["families"]
        rows = {m: dict(sG=S["lr"][m]["G"], sR=S["lr"][m]["R"], tG=Tk["lr"][m]["G"], tR=Tk["lr"][m]["R"], cv=Tk["lr"][m]["conv"],
                        dc=Tk["lr"][m]["disc"], hG=Tk["hgb"].get(m, {}).get("G", np.nan), hd=Tk["hgb"].get(m, {}).get("disc", np.nan),
                        rG=Tk["rf"].get(m, {}).get("G", np.nan), rd=Tk["rf"].get(m, {}).get("disc", np.nan)) for m in METH}
        cols = ["sG", "sR", "tG", "tR", "cv", "dc", "hG", "hd", "rG", "rd"]
        b = {m: [] for m in METH}
        for c in cols:
            st = _style(rows, [c], key=abs if c in ("dc", "hd", "rd") else None, higher=c not in ("dc", "hd", "rd"))
            for m in METH:
                b[m] += st[m]
        dif = Tk["lr"]["_diff"]
        tg_dag = DAG if dif[f"{_best_base(rows, 'tG')}|G"]["lo"] > 0 else ""
        L = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Mental-load coding, LR} & \\multicolumn{4}{c}{Task-versus-rest coding, LR} & "
             "\\multicolumn{2}{c}{Task vs.\\ rest, HGB} & \\multicolumn{2}{c}{Task vs.\\ rest, RF} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
             "Method & \\aucG & \\aucR & \\aucG & \\aucR & state & phys. & \\aucG & phys. & \\aucG & phys. \\\\", "\\midrule"]
        for m in METH:
            c = list(b[m])
            if m == "itriad":
                c[2] += tg_dag
            L.append(f"{NM[m]} & " + " & ".join(c) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(tdir, "loadx.tex"), "w").write("\n".join(L) + "\n")
    # summary across settings (supplement)
    if "simple" in R:
        V = R["simple"]["values"]
        cols = ["sound12", "full_nasa", "full_sam", "ni_nasa", "ni_sam", "calib6", "loadx_G", "loadx_disc", "wt_nasa", "wt_sam"]
        _simple_table(os.path.join(tdir, "simple.tex"), V, SIMPLE, cols)
    return out_calib


def _simple_table(path, V, SM, cols):
    rows = {m: {c: V[m][c] for c in cols} for m in SM}
    b = {m: [] for m in SM}
    for c in cols:
        st = _style(rows, [c], key=abs if c == "loadx_disc" else None, higher=c != "loadx_disc")
        for m in SM:
            b[m] += st[m]
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         " & Sound & \\multicolumn{4}{c}{Full MultiPhysio-HRC protocol} & Rest-only & "
         "\\multicolumn{2}{c}{LOADX, task vs.\\ rest} & \\multicolumn{2}{c}{Same task} \\\\",
         " & designs & \\multicolumn{2}{c}{coded as load} & \\multicolumn{2}{c}{no intent} & reference & "
         "\\aucG & phys. & \\multicolumn{2}{c}{repetitions} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
         "Method & (12) & NASA & SAM & NASA & SAM & (6) & & & NASA & SAM \\\\", "\\midrule"]
    for m in SM:
        L.append(f"{NM[m]} & " + " & ".join(b[m]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["intent", "construct", "person", "withintask", "calib", "gaps", "loadx", "simple", "tables"]
    R = load()
    for p in parts:
        if p == "tables":
            write_tables()
            continue
        R[p] = globals()[p]()
        json.dump(R, open(OUT, "w"), indent=1, default=float)
        print(p, json.dumps(R[p], default=float)[:300], flush=True)
