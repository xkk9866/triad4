"""Tables and statistics of the paper from the cached runs.

Deterministic learners (logistic regression, gradient boosting at these sample sizes) are run once; the stochastic
ones (random forests, temporal networks, MLPs) are reported as the mean over seeds 0-2.  The paired bootstrap tests
concern the deterministic logistic-regression family.

    python scripts/revision_tables.py --out paper/tables      -> *.tex + results/revision_summary.json

Every number in the manuscript that concerns the four main settings is produced here: the main and failed-design
tables, the held-out-questionnaire table with its participant-level paired bootstrap, the non-inferiority analysis
with a declared margin (two one-sided tests, Bonferroni over the nine comparisons), the regret summaries, the
ablations, the physiological-baseline comparison, the further corpora and the by-products.
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.stats import spearmanr

from triad.evaluation import DATASETS, _auc, load_dataset, make_method
from triad.model import attenuation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = os.path.join(ROOT, "results", "runs")
DSN = {"mphrc": "\\mphrc day~1", "wesad": "\\wesad", "sensecobot": "\\sensecobot", "mphrc_all": "\\mphrc days~1--2",
       "swell": "SWELL-KW", "wdd": "Stress-and-Exercise", "cogload": "CogLoad", "case": "CASE"}
# Every comparison: the two labelling conventions and the published methods, named as in their sources, and TRIAD.
NAMES = {"cond": "Condition-only~\\cite{schmidt2018wesad}", "report": "Report-only~\\cite{bussolan2025multiphysio}",
         "mlp_gce": "GCE~\\cite{zhang2018generalized}", "mlp_sce": "SCE~\\cite{wang2019symmetric}",
         "mlp_forward": "Forward correction~\\cite{patrini2017making}", "mlp_coteach": "Co-teaching~\\cite{han2018coteaching}",
         "cl": "Confident learning~\\cite{northcutt2021confident}", "simifeat": "SimiFeat~\\cite{zhu2022detecting}", "mlp_anl": "ANL-CE~\\cite{ye2023active}",
         "mlp_eps": "CE$_\\epsilon$+MAE~\\cite{wang2024epsilon}", "mlp_jal": "JAL-CE~\\cite{wang2025joint}",
         "raykar": "Raykar et al.~\\cite{raykar2010learning}",
         "itriad": "\\textbf{\\triad}",
         # the two simple versions of TRIAD shown under it in the main tables
         "itriad+cq": "\\quad simple: no physiology in the posterior"}
SIMPLE_TRIAD = []  # comparison tables list published methods and TRIAD only
SHORT = {"itriad+cq": "$\\tau{=}0$", "cond": "Cond.", "report": "Report", "cl": "CL", "simifeat": "SimiFeat", "raykar": "Raykar", "itriad": "\\triad", "mlp_anl": "ANL", "mlp_eps": "CE$_\\epsilon$",
         "mlp_jal": "JAL",
         "mlp_gce": "GCE", "mlp_sce": "SCE", "mlp_forward": "F-corr.", "mlp_coteach": "Co-teach."}
# the labelling conventions and the published baselines: label cleaning (CL 2021, SimiFeat 2022) and the two labels
# as annotators (Raykar et al. 2010)
PUB = ["cond", "report", "cl", "simifeat", "raykar"]
LR_ONLY = set()
TREE_PUB = [m for m in PUB if m not in LR_ONLY]
MLPS = ["mlp_gce", "mlp_sce", "mlp_forward", "mlp_coteach", "mlp_anl", "mlp_eps", "mlp_jal"]
MAIN_METHODS = ["cond", "report"] + MLPS + ["cl", "simifeat", "raykar", "itriad"]
HO_METHODS = PUB + ["itriad"]
# convergent held-out views: questionnaires of states related to the training construct (workload, arousal, negative
# affect).  SenseCobot's only other item is physical demand, a discriminant item as on the full MultiPhysio-HRC
# protocol, so SenseCobot has no convergent held-out view (scripts/construct_generalise.py reports its loading)
HELDOUT = {"mphrc": ("q_stai", [("q_nasa", "NASA-TLX"), ("q_arousal", "SAM arousal")]),
           "wesad": ("q_stai6", [("q_panas_na", "PANAS neg.\\ affect"), ("q_arousal", "SAM arousal")]),
           "mphrc_all": ("q_stai", [("q_nasa", "NASA-TLX"), ("q_arousal", "SAM arousal")])}
SOUND = ["mphrc", "wesad", "sensecobot"]
B = 2000
STOCH = {"rf", "resnet", "crnn", "tfm"}
SEEDS = (0, 1, 2)
SD = {}  # largest across-seed SD per learner kind, for the captions
_D = {}


def data(ds, norm="all"):
    if (ds, norm) not in _D:
        _D[(ds, norm)] = load_dataset(ds, norm=norm)
    return _D[(ds, norm)]


def scores(ds, meth, fam="lr", q=None, level="task", seed=0):
    q = q or DATASETS[ds]["primary"]
    f = os.path.join(RUNS, ds, q, level, fam, f"{meth}_s{seed}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    d = data(ds, "rest" if level == "task_rest" else "all")
    assert (z["session"] == d.session).all(), f
    return z["scores"]


def kind(meth, fam):
    return "mlp" if meth.startswith("mlp_") else ("rf" if fam == "rf" else ("temporal" if fam in STOCH else None))


def seed_scores(ds, meth, fam="lr", q=None, level="task"):
    """Scores of seeds 0-2 for a stochastic learner, of seed 0 otherwise (None if the run does not exist)."""
    s0 = scores(ds, meth, fam, q, level)
    if s0 is None or kind(meth, fam) is None:
        return None if s0 is None else [s0]
    out = [s0] + [scores(ds, meth, fam, q, level, seed=k) for k in SEEDS[1:]]
    if any(s is None for s in out):  # every stochastic cell is averaged over the same seeds
        raise FileNotFoundError(f"{ds}/{q}/{level}/{fam}/{meth}: missing seeds")
    return out


def mauc(y, ss, k=None):
    """Mean AUC over the seeds' scores; records the across-seed SD of stochastic learners."""
    if ss is None:
        return np.nan
    v = [_auc(y, s) for s in ss]
    if k and len(v) > 1 and all(np.isfinite(v)):
        SD[k] = max(SD.get(k, 0.0), float(np.std(v, ddof=1)))
    return float(np.mean(v))


def mrho(d, q, ss):
    return np.nan if ss is None else float(np.mean([rho(d, q, s) for s in ss]))


def labels(d, q, metric):
    dd = d.design.astype(float)
    dd[dd < 0] = np.nan
    if metric == "C":
        return dd
    R = d.R[q]
    if metric == "R":
        return R
    if metric == "A":
        agree = np.isfinite(dd) & np.isfinite(R) & (dd == R)
        return np.where(agree, dd, np.nan)
    return d.R[metric]  # a held-out questionnaire


def rho(d, q, s):
    qc = d.Qc[q]
    ok = np.isfinite(qc) & np.isfinite(s)
    return spearmanr(s[ok], qc[ok]).correlation


def boot_draws(d, seed=0):
    rng = np.random.default_rng(seed)
    subs = np.unique(d.subj)
    by = {s: np.where(d.subj == s)[0] for s in subs}
    return [np.concatenate([by[s] for s in rng.choice(subs, len(subs))]) for _ in range(B)]


def paired(d, y, sa, sb, draws):
    diffs = []
    for idx in draws:
        a, b = _auc(y[idx], sa[idx]), _auc(y[idx], sb[idx])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(a - b)
    diffs = np.asarray(diffs)
    return float(_auc(y, sa) - _auc(y, sb)), diffs


def ci(diffs, level):
    a = (1 - level) / 2
    return float(np.quantile(diffs, a)), float(np.quantile(diffs, 1 - a))


def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def sgn(x):
    return "--" if not np.isfinite(x) else ("+0.000" if abs(x) < 5e-4 else f"{x:+.3f}")


def bold_best(vals, fmt=f3, tol=5e-4):
    best = np.nanmax([v for v in vals if v is not None and np.isfinite(v)]) if any(v is not None and np.isfinite(v) for v in vals) else None
    return [("\\textbf{" + fmt(v) + "}") if (best is not None and v is not None and np.isfinite(v) and v >= best - tol) else fmt(v) for v in vals]


# ============================================================================ tables


def POOLED():
    fn = os.path.join(ROOT, "results", "heldout_pooled.json")
    return json.load(open(fn)) if os.path.exists(fn) else {}


def heldout_values(fams=("lr", "hgb", "rf"), meths=None):
    meths = meths or HO_METHODS
    out = {}
    for ds, (qt, views) in HELDOUT.items():
        d = data(ds)
        for qe, vname in views:
            for fam in fams:
                out[(ds, qe, fam)] = {m: mauc(d.R[qe], seed_scores(ds, m, fam, q=qt), kind(m, fam)) for m in meths}
    return out


def table_heldout(out, H, meths=None, fname="heldout.tex", with_pooled=True):
    HM = meths or HO_METHODS
    famn = {"lr": "LR", "hgb": "HGB", "rf": "RF"}
    lines = ["\\begin{tabular}{lll" + "r" * len(HM) + "}", "\\toprule",
             "Dataset & Held-out view & Model & " + " & ".join(SHORT[m] for m in HM) + " \\\\", "\\midrule"]
    stats = {m: dict(best=0, close=0, vals=[], gaps=[]) for m in HM}
    last = None
    for (ds, qe, fam), v in H.items():
        vals = [v[m] for m in HM]
        best = np.nanmax(vals)
        for m in HM:
            stats[m]["vals"].append(v[m])
            stats[m]["gaps"].append(best - v[m])
            stats[m]["best"] += int(v[m] >= best - 5e-4)
            stats[m]["close"] += int(v[m] >= best - 0.01)
        if last is not None and last != ds:
            lines.append("\\midrule")
        last = ds
        vname = dict(HELDOUT[ds][1])[qe]
        lines.append(f"{DSN[ds]} & {vname} & {famn[fam]} & " + " & ".join(bold_best(vals)) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{3}{l}{Mean AUC over the 21 rows} & " + " & ".join(f3(np.nanmean(stats[m]['vals'])) for m in HM) + " \\\\")
    lines.append("\\multicolumn{3}{l}{Mean shortfall from the best} & " + " & ".join(f3(np.nanmean(stats[m]['gaps'])) for m in HM) + " \\\\")
    lines.append("\\multicolumn{3}{l}{Rows best / within 0.01} & " + " & ".join(f"{stats[m]['best']}/{stats[m]['close']}" for m in HM) + " \\\\")
    P = POOLED().get("pooled", {}) if with_pooled else {}  # participant-weighted over every sound design with an independent instrument
    if P:
        lines.append("\\midrule")
        for fam in ("lr", "hgb", "rf"):
            if P.get(fam):
                vals = [P[fam]["auc"].get(m, np.nan) for m in HM]
                lines.append(f"\\multicolumn{{2}}{{l}}{{Pooled, 4 sound designs ({P[fam]['n_participants']} part.)$^\\S$}} & {famn[fam]} & "
                             + " & ".join(bold_best(vals)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, fname), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    summ = {m: dict(mean=float(np.nanmean(s["vals"])), gap=float(np.nanmean(s["gaps"])), worst_gap=float(np.nanmax(s["gaps"])),
                    best=s["best"], close=s["close"]) for m, s in stats.items()}
    for grp, dss in (("sound", SOUND), ("failed", ["mphrc_all"])):
        for m in HM:
            summ[m][f"mean_{grp}"] = float(np.nanmean([v[m] for (ds, _, _), v in H.items() if ds in dss]))
    return summ


def table_heldout_sig(out, fam="lr", base=tuple(PUB)):
    lines = ["\\begin{tabular}{ll" + "c" * len(base) + "}", "\\toprule",
             "Dataset & Held-out view & " + " & ".join(f"vs {SHORT[b]}" for b in base) + " \\\\", "\\midrule"]
    res = {}
    for ds, (qt, views) in HELDOUT.items():
        d = data(ds)
        draws = boot_draws(d)
        st = scores(ds, "itriad", fam, q=qt)
        n_fam = len(views) * len(base)  # Bonferroni family: every comparison within one setting
        for qe, vname in views:
            cells = []
            for b in base:
                sb = scores(ds, b, fam, q=qt)
                m, diffs = paired(d, d.R[qe], st, sb, draws)
                lo, hi = ci(diffs, 0.95)
                loB, hiB = ci(diffs, 1 - 0.05 / n_fam)
                star = "$^{*}$" if (lo > 0 or hi < 0) else ""
                star += "$^{\\dagger}$" if (loB > 0 or hiB < 0) else ""
                cells.append(f"{sgn(m)} [{sgn(lo)}, {sgn(hi)}]{star}")
                res[f"{ds}|{qe}|{b}"] = dict(diff=m, lo=lo, hi=hi, loB=loB, hiB=hiB, n_family=n_fam)
            lines.append(f"{DSN[ds]} & {dict(views)[qe]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "heldout_sig.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


def table_significance(out, fam="lr", base=tuple(PUB)):
    """TRIAD minus each baseline, 95% participant-level paired bootstrap, every setting x axis (scope of Section 6.1)."""
    lines = ["\\begin{tabular}{ll" + "c" * 3 + "}", "\\toprule", "Setting & Baseline & \\aucC & \\aucR & \\aucA \\\\", "\\midrule"]
    res = {}
    for ds in SOUND + ["mphrc_all"]:
        d, q = data(ds), DATASETS[ds]["primary"]
        draws = boot_draws(d)
        st = scores(ds, "itriad", fam)
        for b in base:
            sb = scores(ds, b, fam)
            cells = []
            for met in ("C", "R", "A"):
                y = labels(d, q, met)
                m, diffs = paired(d, y, st, sb, draws)
                lo, hi = ci(diffs, 0.95)
                n_fam = len(base) * 3  # Bonferroni family: one setting (every baseline x three axes)
                loB, hiB = ci(diffs, 1 - 0.05 / n_fam)
                star = "$^{*}$" if (lo > 0 or hi < 0) else ""
                star += "$^{\\dagger}$" if (loB > 0 or hiB < 0) else ""
                cells.append(f"{sgn(m)} [{sgn(lo)}, {sgn(hi)}]{star}")
                res[f"{ds}|{b}|{met}"] = dict(diff=m, lo=lo, hi=hi, loB=loB, hiB=hiB, n_family=n_fam)
            lines.append(f"{DSN[ds]} & {SHORT[b]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "significance.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


def table_noninferiority(out, fam="lr", margin=0.03, alt=(0.02, 0.05), ref="cond"):
    """Two one-sided tests of TRIAD against B1 on the sound designs: non-inferior at margin M if the lower bound of the
    (1 - 2 alpha) interval exceeds -M.  Nine comparisons (3 settings x 3 axes; WESAD's C and A are at 1.000 for both
    methods and are tested on R only, so seven are estimable); Bonferroni: alpha = 0.05 / n per one-sided test."""
    rows = []
    for ds in SOUND:
        d, q = data(ds), DATASETS[ds]["primary"]
        draws = boot_draws(d)
        st, sb = scores(ds, "itriad", fam), scores(ds, ref, fam)
        for met in ("C", "R", "A"):
            y = labels(d, q, met)
            m, diffs = paired(d, y, st, sb, draws)
            if np.allclose(diffs, 0):
                rows.append(dict(ds=ds, met=met, diff=m, degenerate=True))
                continue
            rows.append(dict(ds=ds, met=met, diff=m, diffs=diffs))
    n = sum(1 for r in rows if not r.get("degenerate"))
    alpha = 0.05 / n
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Setting & Axis & $\\Delta$ & 90\\% interval & " + f"{100 * (1 - 2 * alpha):.1f}\\% interval & "
             + f"NI at {margin:.2f} & NI at {alt[0]:.2f} / {alt[1]:.2f} \\\\", "\\midrule"]
    res = []
    for r in rows:
        axis = {"C": "\\aucC", "R": "\\aucR", "A": "\\aucA"}[r["met"]]
        if r.get("degenerate"):
            lines.append(f"{DSN[r['ds']]} & {axis} & {sgn(r['diff'])} & \\multicolumn{{4}}{{c}}{{$\\Delta=0$ in every resample}} \\\\")
            res.append(dict(ds=r["ds"], met=r["met"], diff=r["diff"], degenerate=True))
            continue
        lo90, hi90 = ci(r["diffs"], 0.90)
        loB, hiB = ci(r["diffs"], 1 - 2 * alpha)
        ni = loB > -margin
        ni_alt = [loB > -a for a in alt]
        yes = lambda b: "yes" if b else "no"
        lines.append(f"{DSN[r['ds']]} & {axis} & {sgn(r['diff'])} & [{sgn(lo90)}, {sgn(hi90)}] & [{sgn(loB)}, {sgn(hiB)}] & "
                     f"{yes(ni)} & {yes(ni_alt[0])} / {yes(ni_alt[1])} \\\\")
        res.append(dict(ds=r["ds"], met=r["met"], diff=r["diff"], lo90=lo90, hi90=hi90, loB=loB, hiB=hiB, ni=bool(ni),
                        ni_uncorrected=bool(lo90 > -margin), ni_alt=[bool(x) for x in ni_alt]))
    # Pooled over the sound designs: the participant-weighted mean of the per-design differences, with the designs'
    # independent participant bootstraps combined draw by draw; a separate family of three tests (one per axis).
    npart = {ds: len(np.unique(data(ds).subj)) for ds in SOUND}
    alpha_p = 0.05 / 3
    lines.append("\\midrule")
    pooled = []
    for met in ("C", "R", "A"):
        rr = [r for r in rows if r["met"] == met and not r.get("degenerate")]
        w = np.array([npart[r["ds"]] for r in rr], float)
        w /= w.sum()
        m = float(sum(wi * r["diff"] for wi, r in zip(w, rr)))
        k = min(len(r["diffs"]) for r in rr)  # independent bootstraps per design, combined draw by draw
        diffs = sum(wi * np.asarray(r["diffs"])[:k] for wi, r in zip(w, rr))
        lo90, hi90 = ci(diffs, 0.90)
        loB, hiB = ci(diffs, 1 - 2 * alpha_p)
        ni, ni_alt = loB > -margin, [loB > -a for a in alt]
        yes = lambda b: "yes" if b else "no"
        axis = {"C": "\\aucC", "R": "\\aucR", "A": "\\aucA"}[met]
        lines.append(f"Pooled ({len(rr)} designs) & {axis} & {sgn(m)} & [{sgn(lo90)}, {sgn(hi90)}] & [{sgn(loB)}, {sgn(hiB)}]$^\\ddagger$ & "
                     f"{yes(ni)} & {yes(ni_alt[0])} / {yes(ni_alt[1])} \\\\")
        pooled.append(dict(met=met, n_designs=len(rr), diff=m, lo90=lo90, hi90=hi90, loB=loB, hiB=hiB, ni=bool(ni),
                           ni_alt=[bool(x) for x in ni_alt]))
    # Pooled over every sound design with an estimable design label, further corpora included (scripts/heldout_pooled.py)
    P = POOLED().get("pooled_ni", {}).get(fam)
    if P:
        lines.append("\\midrule")
        yes = lambda v: "yes" if v else "no"
        for met in ("C", "R"):
            x = P[met]
            axis = {"C": "\\aucC", "R": "\\aucR"}[met]
            lines.append(f"Pooled ({len(P['corpora'])} designs, {P['n_participants']} part.) & {axis} & {sgn(x['diff'])} & "
                         f"[{sgn(x['lo90'])}, {sgn(x['hi90'])}] & [{sgn(x['loB'])}, {sgn(x['hiB'])}]$^\\S$ & "
                         f"{yes(x['loB'] > -margin)} & {yes(x['loB'] > -alt[0])} / {yes(x['loB'] > -alt[1])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "noninferiority.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return dict(margin=margin, n_tests=n, alpha_one_sided=alpha, rows=res, pooled=pooled, alpha_pooled=alpha_p,
                participants=npart)


def table_regret(out, H):
    """Observable-label cells (sound designs x 3 families x {C, R, A}; WESAD on R) and held-out cells."""
    cells = []
    for fam in ("lr", "hgb", "rf"):
        for ds in SOUND:
            d, q = data(ds), DATASETS[ds]["primary"]
            for met in ("C", "R", "A"):
                if ds == "wesad" and met != "R":
                    continue
                v = {m: mauc(labels(d, q, met), seed_scores(ds, m, fam), kind(m, fam)) for m in HO_METHODS}
                cells.append(v)
    obs = {m: [np.nanmax(list(c.values())) - c[m] for c in cells] for m in HO_METHODS}
    ho = {m: [np.nanmax(list(v.values())) - v[m] for v in H.values()] for m in HO_METHODS}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Method & \\multicolumn{2}{c}{Observable labels (21 cells)} & \\multicolumn{2}{c}{Held-out views (21 cells)} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}", " & mean & max & mean & max \\\\", "\\midrule"]
    for m in HO_METHODS:
        lines.append(f"{NAMES[m]} & {f3(np.nanmean(obs[m]))} & {f3(np.nanmax(obs[m]))} & {f3(np.nanmean(ho[m]))} & {f3(np.nanmax(ho[m]))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "regret.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: dict(obs_mean=float(np.nanmean(obs[m])), obs_max=float(np.nanmax(obs[m])), ho_mean=float(np.nanmean(ho[m])),
                    ho_max=float(np.nanmax(ho[m]))) for m in HO_METHODS}


ABL = [("itriad", "\\triad"), ("itriad+flat", "$-$ intent tree (one multinomial head)"),
       ("itriad+nomarg", "$-$ instrument marginalisation"),
       ("itriad+eta0", "$-$ within-condition head ($\\eta=0$)"), ("itriad+eta1", "$-$ report calibration ($\\eta=1$)"),
       ("itriad+cq", "$-$ physiology in the posterior ($\\tau=0$)"),
       ("itriad+noanchor", "$-$ report-validity constraint"), ("itriad+nocf", "$-$ cross-fitting"),
       ("itriad+noc", "$-$ condition view"), ("itriad+noq", "$-$ report view"), ("itriad+noalpha", "$-$ person baselines"),
       ("itriad+a0", "$-$ design prior ($a=0$)"),
       ("itriad+student", "Student-$t$ report model")]



def table_practices(out):
    """Physiological baselines: all-session z-scores against rest-referenced features."""
    meths = ["cond", "report", "raykar", "itriad"]  # methods shown with rest-referenced features
    lines = ["\\begin{tabular}{ll" + "ccc" * 2 + "}", "\\toprule",
             "Setting & Method & \\multicolumn{3}{c}{All-session z-scores} & \\multicolumn{3}{c}{Rest-referenced} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}", " & & \\aucC & \\aucR & $\\bar H$ & \\aucC & \\aucR & $\\bar H$ \\\\", "\\midrule"]
    res = {}
    for ds in ["mphrc", "wesad", "sensecobot", "mphrc_all"]:
        q = DATASETS[ds]["primary"]
        for m in meths:
            row = []
            for level, norm in (("task", "all"), ("task_rest", "rest")):
                d = data(ds, norm)
                s = scores(ds, m, level=level)
                if s is None:
                    row += [np.nan] * 3
                    continue
                if ds not in HELDOUT:   # no convergent held-out view (SenseCobot)
                    hv = [np.nan]
                else:
                    hv = [_auc(d.R[qe], s) for qe, _ in HELDOUT[ds][1]]
                row += [_auc(labels(d, q, "C"), s), _auc(labels(d, q, "R"), s), float(np.mean(hv))]
            res[f"{ds}|{m}"] = row
            lines.append(f"{DSN[ds] if m == meths[0] else ''} & {SHORT[m]} & " + " & ".join(f3(v) for v in row) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "practices.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {k: list(map(float, v)) for k, v in res.items()}



def byproducts(out):
    """Full-data TRIAD fit per setting: agreement, flip rates, ceiling, efficacy, calibrated eta."""
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             "Setting & Agree & $\\hat\\eps_C$ & $\\hat e_0^R$ & $\\hat e_1^R$ & $\\hat\\eps_R$ & Ceiling \\aucR & \\triad \\aucR & $\\hat\\eta$ \\\\", "\\midrule"]
    res = {}
    for ds in ["mphrc", "wesad", "sensecobot", "mphrc_all", "swell", "wdd", "case", "cogload"]:
        d, q = data(ds), DATASETS[ds]["primary"]
        m = make_method("itriad", "lr", 0)
        m.fit(d.X, d.cond, d.design, d.Q_for([q]), d.R[q], d.subj)
        dd = d.design.astype(float)
        dd[dd < 0] = np.nan
        R = d.R[q]
        ok = np.isfinite(dd) & np.isfinite(R)
        agree = float((dd[ok] == R[ok]).mean())
        nz = m.label_noise_from(m.gamma_, R)
        s = scores(ds, "itriad")
        res[ds] = dict(agree=agree, eps_C=float(m.eps_C_), e0=nz["e0"], e1=nz["e1"], eps_R=nz["eps"], ceiling=nz["ceiling"],
                       auc_R=float(_auc(R, s)) if s is not None else np.nan, eta=float(m.eta_),
                       pi={str(k): float(v) for k, v in m.pi_.items()}, beta=float(np.ravel(m.beta_)[0]),
                       sigma=float(np.ravel(m.sigma_)[0]), n_x=int(m.n_x_used_))
        r = res[ds]
        lines.append(f"{DSN[ds]} & {r['agree']:.2f} & {r['eps_C']:.2f} & {r['e0']:.2f} & {r['e1']:.2f} & {r['eps_R']:.2f} & "
                     f"{r['ceiling']:.2f} & {f3(r['auc_R'])} & {r['eta']:.2f} \\\\")
        if ds == "mphrc_all":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "byproducts.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res




def table_flip(out):
    """Manipulation-failure stress test: one condition's design intent inverted at a time (seven corpora, LR)."""
    f = os.path.join(ROOT, "results", "intent_flip_rev_lr.json")
    if not os.path.exists(f):
        return None
    F = json.load(open(f))
    meths = ["cond", "cl", "simifeat", "raykar", "itriad"]
    dss = [d for d in ["mphrc", "wesad", "sensecobot", "swell", "wdd", "case", "cogload"] if d in F]
    lines = ["\\begin{tabular}{lc" + "c" * len(meths) + "lc}", "\\toprule",
             "Corpus & Flips & " + " & ".join(SHORT[m] for m in meths) + " & Strongest & \\triad $-$ strongest (95\\% CI) \\\\", "\\midrule"]
    res = {}
    for ds in dss:
        r = F[ds]["methods"]
        loss = {m: (r[m]["C0_clean"] - r[m]["C0_mean"], r[m]["C0_clean"] - r[m]["C0_worst"]) for m in meths}
        best = min(v[0] for v in loss.values())
        cells = []
        for m in meths:
            a, b = loss[m]
            txt = f"{a:.3f} / {b:.3f}"
            cells.append("\\textbf{" + txt + "}" if a <= best + 5e-4 else txt)
        bm = max((m for m in meths if m != "itriad"), key=lambda m: r[m]["C0_mean"])  # strongest published baseline
        e = r[bm]["C0_mean_triad_minus"]
        lines.append(f"{DSN[ds]} & {F[ds]['n_flips']} & " + " & ".join(cells) + f" & {SHORT[bm]} & {sgn(e['est'])} [{sgn(e['ci'][0])}, {sgn(e['ci'][1])}] \\\\")
        res[ds] = dict(n=F[ds]["n_flips"], loss={m: list(v) for m, v in loss.items()}, strongest=bm, triad_minus_strongest=e,
                       triad_minus_B1=r["cond"]["C0_mean_triad_minus"], C0_mean={m: r[m]["C0_mean"] for m in meths},
                       R_mean={m: r[m]["R_mean"] for m in meths})
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "flip.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


def table_validity(out):
    """Convergent and discriminant validity on the full MultiPhysio-HRC protocol (scripts/discriminant.py)."""
    f = os.path.join(ROOT, "results", "discriminant.json")
    if not os.path.exists(f):
        return None
    V = json.load(open(f))["mphrc_all"]["fam"]
    fams = [("lr", "Logistic regression"), ("hgb", "Gradient boosting"), ("rf", "Random forest"),
            ("resnet", "ResNet-1D"), ("crnn", "CNN-BiGRU"), ("tfm", "CNN-Transformer")]
    meths = ["cond", "report", "raykar", "itriad"]
    lines = ["\\begin{tabular}{l" + "c" * len(meths) + "cc}", "\\toprule",
             "Model & " + " & ".join(SHORT[m] for m in meths) + " & \\multicolumn{2}{c}{\\triad $-$ strongest baseline (95\\% CI)} \\\\",
             "\\cmidrule(lr){" + f"{len(meths) + 2}-{len(meths) + 3}" + "}",
             " & " + " & ".join("state\\,/\\,phys." for _ in meths) + " & state & physical \\\\", "\\midrule"]
    res = {}
    for fam, name in fams:
        F = V.get(fam)
        if F is None:
            continue
        cells = []
        for m in meths:
            pm = lambda v: f"{v:+.2f}".replace("-", "$-$")
            cells.append(f"{pm(F[m]['conv'])}\\,/\\,{pm(F[m]['disc'])}" if m in F else "--")
        base = [m for m in PUB if m in F]  # every published baseline run with this model, shown or not
        bc = max(base, key=lambda m: F[m]["conv"])            # strongest on the state
        bd = min(base, key=lambda m: F[m]["disc"])            # least loading on physical demand
        dc, dd = F[bc]["conv_diff_ci"], F[bd]["disc_diff_ci"]
        lines.append(f"{name} & " + " & ".join(cells) + f" & {sgn(F[bc]['conv_diff'])} [{sgn(dc[0])}, {sgn(dc[1])}] ({SHORT[bc]})"
                     f" & {sgn(F[bd]['disc_diff'])} [{sgn(dd[0])}, {sgn(dd[1])}] ({SHORT[bd]}) \\\\")
        res[fam] = {m: dict(conv=F[m]["conv"], disc=F[m]["disc"]) for m in meths if m in F}
        res[fam]["diff_strongest"] = dict(conv_base=bc, conv=F[bc]["conv_diff"], conv_ci=dc, disc_base=bd, disc=F[bd]["disc_diff"], disc_ci=dd)
        res[fam]["diff_B1"] = dict(conv=F["cond"]["conv_diff"], conv_ci=F["cond"]["conv_diff_ci"], disc=F["cond"]["disc_diff"],
                                   disc_ci=F["cond"]["disc_diff_ci"])
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "validity.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res





# ============================================================================ benchmark tables, aligned metrics
# The accepted wearable-stress benchmarks report LOSO accuracy or balanced accuracy and F1 (WESAD, StressID,
# MultiPhysio-HRC) and AUROC (Amin et al. 2025).  The benchmark tables report exactly these three metrics against
# each label: the design label that those benchmarks evaluate against, and the self-report.  Metrics are computed
# over the pooled LOSO predictions (5-20 sessions per participant are too few for per-fold AUROC); stochastic
# learners show mean +- SD over seeds 0-2.  Extra measures (rho, AUC on the agreement subset, held-out means) are in
# the supplementary tables main_extra / ablation_extra / temporal_heldout.
from sklearn.metrics import balanced_accuracy_score, f1_score

TRIPLE = ("BAcc", "F1", "AUROC")
TGT = {"C": "Against the design label", "R": "Against the self-report"}
SOUND_GROUPS = [("C", "mphrc"), ("C", "sensecobot"), ("R", "mphrc"), ("R", "wesad"), ("R", "sensecobot")]
FAILED_GROUPS = [("C", "mphrc_all"), ("R", "mphrc_all")]
FAILED_HELD = [("mphrc_all", "q_nasa"), ("mphrc_all", "q_arousal")]
SOUND_HELD = [("mphrc", "q_nasa"), ("mphrc", "q_arousal"), ("mphrc", "mean"), ("wesad", "q_panas_na"), ("wesad", "q_arousal"),
              ("wesad", "mean")]
HNAME = {"q_nasa": "NASA-TLX", "q_arousal": "SAM arousal", "q_panas_na": "PANAS neg.\\ affect", "q_nasaB": "NASA-TLX B", "mean": "Mean"}
FAM_METHODS = TREE_PUB + ["itriad"]
TEMPORAL_METHODS = ["cond", "report", "raykar", "itriad"]
ARCHS = [("lr", "Logistic regression, features"), ("resnet", "ResNet-1D, raw signals"), ("crnn", "CNN-BiGRU, raw signals"),
         ("tfm", "CNN-Transformer, raw signals")]


def triple(y, s):
    """Balanced accuracy and macro-F1 at the 0.5 operating point (logit 0), and AUROC, over the LOSO predictions."""
    ok = np.isfinite(y) & np.isfinite(s)
    yt, yp = y[ok].astype(int), (s[ok] > 0).astype(int)
    return [balanced_accuracy_score(yt, yp), f1_score(yt, yp, average="macro"), _auc(y, s)]


def over_seeds(f, ss, k=None):
    """Mean and across-seed SD (None for a deterministic learner) of the metric vector f(scores)."""
    if ss is None:
        return None, None
    v = np.array([f(s) for s in ss], float)
    if len(v) == 1:
        return list(v[0]), None
    sd = v.std(0, ddof=1)
    if k:
        SD[k] = max(SD.get(k, 0.0), float(np.nanmax(sd)))
    return list(v.mean(0)), list(sd)


def ms(mu, sd, bold=False):
    s = f3(mu)
    if bold and np.isfinite(mu):
        s = "\\textbf{" + s + "}"
    # every cell shows the mean only; the largest across-seed SD of each stochastic learner is given in the caption
    return s


def bench_vals(groups, held, rows, fam):
    vals = {}
    for m, _ in rows:
        mu, sd = [], []
        ss_cache = {}
        for tgt, ds in groups:
            d, q = data(ds), DATASETS[ds]["primary"]
            ss = ss_cache.setdefault(ds, seed_scores(ds, m, fam))
            y = labels(d, q, tgt)
            a, b = over_seeds(lambda s: triple(y, s), ss, kind(m, fam))
            mu += a if a is not None else [np.nan] * 3
            sd += b if b is not None else [None] * 3
        for ds, qe in held:
            d = data(ds)
            ss = ss_cache.setdefault(ds, seed_scores(ds, m, fam))
            qs = [x for x, _ in HELDOUT[ds][1]] if qe == "mean" else [qe]
            a, b = over_seeds(lambda s: [float(np.mean([_auc(d.R[x], s) for x in qs]))], ss, kind(m, fam))
            mu.append(a[0] if a is not None else np.nan)
            sd.append(b[0] if b is not None else None)
        vals[m] = (mu, sd)
    return vals


def bench_header(groups, held, lead):
    nl, pre = len(lead), " & " * len(lead)
    spans = [(TGT[t], 3 * sum(1 for g, _ in groups if g == t)) for t in ("C", "R") if any(g == t for g, _ in groups)]
    if held and groups:
        spans.append(("Held-out questionnaires", len(held)))
    out = []
    if spans:
        c, top, cm = nl + 1, [], []
        for lab, k in spans:
            top.append(f"\\multicolumn{{{k}}}{{c}}{{{lab}}}")
            cm.append(f"\\cmidrule(lr){{{c}-{c + k - 1}}}")
            c += k
        out += [" & ".join(lead) + " & " + " & ".join(top) + " \\\\", " ".join(cm)]
    c, mid, cm = nl + 1, [], []
    for _, ds in groups:
        mid.append(f"\\multicolumn{{3}}{{c}}{{{DSN[ds]}}}")
        cm.append(f"\\cmidrule(lr){{{c}-{c + 2}}}")
        c += 3
    if groups and len({ds for _, ds in groups}) == 1:   # one dataset (named in the caption): metrics only
        out.append(pre + " & ".join(list(TRIPLE) * len(groups) + [HNAME[qe] for _, qe in held]) + " \\\\")
    elif groups:
        mid += [HNAME[qe] for _, qe in held]
        out += [(pre if spans else " & ".join(lead) + " & ") + " & ".join(mid) + " \\\\", " ".join(cm)]
        out.append(pre + " & ".join(list(TRIPLE) * len(groups) + ["AUROC"] * len(held)) + " \\\\")
    else:  # held-out questionnaires only: datasets, then questionnaires
        dss = list(dict.fromkeys(ds for ds, _ in held))
        for ds in dss:
            k = sum(1 for x, _ in held if x == ds)
            mid.append(f"\\multicolumn{{{k}}}{{c}}{{{DSN[ds]}}}")
            cm.append(f"\\cmidrule(lr){{{c}-{c + k - 1}}}")
            c += k
        out += [" & ".join(lead) + " & " + " & ".join(mid) + " \\\\", " ".join(cm),
                pre + " & ".join(HNAME[qe] for _, qe in held) + " \\\\"]
    return out


def bench_daggers(groups, held, rows, fam):
    """Dagger for TRIAD's AUROC cells that beat the best baseline of the column (paired participant bootstrap,
    two-sided p < 0.05); BAcc and F1 columns carry none."""
    from table_layout import marks_for
    meths = [m for m, _ in rows]
    if "itriad" not in meths:
        return {}
    out = {}
    j = 0
    specs = []
    for tgt, ds in groups:
        specs.append((j + 2, ds, lambda d, ds=ds, tgt=tgt: labels(d, DATASETS[ds]["primary"], tgt)))
        j += 3
    for ds, qe in held:
        qs = [qe] if qe != "mean" else None
        if qs:
            specs.append((j, ds, lambda d, qe=qe: d.R[qe]))
        j += 1
    for col, ds, yf in specs:
        d = data(ds)
        ss = {m: seed_scores(ds, m, fam) for m in meths}
        if any(v is None for v in ss.values()):
            continue
        mk, _ = marks_for(yf(d), ss, boot_draws(d), meths)
        out[col] = mk.get("itriad", "")
    return out


def bench_table(path, groups, blocks, held=(), lead=("Method",), bold=True):
    """blocks: (block label, family, [(method, row label)], indices of rows preceded by a rule).  Best of each column in
    bold, second best underlined; a dagger on TRIAD's AUROC when it beats the best baseline significantly."""
    ncol = 3 * len(groups) + len(held)
    lines = ["\\begin{tabular}{" + "l" * len(lead) + "c" * ncol + "}", "\\toprule"] + bench_header(groups, held, lead) + ["\\midrule"]
    res = {}
    for blab, fam, rows, rules in blocks:
        if blab and len(lead) == 1:   # model blocks as spanning header rows, which keeps the table narrow
            lines.append(f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\emph{{{blab}}}}} \\\\")
        vals = bench_vals(groups, held, rows, fam)
        dag = bench_daggers(groups, held, rows, fam) if bold else {}
        ms_ = [m for m, _ in rows]
        first, second = [], []
        for j in range(ncol):
            fin = sorted({round(vals[m][0][j], 3) for m in ms_ if np.isfinite(vals[m][0][j])}, reverse=True)
            first.append(fin[0] if fin else np.inf)
            second.append(fin[1] if len(fin) > 1 else np.inf)
        for i, (m, lab) in enumerate(rows):
            if i in rules and not bold:
                lines.append("\\midrule")
            mu, sd = vals[m]
            cells = []
            for j in range(ncol):
                r = round(mu[j], 3) if np.isfinite(mu[j]) else None
                c = ms(mu[j], sd[j], bold and r == first[j])
                if bold and r == second[j] and r != first[j]:
                    c = "\\underline{" + c + "}"
                if m == "itriad":
                    c += dag.get(j, "")
                cells.append(c)
            head = lab if len(lead) == 1 else f"{blab if i == 0 else ''} & {lab}"
            lines.append(f"{head} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
        res[fam] = {m: [float(x) for x in v[0]] for m, v in vals.items()}
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


def keyed(groups, held, v):
    k = {}
    for i, (tgt, ds) in enumerate(groups):
        for j, met in enumerate(TRIPLE):
            k[f"{ds}_{tgt}_{met}"] = v[3 * i + j]
        k[f"{ds}_{tgt}"] = v[3 * i + 2]
    for i, (ds, qe) in enumerate(held):
        k[f"{ds}_H_{qe}"] = v[3 * len(groups) + i]
    return k


def named(meths, rule="itriad"):
    rows = [(m, NAMES[m]) for m in meths]
    return rows, {i for i, (m, _) in enumerate(rows) if m == rule}


def table_main(out, fam="lr"):
    """Sound designs: BAcc, macro-F1 and AUROC against the design label and the self-report (Table 1)."""
    rows, rules = named(MAIN_METHODS + SIMPLE_TRIAD)
    r = bench_table(os.path.join(out, f"main_{fam}.tex"), SOUND_GROUPS, [(None, fam, rows, rules)])[fam]
    return {m: keyed(SOUND_GROUPS, (), v) for m, v in r.items()}


def table_failed(out, fam="lr"):
    """MultiPhysio-HRC days 1-2: the same metrics, plus AUROC against the two held-out questionnaires."""
    rows, rules = named((MAIN_METHODS if fam == "lr" else FAM_METHODS) + SIMPLE_TRIAD)
    r = bench_table(os.path.join(out, f"failed_{fam}.tex"), FAILED_GROUPS, [(None, fam, rows, rules)], FAILED_HELD)[fam]
    return {m: keyed(FAILED_GROUPS, FAILED_HELD, v) for m, v in r.items()}


def table_families(out, fam):
    """Supplementary tables for the tree families: the layouts of Tables 1 and 4."""
    rows, rules = named(FAM_METHODS)
    a = bench_table(os.path.join(out, f"main_{fam}.tex"), SOUND_GROUPS, [(None, fam, rows, rules)])[fam]
    b = table_failed(out, fam)
    return {"sound": {m: keyed(SOUND_GROUPS, (), v) for m, v in a.items()}, "failed": b}


def table_temporal(out):
    """Temporal networks on raw 60-s windows next to logistic regression on window features: sound designs (Table 9),
    the failed design (Table 9, second panel) and held-out questionnaires on the sound designs (supplement)."""
    blocks = [(name, arch, [(m, SHORT[m]) for m in TEMPORAL_METHODS], set()) for arch, name in ARCHS]
    lead = ("Method",)
    s = bench_table(os.path.join(out, "temporal.tex"), SOUND_GROUPS, blocks, lead=lead)
    f = bench_table(os.path.join(out, "temporal_failed.tex"), FAILED_GROUPS, blocks, FAILED_HELD, lead=lead)
    h = bench_table(os.path.join(out, "temporal_heldout.tex"), [], blocks, SOUND_HELD, lead=lead)
    return {"sound": {a: {m: keyed(SOUND_GROUPS, (), v) for m, v in s[a].items()} for a, _ in ARCHS},
            "failed": {a: {m: keyed(FAILED_GROUPS, FAILED_HELD, v) for m, v in f[a].items()} for a, _ in ARCHS},
            "heldout": {a: {m: keyed([], SOUND_HELD, v) for m, v in h[a].items()} for a, _ in ARCHS}}


ABL_GROUPS = [("C", "mphrc"), ("C", "sensecobot"), ("C", "mphrc_all"), ("R", "mphrc"), ("R", "sensecobot"), ("R", "mphrc_all")]


def table_ablation(out):
    """Ablations (Table 11): the benchmark metrics against both labels on the three settings that have a design."""
    rows = ABL
    r = bench_table(os.path.join(out, "ablation.tex"), ABL_GROUPS, [(None, "lr", rows, {1})], lead=("Variant",), bold=False)["lr"]
    return {m: keyed(ABL_GROUPS, (), v) for m, v in r.items()}


def table_ablation_extra(out):
    """Supplement: the ablations' AUC on the agreement subset and mean held-out AUC."""
    dss = ["mphrc", "sensecobot", "mphrc_all"]
    lines = ["\\begin{tabular}{l" + "cc" * len(dss) + "}", "\\toprule",
             "Variant & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[d]}}}" for d in dss) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(dss))),
             " & " + " & ".join(["\\aucA & $\\bar{H}$"] * len(dss)) + " \\\\", "\\midrule"]
    res = {}
    for m, label in ABL:
        row = []
        for ds in dss:
            d, q = data(ds), DATASETS[ds]["primary"]
            s = scores(ds, m)
            if s is None:
                raise ValueError(f"missing ablation run {ds} {m}")
            if ds not in HELDOUT:   # no convergent held-out view (SenseCobot)
                hv = [np.nan]
            else:
                hv = [_auc(d.R[qe], s) for qe, _ in HELDOUT[ds][1]]
            row += [_auc(labels(d, q, "A"), s), float(np.mean(hv))]
        res[m] = row
        lines.append(f"{label} & " + " & ".join(f3(v) for v in row) + " \\\\")
        if m == "itriad":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "ablation_extra.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: list(map(float, v)) for m, v in res.items()}


def table_main_extra(out, fam="lr"):
    """Supplement: participant-centred rank correlation (rho) and AUC on the agreement subset (AUC_A), the
    secondary measures that the benchmark tables leave out."""
    cols = [("mphrc", "rho"), ("mphrc", "A"), ("wesad", "rho"), ("sensecobot", "rho"), ("sensecobot", "A"),
            ("mphrc_all", "rho"), ("mphrc_all", "A")]
    vals = {}
    for m in MAIN_METHODS:
        row = []
        for ds, met in cols:
            d, q = data(ds), DATASETS[ds]["primary"]
            ss = seed_scores(ds, m, fam)
            row.append(mrho(d, q, ss) if met == "rho" else mauc(labels(d, q, met), ss, kind(m, fam)))
        vals[m] = row
    lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
             "Method & \\multicolumn{2}{c}{\\mphrc day~1} & \\wesad & \\multicolumn{2}{c}{\\sensecobot} & \\multicolumn{2}{c}{\\mphrc days~1--2} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
             " & $\\rho$ & \\aucA & $\\rho$ & $\\rho$ & \\aucA & $\\rho$ & \\aucA \\\\", "\\midrule"]
    colv = list(zip(*[vals[m] for m in MAIN_METHODS]))
    cells = {m: [] for m in MAIN_METHODS}
    for cv in colv:
        for m, c in zip(MAIN_METHODS, bold_best(list(cv))):
            cells[m].append(c)
    for m in MAIN_METHODS:
        if m == "itriad":
            lines.append("\\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells[m]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, f"main_extra.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: dict(zip([f"{a}_{b}" for a, b in cols], map(float, v))) for m, v in vals.items()}


EXTRA_DS = ["swell", "wdd", "case", "cogload"]


def table_extra(out):
    """Further corpora (Table S5): the benchmark metrics against the design label and the self-report."""
    meths = PUB + ["itriad"]
    rows, rules = named(meths)
    a = bench_table(os.path.join(out, "extra.tex"), [("C", d) for d in EXTRA_DS], [(None, "lr", rows, rules)])["lr"]
    b = bench_table(os.path.join(out, "extra_r.tex"), [("R", d) for d in EXTRA_DS], [(None, "lr", rows, rules)])["lr"]
    return {m: {**keyed([("C", d) for d in EXTRA_DS], (), a[m]), **keyed([("R", d) for d in EXTRA_DS], (), b[m])} for m in meths}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "tables"))
    ap.add_argument("--only", nargs="*", default=None, help="recompute these entries and keep the others from the summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(ROOT, "results", "revision_summary.json")
    S = json.load(open(fn)) if a.only and os.path.exists(fn) else {}
    want = lambda k: not a.only or k in a.only
    H = heldout_values() if any(want(k) for k in ("heldout", "regret")) else None
    jobs = [("main_lr", lambda: table_main(a.out)), ("failed_lr", lambda: table_failed(a.out)),
            ("heldout", lambda: table_heldout(a.out, H)), ("heldout_sig", lambda: table_heldout_sig(a.out)),
            ("significance", lambda: table_significance(a.out)), ("noninferiority", lambda: table_noninferiority(a.out)),
            ("regret", lambda: table_regret(a.out, H)), ("ablation", lambda: table_ablation(a.out)),
            ("practices", lambda: table_practices(a.out)), ("main_extra", lambda: table_main_extra(a.out)), ("ablation_extra", lambda: table_ablation_extra(a.out)), ("extra", lambda: table_extra(a.out)),
            ("main_hgb", lambda: table_families(a.out, "hgb")), ("main_rf", lambda: table_families(a.out, "rf")),
            ("byproducts", lambda: byproducts(a.out)), ("flip", lambda: table_flip(a.out)),
            ("temporal", lambda: table_temporal(a.out)), ("validity", lambda: table_validity(a.out))]
    for k, f in jobs:
        if want(k):
            S[k] = f()
            if k == "heldout":
                S["heldout_cells"] = {f"{c[0]}|{c[1]}|{c[2]}": v for c, v in H.items()}
    S.setdefault("seed_sd", {}).update(SD)
    json.dump(S, open(fn, "w"), indent=1, default=float)
    print(json.dumps({k: S[k] for k in ("heldout", "regret", "noninferiority") if k in S}, indent=1, default=float)[:6000])
