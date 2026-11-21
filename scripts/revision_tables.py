"""Tables and statistics of the revised paper from the cached seed-0 runs.

    python scripts/revision_tables.py --out paper/tables      -> *.tex + results/revision_summary.json

Every number in the manuscript that concerns the four main settings is produced here: the main and failed-design
tables, the held-out-questionnaire table with its participant-level paired bootstrap, the non-inferiority analysis
with a declared margin (two one-sided tests, Bonferroni over the nine comparisons), the regret summaries, the
ablations, the physiological-baseline and condition-mean comparisons, the further corpora and the by-products.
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
NAMES = {"cond": "Condition-only (B1)", "report": "Report-only (B2)", "regress": "Report regression (B3)",
         "twohead": "Two-head ensemble (B4)", "mlp_gce": "MLP, GCE (B5)", "mlp_sce": "MLP, SCE (B5)",
         "mlp_forward": "MLP, forward corr.\\ (B5)", "mlp_coteach": "MLP, co-teaching (B5)",
         "filter": "Agreement filter (B6)", "ds": "Dawid--Skene (B7)", "raykar": "Raykar LFC (B8)",
         "condmean": "Condition-mean report (B9)", "itriad": "\\textbf{\\triad}"}
SHORT = {"cond": "B1", "report": "B2", "regress": "B3", "twohead": "B4", "filter": "B6", "ds": "B7", "raykar": "B8",
         "condmean": "B9", "itriad": "\\triad", "mlp_gce": "B5$_\\text{GCE}$", "mlp_sce": "B5$_\\text{SCE}$",
         "mlp_forward": "B5$_\\text{fwd}$", "mlp_coteach": "B5$_\\text{co}$"}
MAIN_METHODS = ["cond", "report", "regress", "twohead", "mlp_gce", "mlp_sce", "mlp_forward", "mlp_coteach", "filter", "ds",
                "raykar", "condmean", "itriad"]
HO_METHODS = ["cond", "report", "twohead", "filter", "ds", "raykar", "condmean", "itriad"]
HELDOUT = {"mphrc": ("q_stai", [("q_nasa", "NASA-TLX"), ("q_arousal", "SAM arousal")]),
           "wesad": ("q_stai6", [("q_panas_na", "PANAS neg.\\ affect"), ("q_arousal", "SAM arousal")]),
           "sensecobot": ("q_nasaA", [("q_nasaB", "NASA-TLX B")]),
           "mphrc_all": ("q_stai", [("q_nasa", "NASA-TLX"), ("q_arousal", "SAM arousal")])}
SOUND = ["mphrc", "wesad", "sensecobot"]
B = 2000
_D = {}


def data(ds, norm="all"):
    if (ds, norm) not in _D:
        _D[(ds, norm)] = load_dataset(ds, norm=norm)
    return _D[(ds, norm)]


def scores(ds, meth, fam="lr", q=None, level="task"):
    q = q or DATASETS[ds]["primary"]
    f = os.path.join(RUNS, ds, q, level, fam, f"{meth}_s0.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    d = data(ds, "rest" if level == "task_rest" else "all")
    assert (z["session"] == d.session).all(), f
    return z["scores"]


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
def table_main(out, fam="lr"):
    """Sound designs: MultiPhysio-HRC day 1 (C, R, rho, A), WESAD (R, rho), SenseCobot (C, R, rho, A)."""
    cols = [("mphrc", "C"), ("mphrc", "R"), ("mphrc", "rho"), ("mphrc", "A"), ("wesad", "R"), ("wesad", "rho"),
            ("sensecobot", "C"), ("sensecobot", "R"), ("sensecobot", "rho"), ("sensecobot", "A")]
    vals = {}
    for m in MAIN_METHODS:
        row = []
        for ds, met in cols:
            d, q = data(ds), DATASETS[ds]["primary"]
            s = scores(ds, m, fam)
            row.append(np.nan if s is None else (rho(d, q, s) if met == "rho" else _auc(labels(d, q, met), s)))
        vals[m] = row
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             "Method & \\multicolumn{4}{c}{\\mphrc day~1} & \\multicolumn{2}{c}{\\wesad} & \\multicolumn{4}{c}{\\sensecobot} \\\\",
             "\\cmidrule(lr){2-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-11}",
             " & \\aucC & \\aucR & $\\rho$ & \\aucA & \\aucR & $\\rho$ & \\aucC & \\aucR & $\\rho$ & \\aucA \\\\", "\\midrule"]
    colv = list(zip(*[vals[m] for m in MAIN_METHODS]))
    cells = {m: [] for m in MAIN_METHODS}
    for j, cv in enumerate(colv):
        for m, c in zip(MAIN_METHODS, bold_best(list(cv))):
            cells[m].append(c)
    for m in MAIN_METHODS:
        if m == "itriad":
            lines.append("\\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells[m]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, f"main_{fam}.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: dict(zip([f"{a}_{b}" for a, b in cols], map(float, v))) for m, v in vals.items()}


def table_failed(out, fam="lr"):
    """MultiPhysio-HRC both days: C, R, rho, A and the two held-out questionnaires."""
    ds = "mphrc_all"
    d, q = data(ds), "q_stai"
    rows = {}
    for m in MAIN_METHODS:
        s = scores(ds, m, fam)
        if s is None:
            continue
        rows[m] = [_auc(labels(d, q, "C"), s), _auc(labels(d, q, "R"), s), rho(d, q, s), _auc(labels(d, q, "A"), s),
                   _auc(d.R["q_nasa"], s), _auc(d.R["q_arousal"], s)]
    ms = list(rows)
    colv = list(zip(*[rows[m] for m in ms]))
    cells = {m: [] for m in ms}
    for cv in colv:
        for m, c in zip(ms, bold_best(list(cv))):
            cells[m].append(c)
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Method & \\aucC & \\aucR & $\\rho$ & \\aucA & NASA-TLX$^{\\dagger}$ & SAM arousal$^{\\dagger}$ \\\\", "\\midrule"]
    for m in ms:
        if m == "itriad":
            lines.append("\\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells[m]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, f"failed_{fam}.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: dict(zip(["C", "R", "rho", "A", "H_nasa", "H_arousal"], map(float, v))) for m, v in rows.items()}


def heldout_values(fams=("lr", "hgb", "rf")):
    out = {}
    for ds, (qt, views) in HELDOUT.items():
        d = data(ds)
        for qe, vname in views:
            for fam in fams:
                out[(ds, qe, fam)] = {m: (_auc(d.R[qe], s) if (s := scores(ds, m, fam, q=qt)) is not None else np.nan)
                                      for m in HO_METHODS}
    return out


def table_heldout(out, H):
    famn = {"lr": "LR", "hgb": "HGB", "rf": "RF"}
    lines = ["\\begin{tabular}{lll" + "r" * len(HO_METHODS) + "}", "\\toprule",
             "Dataset & Held-out view & Model & " + " & ".join(SHORT[m] for m in HO_METHODS) + " \\\\", "\\midrule"]
    stats = {m: dict(best=0, close=0, vals=[], gaps=[]) for m in HO_METHODS}
    last = None
    for (ds, qe, fam), v in H.items():
        vals = [v[m] for m in HO_METHODS]
        best = np.nanmax(vals)
        for m in HO_METHODS:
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
    lines.append("\\multicolumn{3}{l}{Mean AUC over the 21 rows} & " + " & ".join(f3(np.nanmean(stats[m]['vals'])) for m in HO_METHODS) + " \\\\")
    lines.append("\\multicolumn{3}{l}{Mean shortfall from the best} & " + " & ".join(f3(np.nanmean(stats[m]['gaps'])) for m in HO_METHODS) + " \\\\")
    lines.append("\\multicolumn{3}{l}{Rows best / within 0.01} & " + " & ".join(f"{stats[m]['best']}/{stats[m]['close']}" for m in HO_METHODS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "heldout.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    summ = {m: dict(mean=float(np.nanmean(s["vals"])), gap=float(np.nanmean(s["gaps"])), worst_gap=float(np.nanmax(s["gaps"])),
                    best=s["best"], close=s["close"]) for m, s in stats.items()}
    for grp, dss in (("sound", SOUND), ("failed", ["mphrc_all"])):
        for m in HO_METHODS:
            summ[m][f"mean_{grp}"] = float(np.nanmean([v[m] for (ds, _, _), v in H.items() if ds in dss]))
    return summ


def table_heldout_sig(out, fam="lr", base=("cond", "report", "twohead", "ds", "raykar", "condmean")):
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


def table_significance(out, fam="lr", base=("cond", "report", "twohead", "ds", "raykar", "condmean")):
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
                if np.nanstd(y) == 0 or (ds == "wesad" and met != "R"):
                    cells.append("--")
                    continue
                m, diffs = paired(d, y, st, sb, draws)
                lo, hi = ci(diffs, 0.95)
                n_fam = len(base) * (1 if ds == "wesad" else 3)  # Bonferroni family: one setting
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
            lines.append(f"{DSN[r['ds']]} & {axis} & {sgn(r['diff'])} & \\multicolumn{{4}}{{c}}{{$\Delta=0$ in every resample}} \\\\")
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
                v = {m: _auc(labels(d, q, met), s) if (s := scores(ds, m, fam)) is not None else np.nan for m in HO_METHODS}
                cells.append(v)
    obs = {m: [max(c.values()) - c[m] for c in cells] for m in HO_METHODS}
    ho = {m: [max(v.values()) - v[m] for v in H.values()] for m in HO_METHODS}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Method & \\multicolumn{2}{c}{Observable labels (21 cells)} & \\multicolumn{2}{c}{Held-out views (21 cells)} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}", " & mean & max & mean & max \\\\", "\\midrule"]
    for m in HO_METHODS:
        lines.append(f"{NAMES[m]} & {f3(np.nanmean(obs[m]))} & {f3(np.nanmax(obs[m]))} & {f3(np.nanmean(ho[m]))} & {f3(np.nanmax(ho[m]))} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "regret.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: dict(obs_mean=float(np.nanmean(obs[m])), obs_max=float(np.nanmax(obs[m])), ho_mean=float(np.nanmean(ho[m])),
                    ho_max=float(np.nanmax(ho[m]))) for m in HO_METHODS}


ABL = [("itriad", "\\triad"), ("itriad+flat", "$-$ intent tree (one multinomial condition head)"),
       ("itriad+nomarg", "$-$ instrument marginalisation (first-submission detector)"),
       ("itriad+eta0", "$-$ within-condition head ($\\eta=0$)"), ("itriad+eta1", "$-$ report calibration ($\\eta=1$)"),
       ("itriad+cq", "$-$ physiological view in the posterior ($\\tau=0$)"),
       ("itriad+noanchor", "$-$ report-validity constraint (16 sweeps)"), ("itriad+nocf", "$-$ cross-fitting"),
       ("itriad+noc", "$-$ condition view"), ("itriad+noq", "$-$ report view"), ("itriad+noalpha", "$-$ person baselines"),
       ("itriad+a0", "$-$ design prior ($a=0$)"), ("itriad+student", "Student-$t$ report model")]


def table_ablation(out):
    dss = ["mphrc", "sensecobot", "mphrc_all"]
    lines = ["\\begin{tabular}{l" + "cccc" * len(dss) + "}", "\\toprule",
             "Variant & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{DSN[d]}}}" for d in dss) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 4 * k}-{5 + 4 * k}}}" for k in range(len(dss))),
             " & " + " & ".join(["\\aucC & \\aucR & \\aucA & $\\bar{H}$"] * len(dss)) + " \\\\", "\\midrule"]
    res = {}
    for m, label in ABL:
        row = []
        for ds in dss:
            d, q = data(ds), DATASETS[ds]["primary"]
            s = scores(ds, m)
            if s is None:
                row += [np.nan] * 4
                continue
            hv = [_auc(d.R[qe], s) for qe, _ in HELDOUT[ds][1]] if ds != "sensecobot" else [np.nan]  # SenseCobot's held-out view needs NASA-A training
            row += [_auc(labels(d, q, "C"), s), _auc(labels(d, q, "R"), s), _auc(labels(d, q, "A"), s), float(np.mean(hv))]
        res[m] = row
        lines.append(f"{label} & " + " & ".join(f3(v) for v in row) + " \\\\")
        if m == "itriad":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "ablation.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: list(map(float, v)) for m, v in res.items()}


def table_practices(out):
    """R3: physiological baselines (rest-referenced features) and condition-level comparisons (B9)."""
    meths = ["cond", "twohead", "raykar", "condmean", "itriad"]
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
                hv = [_auc(d.R[qe], s) for qe, _ in HELDOUT[ds][1]] if ds != "sensecobot" else [np.nan]  # SenseCobot's held-out view needs NASA-A training
                row += [_auc(labels(d, q, "C"), s), _auc(labels(d, q, "R"), s), float(np.mean(hv))]
            res[f"{ds}|{m}"] = row
            lines.append(f"{DSN[ds] if m == meths[0] else ''} & {SHORT[m]} & " + " & ".join(f3(v) for v in row) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "practices.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {k: list(map(float, v)) for k, v in res.items()}


def table_extra(out):
    meths = ["cond", "report", "regress", "twohead", "filter", "ds", "raykar", "condmean", "itriad"]
    dss = ["swell", "wdd", "case", "cogload"]
    lines = ["\\begin{tabular}{l" + "ccc" * len(dss) + "}", "\\toprule",
             "Method & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSN[d]}}}" for d in dss) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(dss))),
             " & " + " & ".join(["\\aucC & \\aucR & $\\rho$"] * len(dss)) + " \\\\", "\\midrule"]
    vals = {}
    for m in meths:
        row = []
        for ds in dss:
            d, q = data(ds), DATASETS[ds]["primary"]
            s = scores(ds, m)
            row += [np.nan] * 3 if s is None else [_auc(labels(d, q, "C"), s), _auc(labels(d, q, "R"), s), rho(d, q, s)]
        vals[m] = row
    colv = list(zip(*[vals[m] for m in meths]))
    cells = {m: [] for m in meths}
    for cv in colv:
        for m, c in zip(meths, bold_best(list(cv))):
            cells[m].append(c)
    for m in meths:
        if m == "itriad":
            lines.append("\\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells[m]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "extra.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: list(map(float, v)) for m, v in vals.items()}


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


def table_families(out, fam):
    """Appendix tables for the tree families (same layout as the main table, plus the failed design)."""
    cols = [("mphrc", "C"), ("mphrc", "R"), ("mphrc", "A"), ("wesad", "R"), ("sensecobot", "C"), ("sensecobot", "R"),
            ("sensecobot", "A"), ("mphrc_all", "C"), ("mphrc_all", "R"), ("mphrc_all", "A")]
    ms = ["cond", "report", "twohead", "filter", "ds", "raykar", "condmean", "itriad"]
    vals = {}
    for m in ms:
        row = []
        for ds, met in cols:
            d, q = data(ds), DATASETS[ds]["primary"]
            s = scores(ds, m, fam)
            row.append(np.nan if s is None else _auc(labels(d, q, met), s))
        vals[m] = row
    colv = list(zip(*[vals[m] for m in ms]))
    cells = {m: [] for m in ms}
    for cv in colv:
        for m, c in zip(ms, bold_best(list(cv))):
            cells[m].append(c)
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             "Method & \\multicolumn{3}{c}{\\mphrc day~1} & \\wesad & \\multicolumn{3}{c}{\\sensecobot} & \\multicolumn{3}{c}{\\mphrc days~1--2} \\\\",
             "\\cmidrule(lr){2-4} \\cmidrule(lr){5-5} \\cmidrule(lr){6-8} \\cmidrule(lr){9-11}",
             " & \\aucC & \\aucR & \\aucA & \\aucR & \\aucC & \\aucR & \\aucA & \\aucC & \\aucR & \\aucA \\\\", "\\midrule"]
    for m in ms:
        if m == "itriad":
            lines.append("\\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells[m]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, f"main_{fam}.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return {m: list(map(float, v)) for m, v in vals.items()}


def table_temporal(out):
    """Temporal networks on raw 60-s windows (seed 0) next to the logistic regression on window features."""
    archs = [("lr", "Logistic regression, features"), ("resnet", "ResNet-1D, raw signals"), ("crnn", "CNN-BiGRU, raw signals"),
             ("tfm", "CNN-Transformer, raw signals")]
    meths = ["cond", "report", "twohead", "ds", "raykar", "itriad"]
    cols = [("mphrc", "C"), ("mphrc", "R"), ("mphrc", "H"), ("wesad", "R"), ("wesad", "H"), ("sensecobot", "C"), ("sensecobot", "R"),
            ("mphrc_all", "C"), ("mphrc_all", "R"), ("mphrc_all", "H")]
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Model & Target & \\multicolumn{3}{c}{\\mphrc day~1} & \\multicolumn{2}{c}{\\wesad} & \\multicolumn{2}{c}{\\sensecobot} & \\multicolumn{3}{c}{\\mphrc days~1--2} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-12}",
             " & & \\aucC & \\aucR & $\\bar H$ & \\aucR & $\\bar H$ & \\aucC & \\aucR & \\aucC & \\aucR & $\\bar H$ \\\\", "\\midrule"]
    res = {}
    for arch, aname in archs:
        block = {}
        for m in meths:
            row = []
            for ds, met in cols:
                d, q = data(ds), DATASETS[ds]["primary"]
                s = scores(ds, m, arch)
                if s is None:
                    row.append(np.nan)
                elif met == "H":
                    row.append(float(np.mean([_auc(d.R[qe], s) for qe, _ in HELDOUT[ds][1]])))
                else:
                    row.append(_auc(labels(d, q, met), s))
            block[m] = row
        colv = list(zip(*[block[m] for m in meths]))
        cells = {m: [] for m in meths}
        for cv in colv:
            for m, c in zip(meths, bold_best(list(cv))):
                cells[m].append(c)
        for k, m in enumerate(meths):
            lines.append(f"{aname if k == 0 else ''} & {SHORT[m]} & " + " & ".join(cells[m]) + " \\\\")
        lines.append("\\midrule")
        res[arch] = {m: list(map(float, v)) for m, v in block.items()}
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "temporal.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


def table_flip(out):
    """Manipulation-failure stress test: one condition's design intent inverted at a time (seven corpora, LR)."""
    f = os.path.join(ROOT, "results", "intent_flip_rev_lr.json")
    if not os.path.exists(f):
        return None
    F = json.load(open(f))
    meths = ["cond", "twohead", "filter", "ds", "raykar", "condmean", "itriad"]
    dss = [d for d in ["mphrc", "wesad", "sensecobot", "swell", "wdd", "case", "cogload"] if d in F]
    lines = ["\\begin{tabular}{lc" + "c" * len(meths) + "c}", "\\toprule",
             "Corpus & Flips & " + " & ".join(SHORT[m] for m in meths) + " & \\triad $-$ B1 (95\\% CI) \\\\", "\\midrule"]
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
        e = r["cond"]["C0_mean_triad_minus"]
        lines.append(f"{DSN[ds]} & {F[ds]['n_flips']} & " + " & ".join(cells) + f" & {sgn(e['est'])} [{sgn(e['ci'][0])}, {sgn(e['ci'][1])}] \\\\")
        res[ds] = dict(n=F[ds]["n_flips"], loss={m: list(v) for m, v in loss.items()}, triad_minus_B1=e,
                       R_mean={m: r[m]["R_mean"] for m in meths})
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out, "flip.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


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
            ("practices", lambda: table_practices(a.out)), ("extra", lambda: table_extra(a.out)),
            ("main_hgb", lambda: table_families(a.out, "hgb")), ("main_rf", lambda: table_families(a.out, "rf")),
            ("byproducts", lambda: byproducts(a.out)), ("flip", lambda: table_flip(a.out)),
            ("temporal", lambda: table_temporal(a.out))]
    for k, f in jobs:
        if want(k):
            S[k] = f()
            if k == "heldout":
                S["heldout_cells"] = {f"{c[0]}|{c[1]}|{c[2]}": v for c, v in H.items()}
    json.dump(S, open(fn, "w"), indent=1, default=float)
    print(json.dumps({k: S[k] for k in ("heldout", "regret", "noninferiority") if k in S}, indent=1, default=float)[:6000])
