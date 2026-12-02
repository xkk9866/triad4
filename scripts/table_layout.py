"""Comparison tables in the layout of the accepted benchmark papers (WESAD, StressID, MultiPhysio-HRC; Confident
Learning, Co-teaching): methods as rows (TRIAD last), datasets x metrics as columns, every cell the method's own value,
best in each column in bold and second best underlined, and a dagger on TRIAD's value when it is significantly
better than the best baseline of that column (participant-level paired bootstrap, 2,000 resamples, two-sided
p < 0.05), the conventions of those papers.  Stochastic learners (random forests, MLPs, temporal networks) enter as the mean AUC over seeds 0-2 in every
resample.

    python scripts/table_layout.py      -> paper/tables/{heldout,flip,validity}.tex and marks for the benchmark tables
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import revision_tables as T
from triad.evaluation import _auc

ROOT = T.ROOT
DAG = "$^{\\dagger}$"
FAMN = {"lr": "Logistic regression", "hgb": "Gradient-boosted trees", "rf": "Random forest",
        "resnet": "ResNet-1D", "crnn": "CNN-BiGRU", "tfm": "CNN-Transformer"}
HCOLS = [("mphrc", "q_nasa"), ("mphrc", "q_arousal"), ("wesad", "q_panas_na"), ("wesad", "q_arousal"),
         ("mphrc_all", "q_nasa"), ("mphrc_all", "q_arousal")]
HN = {"q_nasa": "NASA-TLX", "q_arousal": "SAM arousal", "q_panas_na": "PANAS NA", "q_nasaB": "NASA-TLX B"}


def f3(x):
    return f"{x:.3f}"


def marks_for(y, ss, draws, meths, ref="itriad"):
    """Dagger for TRIAD when it beats the best baseline of the column: paired bootstrap of the seed-mean AUC."""
    base = [m for m in meths if m != ref and not m.startswith("itriad+")]  # published baselines only
    mean = lambda m, idx=None: float(np.mean([_auc(y if idx is None else y[idx], s if idx is None else s[idx]) for s in ss[m]]))
    bb = max(base, key=mean)
    dl = []
    for idx in draws:
        a, b = mean(ref, idx), mean(bb, idx)
        if np.isfinite(a) and np.isfinite(b):
            dl.append(a - b)
    lo, hi = np.quantile(dl, [0.025, 0.975])
    return {ref: DAG if lo > 0 else ""}, dict(best_baseline=bb, lo=float(lo), hi=float(hi), diff=mean(ref) - mean(bb))


def rank_fmt(vals, j, v, higher=True, nd=3, key=None):
    """Bold the best and underline the second best of column j (key: e.g. abs for a loading that should be zero)."""
    key = key or (lambda x: x)
    col = sorted({round(key(x[j]), nd) for x in vals}, reverse=higher)
    r = round(key(v), nd)
    return "b" if r == col[0] else ("u" if len(col) > 1 and r == col[1] else "")


def cell(v, style, mark=""):
    t = f3(v)
    t = "\\textbf{" + t + "}" if style == "b" else ("\\underline{" + t + "}" if style == "u" else t)
    return t + mark


def heldout_table(out_dir, fams=("lr", "hgb", "rf"), meths=None, fname="heldout.tex"):
    meths = meths or (T.HO_METHODS + T.SIMPLE_TRIAD)
    lines = ["\\begin{tabular}{l" + "c" * (len(HCOLS) + 1) + "}", "\\toprule",
             " & \\multicolumn{4}{c}{Sound designs} & \\multicolumn{2}{c}{Design label misses the state} & \\\\",
             "\\cmidrule(lr){2-5} \\cmidrule(lr){6-7}",
             "Method & \\multicolumn{2}{c}{\\mphrc day~1} & \\multicolumn{2}{c}{\\wesad} & "
             "\\multicolumn{2}{c}{\\mphrc days~1--2} & Avg. \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
             " & " + " & ".join(HN[q] for _, q in HCOLS) + " & \\\\", "\\midrule"]
    res = {}
    draws = {ds: T.boot_draws(T.data(ds)) for ds in {d for d, _ in HCOLS}}
    for fam in fams:
        lines.append(f"\\multicolumn{{{len(HCOLS) + 2}}}{{l}}{{\\emph{{{FAMN[fam]}}}}} \\\\")
        V = {m: [] for m in meths}
        M = {m: [] for m in meths}
        R = []
        fm = [m for m in meths if all(T.seed_scores(ds, m, fam, q=T.HELDOUT[ds][0]) is not None for ds, _ in HCOLS)]
        for ds, qe in HCOLS:
            d = T.data(ds)
            qt = T.HELDOUT[ds][0]
            ss = {m: T.seed_scores(ds, m, fam, q=qt) for m in fm}
            y = d.R[qe]
            for m in meths:
                V[m].append(float(np.mean([_auc(y, s) for s in ss[m]])) if m in ss else np.nan)
            mk, st = marks_for(y, ss, draws[ds], fm)
            for m in meths:
                M[m].append(mk.get(m, ""))
            R.append(st)
        for m in meths:
            V[m].append(float(np.mean(V[m])))
            M[m].append("")
        best = [np.nanmax([V[m][j] for m in fm]) for j in range(len(HCOLS) + 1)]
        for m in fm:   # methods without runs for this family are not listed in its block
            lines.append(f"{T.NAMES[m]} & " + " & ".join(cell(V[m][j], rank_fmt([V[x] for x in fm], j, V[m][j]), M[m][j]) for j in range(len(HCOLS) + 1)) + " \\\\")
        lines.append("\\midrule")
        res[fam] = dict(values=V, marks=M, stats=R,
                        best_cols={m: int(sum(V[m][j] >= best[j] - 5e-4 for j in range(len(HCOLS)))) for m in fm})
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out_dir, fname), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


FLIP_DS = ["mphrc", "wesad", "sensecobot", "swell", "wdd", "case", "cogload"]
FLIP_N = {"mphrc": "MP-HRC", "wesad": "WESAD", "sensecobot": "SenseCobot", "swell": "SWELL-KW", "wdd": "Stress-Ex.",
          "case": "CASE", "cogload": "CogLoad"}


def flip_table(out_dir):
    F = json.load(open(os.path.join(ROOT, "results", "intent_flip_rev_lr.json")))
    meths = ["cond", "cl", "simifeat", "raykar", "itriad"]
    dss = [d for d in FLIP_DS if d in F]
    lines = ["\\begin{tabular}{l" + "cc" * len(dss) + "}", "\\toprule",
             "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{FLIP_N[d]}}}" for d in dss) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(dss))),
             " & " + " & ".join(["mean & worst"] * len(dss)) + " \\\\", "\\midrule"]
    V, M = {m: [] for m in meths}, {m: [] for m in meths}
    for ds in dss:
        r = F[ds]["methods"]
        for kind in ("mean", "worst"):
            for m in meths:
                V[m].append(r[m][f"C0_{kind}"])
            bb = max((m for m in meths if m != "itriad"), key=lambda m: r[m][f"C0_{kind}"])
            ci = r[bb][f"C0_{kind}_triad_minus"]["ci"]  # 95% participant bootstrap, TRIAD minus the best baseline
            for m in meths:
                M[m].append(DAG if (m == "itriad" and ci[0] > 0) else "")
    ncol = 2 * len(dss)
    best = [max(V[m][j] for m in meths) for j in range(ncol)]
    for m in meths:
        lines.append(f"{T.NAMES[m]} & " + " & ".join(cell(V[m][j], rank_fmt(list(V.values()), j, V[m][j]), M[m][j]) for j in range(ncol)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(out_dir, "flip.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    clean = {ds: {m: F[ds]["methods"][m]["C0_clean"] for m in meths} for ds in dss}
    return dict(values=V, marks=M, corpora=dss, clean=clean,
                best_mean={m: int(sum(V[m][2 * k] >= best[2 * k] - 5e-4 for k in range(len(dss)))) for m in meths},
                best_worst={m: int(sum(V[m][2 * k + 1] >= best[2 * k + 1] - 5e-4 for k in range(len(dss)))) for m in meths})


def validity_table(out_dir):
    V = json.load(open(os.path.join(ROOT, "results", "discriminant.json")))["mphrc_all"]["fam"]
    panels = [(["lr", "hgb", "rf"], T.PUB + ["itriad"]), (["resnet", "crnn", "tfm"], ["cond", "report", "raykar", "itriad"])]
    lines = []
    res = {}
    for pi, (fams, meths) in enumerate(panels):
        lines += ["\\begin{tabular}{l" + "cc" * len(fams) + "}", "\\toprule",
                  "Method & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{FAMN[f]}}}" for f in fams) + " \\\\",
                  " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(fams))),
                  " & " + " & ".join(["state $\\uparrow$ & phys.\\ $|\\rho|\\downarrow$"] * len(fams)) + " \\\\", "\\midrule"]
        cols = []
        for f in fams:
            cols += [(f, "conv"), (f, "disc")]
        g = lambda f, m, k: V[f][m][k] if m in V.get(f, {}) else np.nan
        best = [np.nanmax([g(f, m, "conv") for m in meths]) if k == "conv" else np.nanmin([g(f, m, "disc") for m in meths]) for f, k in cols]
        tv = {}
        for j, (f, k) in enumerate(cols):  # dagger: TRIAD better than the best baseline of the column
            base = [m for m in meths if m != "itriad" and m in V[f]]
            if k != "conv":  # the physical-demand loading should be zero: ranked by its magnitude, no test
                tv[j] = ""
                continue
            bb = max(base, key=lambda m: V[f][m]["conv"])
            lo, hi = V[f][bb]["conv_diff_ci"]
            tv[j] = DAG if lo > 0 else ""
        allv = [[g(f, m, k) for f, k in cols] for m in meths if all(m in V[f] for f, _ in cols)]
        for m in meths:
            cells = []
            for j, (f, k) in enumerate(cols):
                v = g(f, m, k)
                if not np.isfinite(v):
                    cells.append("--")
                    continue
                st = rank_fmt([r for r in ([g(ff, x, kk) for ff, kk in cols] for x in meths) if np.isfinite(r[j])], j, v,
                              higher=(k == "conv"), nd=2, key=None if k == "conv" else abs)
                t = f"{v:+.2f}".replace("-", "$-$")
                t = "\\textbf{" + t + "}" if st == "b" else ("\\underline{" + t + "}" if st == "u" else t)
                cells.append(t + (tv[j] if m == "itriad" else ""))
            lines.append(f"{T.NAMES[m]} & " + " & ".join(cells) + " \\\\")
            res.setdefault(m, {}).update({f"{f}_{k}": g(f, m, k) for f, k in cols})
        lines += ["\\bottomrule", "\\end{tabular}"]
        if pi == 0:
            lines.append("\\\\[4pt]")
    # the two panels are stacked inside one outer tabular, so that the vertical gap is legal inside an adjustbox
    lines = ["\\begin{tabular}{@{}c@{}}"] + lines + ["\\end{tabular}"]
    open(os.path.join(out_dir, "validity.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


if __name__ == "__main__":
    out = os.path.join(ROOT, "paper", "tables")
    fn = os.path.join(ROOT, "results", "table_layout.json")
    S = json.load(open(fn)) if os.path.exists(fn) else {}
    parts = sys.argv[1:] or ["heldout", "flip", "validity"]
    for p in parts:
        if p == "heldout":
            S["heldout"] = heldout_table(out)
        elif p == "flip":
            S["flip"] = flip_table(out)
        elif p == "validity":
            S["validity"] = validity_table(out)
        json.dump(S, open(fn, "w"), indent=1, default=float)
        print(p, "done", flush=True)
