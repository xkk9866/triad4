"""Report-only training under the label definitions of the original MultiPhysio-HRC study (Bussolan et al. 2025).

The benchmark's report-only baseline trains on the participant-median split of the primary questionnaire.  The original
study instead (i) regresses the score min-max normalised within each participant and (ii) classifies low / medium / high
at the participant's mean -/+ half a standard deviation.  Both are run with the same features, classifier families and
LOSO splits (scripts/revision_grid.py --block original --seeds 0 1 2) and compared with the median-split baseline and
TRIAD on MultiPhysio-HRC day 1 and the full protocol: AUC against the design label and the primary report, mean AUC
over the convergent held-out questionnaires (paired participant bootstrap of TRIAD minus each, 2000 resamples), and on
the full protocol the partial correlation with physical demand.

    python scripts/original_labels.py          # results/original_labels.json and paper/tables/original_labels.tex
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

import construct_generalise as G
import revision_tables as T
from triad.evaluation import DATASETS

ROOT = T.ROOT
OUT = os.path.join(ROOT, "results", "original_labels.json")
TAB = os.path.join(ROOT, "paper", "tables", "original_labels.tex")
DS = ["mphrc", "mphrc_all"]
FAMS = [("lr", "Logistic regression"), ("hgb", "Gradient-boosted trees"), ("rf", "Random forest")]
METH = ["report", "report_reg", "report_three", "itriad"]
NAME = {"report": "Report-only, median split (benchmark)", "report_reg": "Report-only, normalised score~\\cite{bussolan2025multiphysio}",
        "report_three": "Report-only, three classes~\\cite{bussolan2025multiphysio}", "itriad": "\\textbf{\\triad}"}
HELD = {ds: [q for q, _ in T.HELDOUT[ds][1]] for ds in DS}
NB = 2000


def design(d):
    y = d.design.astype(float)
    y[y < 0] = np.nan
    return y


def held_mean(d, ds, ss, idx=None):
    return float(np.mean([G.mauc(d.R[q], ss, idx) for q in HELD[ds]]))


def main():
    res = {}
    for ds in DS:
        d = G.data(ds)
        qt = DATASETS[ds]["primary"]
        dr = G.draws(d, NB, seed=0)
        for fam, _ in FAMS:
            S = {m: G.scores(ds, m, qt, fam) for m in METH}
            row = {}
            for m in METH:
                if S[m] is None:
                    continue
                v = dict(C=G.mauc(design(d), S[m]), R=G.mauc(d.R[qt], S[m]), H=held_mean(d, ds, S[m]))
                if ds == "mphrc_all":
                    v["phys"] = G._phys_loading(ds, S[m], d.Qc[qt])
                row[m] = v
            for m in METH[:-1]:
                if m in row and "itriad" in row:
                    diff = [held_mean(d, ds, S["itriad"], ix) - held_mean(d, ds, S[m], ix) for ix in dr]
                    row[m]["H_diff"] = row["itriad"]["H"] - row[m]["H"]
                    row[m]["H_diff_ci"] = G.ci(diff)
            res[f"{ds}|{fam}"] = row
            print(ds, fam, {m: {k: (round(x, 3) if not isinstance(x, list) else [round(y, 3) for y in x])
                                for k, x in v.items()} for m, v in row.items()}, flush=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    table(res)


def table(res):
    f3 = T.f3
    cols = [("mphrc", "C"), ("mphrc", "R"), ("mphrc", "H"), ("mphrc_all", "C"), ("mphrc_all", "R"), ("mphrc_all", "H"),
            ("mphrc_all", "phys")]
    head = {"C": "\\aucC", "R": "\\aucR", "H": "$\\bar H$", "phys": "Phys.$\\downarrow$"}
    L = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         " & \\multicolumn{3}{c}{\\mphrc day~1} & \\multicolumn{4}{c}{\\mphrc days~1--2} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}",
         "Method & " + " & ".join(head[k] for _, k in cols) + " \\\\", "\\midrule"]
    for fam, fname in FAMS:
        L.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{fname}}}}} \\\\")
        rows = {m: [res[f"{ds}|{fam}"].get(m, {}).get(k, np.nan) for ds, k in cols] for m in METH}
        best = []
        for j, (_, k) in enumerate(cols):
            v = np.array([rows[m][j] for m in METH], float)
            best.append(np.nanmin(np.abs(v)) if k == "phys" else np.nanmax(v))
        for m in METH:
            cells = []
            for j, (_, k) in enumerate(cols):
                x = rows[m][j]
                s = "--" if not np.isfinite(x) else (f"{x:+.2f}".replace("-", "$-$") if k == "phys" else f3(x))
                hit = np.isfinite(x) and (abs(abs(x) - best[j]) < 5e-3 if k == "phys" else x >= best[j] - 5e-4)
                cells.append("\\textbf{" + s + "}" if hit else s)
            L.append(NAME[m] + " & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if fam != FAMS[-1][0] else "\\bottomrule")
    L.append("\\end{tabular}")
    open(TAB, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table(json.load(open(OUT)))
    else:
        main()
