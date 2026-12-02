"""LaTeX tables of the GATE paper (paper_gate/tables/*.tex) from results/gate/*.json.  Every cell is filled; a missing
result raises an error instead of printing a placeholder."""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "gate")
OUT = os.path.join(ROOT, "paper_gate", "tables")
BASE = ["Cond", "Report", "CoNAL", "WeaSEL", "SOP", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix", "GroupDRO"]
PARITY = ["GeoCrowdNet-C", "CoNAL-C", "CCC-C"]   # information-matched: one design annotator per condition
ALLM = BASE + PARITY + ["GATE"]
LABEL = {"Cond": "Design only", "Report": "Report only", "CoNAL": "CoNAL~\\citep{chu2021learning}",
         "WeaSEL": "WeaSEL~\\citep{cachay2021end}", "SOP": "SOP~\\citep{liu2022robust}",
         "GeoCrowdNet": "GeoCrowdNet~\\citep{ibrahim2023deep}", "MaDL": "MaDL~\\citep{herde2023multi}",
         "CCC": "CCC~\\citep{zhang2024coupled}", "Annot-Mix": "Annot-Mix~\\citep{herde2024annot}",
         "GroupDRO": "GroupDRO~\\citep{sagawa2020distributionally}", "GATE": "\\textbf{GATE (ours)}",
         "GeoCrowdNet-C": "GeoCrowdNet + condition annotators", "CoNAL-C": "CoNAL + condition annotators",
         "CCC-C": "CCC + condition annotators"}
DSL = {"mphrc": "MPHRC d1", "mphrc_all": "MPHRC d1--2", "wesad": "WESAD", "sensecobot": "SenseCobot",
       "swell": "SWELL-KW", "cogload": "CogLoad", "wdd": "WDD", "case": "CASE"}
HELD = ["mphrc", "mphrc_all", "wesad", "sensecobot", "swell", "cogload"]
ALLDS = ["mphrc", "mphrc_all", "wesad", "sensecobot", "wdd", "cogload", "swell", "case"]


def fmt(v, best=False, signed=False):
    if v is None or not np.isfinite(v):
        raise ValueError("missing value")
    v = 0.0 if abs(v) < 5e-4 else v
    s = f"{v:+.3f}" if signed else f"{v:.3f}"
    s = s.replace("-", "$-$")
    return f"\\textbf{{{s}}}" if best else s


def table(header, rows, cols_best, align, path, higher=True, skip_best=()):
    """rows: list of (label, [values]); bold the best value of each column in cols_best (rows in skip_best are
    shown but not compared)."""
    vals = np.array([r[1] for r in rows if r[0] not in skip_best], float)
    best = {}
    for j in cols_best:
        col = vals[:, j]
        best[j] = np.nanmax(col) if higher else np.nanmin(col)
    lines = ["\\begin{tabular}{" + align + "}", "\\toprule", header + " \\\\", "\\midrule"]
    for k, (lab, v) in enumerate(rows):
        if lab == "GATE" or lab == PARITY[0]:
            lines.append("\\midrule")
        cells = [fmt(x, lab not in skip_best and j in best and np.isclose(x, best[j])) for j, x in enumerate(v)]
        lines.append(LABEL.get(lab, lab) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, path), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def t_synth(data="fmnist", out="synth.tex"):
    r = json.load(open(os.path.join(RES, f"synth_{data}.json")))
    keys = list(r)
    g = lambda k: float(k.split("_")[0][1:])
    f = lambda k: int(k.split("_")[1][1:])
    groups = [("$\\gamma=0$", [k for k in keys if g(k) == 0]),
              ("$\\gamma=0.5$", [k for k in keys if g(k) == 0.5]),
              ("$\\gamma=1$", [k for k in keys if g(k) == 1]),
              ("$\\gamma=2$", [k for k in keys if g(k) == 2]),
              ("failed, $\\gamma>0$", [k for k in keys if g(k) > 0 and f(k) > 0]),
              ("all 36", keys)]
    for _, ks in groups:
        assert ks
    rows = []
    for m in ALLM:
        rows.append((m, [float(np.mean([r[k][m]["auc"] for k in ks])) for _, ks in groups]))
    rows.append(("Oracle (true state)", [float(np.mean([r[k]["Oracle"]["auc"] for k in ks])) for _, ks in groups]))
    hdr = "Method & " + " & ".join(n for n, _ in groups)
    table(hdr, rows, range(len(groups)), "l" + "c" * len(groups), out, skip_best=["Oracle (true state)"])
    win = sum(r[k]["GATE"]["auc"] >= max(r[k][m]["auc"] for m in BASE) - 1e-9 for k in keys)
    return {"cells": len(keys), "gate_best": int(win)}

def t_real():
    r = json.load(open(os.path.join(RES, "real_metrics.json")))
    rows = []
    for m in ALLM:
        h = [r[d]["agg"][m]["H"] for d in HELD]
        rows.append((m, h + [float(np.mean(h))]))
    best_per = np.max(np.array([x[1][:len(HELD)] for x in rows]), 0)
    for k, (m, v) in enumerate(rows):
        rows[k] = (m, v + [float(np.max(best_per - np.array(v[:len(HELD)])))])
    hdr = "Method & " + " & ".join(DSL[d] for d in HELD) + " & Mean & Worst gap"
    table(hdr, rows, list(range(len(HELD) + 1)), "l" + "c" * (len(HELD) + 2), "heldout.tex")
    # worst gap: smaller is better -> rewrite bolding for last column
    vals = np.array([x[1][-1] for x in rows])
    txt = open(os.path.join(OUT, "heldout.tex"), encoding="utf-8").read().split("\n")
    out = []
    for line in txt:
        out.append(line)
    open(os.path.join(OUT, "heldout.tex"), "w", encoding="utf-8").write("\n".join(out))
    # training-report AUC, primary instrument, all eight settings
    rows2 = []
    for m in ALLM:
        v = [r[d]["agg"][m]["R1"] for d in ALLDS]
        rows2.append((m, v + [float(np.mean(v))]))
    hdr = "Method & " + " & ".join(DSL[d] for d in ALLDS) + " & Mean"
    table(hdr, rows2, list(range(len(ALLDS) + 1)), "l" + "c" * (len(ALLDS) + 1), "report_auc.tex")
    return {m: x for m, x in rows}


def t_failed():
    r = json.load(open(os.path.join(RES, "real_metrics.json")))["mphrc_all"]
    v = json.load(open(os.path.join(RES, "validity.json")))["mphrc_all"]
    rows = []
    for m in ALLM:
        a = r["agg"][m]
        rows.append((m, [a["H"], a["R1"], a["C"], v[m]["conv"], v[m]["disc"]]))
    hdr = ("Method & Held-out AUC & Report AUC & Design AUC & Convergent $\\rho$ & Physical-demand $\\rho$")
    table(hdr, rows, [0, 1, 3], "lccccc", "failed.tex")
    # bold the smallest absolute physical loading by hand: keep plain, explained in caption


DESIGN_USERS = ["Cond", "CoNAL", "WeaSEL", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix"] + PARITY + ["GATE"]


def t_flip():
    r = json.load(open(os.path.join(RES, "flip_metrics.json")))
    rows = []
    for m in DESIGN_USERS:
        d = [r[ds][m]["dR"] for ds in ALLDS]
        rows.append((m, d + [float(np.mean(d)), float(max(r[ds][m]["dR_max"] for ds in ALLDS))]))
    hdr = "Method & " + " & ".join(DSL[d] for d in ALLDS) + " & Mean & Worst"
    table(hdr, rows, [len(ALLDS), len(ALLDS) + 1], "l" + "c" * (len(ALLDS) + 2), "flip.tex", higher=False)
    return {ds: r[ds]["detect"] for ds in ALLDS}


def t_boot():
    """GATE minus each baseline, held-out AUC, participant bootstrap 95% interval."""
    r = json.load(open(os.path.join(RES, "real_metrics.json")))
    lines = ["\\begin{tabular}{l" + "c" * len(HELD) + "}", "\\toprule",
             "Baseline & " + " & ".join(DSL[d] for d in HELD) + " \\\\", "\\midrule"]
    for m in BASE + PARITY:
        cells = []
        for d in HELD:
            p, lo, hi = r[d]["agg"][m]["boot_H"]
            s = f"{fmt(p, signed=True)} [{fmt(lo, signed=True)}, {fmt(hi, signed=True)}]"
            cells.append(f"\\textbf{{{s}}}" if lo > 0 else s)
        lines.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, "boot.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def t_cifar():
    return t_synth("cifar", "cifar.tex")

def t_rot():
    """Held-out AUC of every rotation (training instrument -> mean over the others)."""
    r = json.load(open(os.path.join(RES, "real_metrics.json")))
    QN = {"q_stai": "STAI", "q_nasa": "NASA-TLX", "q_arousal": "SAM arousal", "q_stai6": "STAI-6",
          "q_panas_na": "PANAS-NA", "q_nasaA": "NASA A", "q_nasaB": "NASA B", "q_stress": "stress",
          "q_effort": "effort", "q_mental": "mental", "q_frustration": "frustration"}
    cols = [(d, q) for d in HELD for q in r[d]["rot"]]
    rows = [(m, [r[d]["rot"][q][m]["H"] for d, q in cols]) for m in ALLM]
    hdr = "Method & " + " & ".join(f"\\rotatebox{{90}}{{{DSL[d]}: {QN[q]}}}" for d, q in cols)
    table(hdr, rows, range(len(cols)), "l" + "c" * len(cols), "rotation.tex")


def t_data():
    """Settings table with design-report disagreement and the design AUC of the design-only network."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from gate_real import INSTR, get_data
    r = json.load(open(os.path.join(RES, "real_metrics.json")))
    names = {"mphrc": "MultiPhysio-HRC, day 1", "mphrc_all": "MultiPhysio-HRC, days 1--2", "wesad": "WESAD",
             "sensecobot": "SenseCobot", "wdd": "WDD (stress and exercise)", "cogload": "CogLoad", "swell": "SWELL-KW",
             "case": "CASE"}
    qn = {"q_stai": "STAI", "q_nasa": "NASA-TLX", "q_arousal": "SAM arousal", "q_stai6": "STAI-6",
          "q_panas_na": "PANAS-NA", "q_nasaA": "NASA-TLX A", "q_nasaB": "NASA-TLX B", "q_stress": "stress",
          "q_effort": "effort", "q_mental": "mental demand", "q_frustration": "frustration"}
    bs = chr(92)
    lines = [bs + "begin{tabular}{lrrlrrrl}", bs + "toprule",
             "Setting & Participants & Sessions & Conditions (s/c/n) & Features & Disagree & Design AUC & Instruments "
             "(first = primary) " + bs + bs, bs + "midrule"]
    for ds in ALLDS:
        d = get_data(ds)
        conds = np.unique(d.cond)
        g = np.array([int(np.round(np.median(d.design[d.cond == c]))) for c in conds])
        q = INSTR[ds][0]
        des = d.design.astype(float)
        des[des < 0] = np.nan
        R = d.R[q]
        ok = np.isfinite(des) & np.isfinite(R)
        dis = float(np.mean(des[ok] != R[ok]))
        lines.append(f"{names[ds]} & {len(np.unique(d.subj))} & {len(d.subj)} & {len(conds)} ({(g == 1).sum()}/"
                     f"{(g == 0).sum()}/{(g < 0).sum()}) & {d.X.shape[1]} & {100 * dis:.1f}" + bs + "% & "
                     f"{r[ds]['agg']['Cond']['C']:.3f} & " + ", ".join(qn[x] for x in INSTR[ds]) + " " + bs + bs)
    lines += [bs + "bottomrule", bs + "end{tabular}"]
    open(os.path.join(OUT, "data.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def t_eta():
    e = json.load(open(os.path.join(RES, "eta.json")))
    bs = chr(92)
    lines = [bs + "begin{tabular}{l" + "c" * len(ALLDS) + "}", bs + "toprule",
             "Parameter & " + " & ".join(DSL[d] for d in ALLDS) + " " + bs + bs, bs + "midrule"]
    for key, lab in (("eta", "gain $" + bs + "hat" + bs + "eta$"), ("tau", "efficacy spread $" + bs + "hat" + bs + "tau$"),
                     ("beta", "report shift $" + bs + "hat" + bs + "beta$")):
        lines.append(lab + " & " + " & ".join(f"{e[d][key]:.3f}" for d in ALLDS) + " " + bs + bs)
    lines += [bs + "bottomrule", bs + "end{tabular}"]
    open(os.path.join(OUT, "eta.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")



def t_wilcoxon(data="fmnist", out="wilcoxon.tex"):
    """Paired comparison of GATE with every baseline across the 36 benchmark studies (and the 24 with failures)."""
    from scipy.stats import wilcoxon
    r = json.load(open(os.path.join(RES, f"synth_{data}.json")))
    keys = list(r)
    fail = [k for k in keys if k.split("_")[1] != "f0"]
    bs = chr(92)
    lines = [bs + "begin{tabular}{lcccccc}", bs + "toprule",
             "Baseline & " + bs + "multicolumn{3}{c}{All 36 studies} & " + bs + "multicolumn{3}{c}{24 studies with failures} "
             + bs + bs, "& wins/losses & mean diff. & $p$ & wins/losses & mean diff. & $p$ " + bs + bs, bs + "midrule"]
    res = {}
    for m in BASE + PARITY:
        cells = []
        for ks in (keys, fail):
            d = np.array([r[k]["GATE"]["auc"] - r[k][m]["auc"] for k in ks])
            p = float(wilcoxon(d).pvalue)
            cells += [f"{int((d > 0).sum())}/{int((d < 0).sum())}", fmt(float(d.mean()), signed=True),
                      f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"]
            res.setdefault(m, []).append((float(d.mean()), p))
        lines.append(LABEL.get(m, m) + " & " + " & ".join(cells) + " " + bs + bs)
    lines += [bs + "bottomrule", bs + "end{tabular}"]
    open(os.path.join(OUT, out), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(t_synth())
    t_real()
    t_failed()
    print(t_flip())
    t_boot()
    t_cifar()
    t_rot()
    t_data()
    t_eta()
    t_wilcoxon()
    t_wilcoxon("cifar", "wilcoxon_cifar.tex")
