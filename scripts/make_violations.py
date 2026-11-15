"""Figure and tables for the violated-assumption sensitivity analysis.

Reads results/sensitivity_violations.json (data replicate 0) and results/sensitivity_violations_s<r>.json (data
replicates r = 1..4; each replicate redraws the latent state, conditions, baselines and noise, with common random
numbers across violation levels within a replicate).  Reports mean and standard deviation over replicates.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
files = [os.path.join(ROOT, "results", "sensitivity_violations.json")] + sorted(glob.glob(os.path.join(ROOT, "results", "sensitivity_violations_s*.json")))
REPS = []
for f in files:
    rows = json.load(open(f))
    if rows:
        REPS.append(rows)
NREP = len(REPS)
KINDS = [("demand", "(a) Condition $\\to$ report\n(demand characteristic)", "$\\lambda$ (report shift, units of $\\beta$)"),
         ("corr", "(b) Correlated report and\nphysiological error", "$\\rho$ (shared physiological error)"),
         ("xconf", "(c) Condition $\\to$ physiology\n(task-specific response)", "$\\omega$ (shift of the failed stressor, SD)"),
         ("heldcorr", "(d) Held-out questionnaire shares\nthe physiological error", "$\\rho$ (shared by both questionnaires)")]
METH = [("cond", "Condition-only (B1)", "#888888", "--"), ("report", "Report-only (B2)", "#3A9E6F", ":"),
        ("twohead", "Two-head (B4)", "#E8873A", "-."), ("raykar", "Raykar (B8)", "#3A72C4", "--"),
        ("triad_cq", "TRIAD $\\tau{=}0$", "#B79BE0", "-"), ("triad", "TRIAD", "#6A3DB0", "-")]


def get1(rows, kind, lev, eR, m, key="auc_S"):
    for r in rows:
        if r["kind"] == kind and abs(r["level"] - lev) < 1e-9 and abs(r["eps_R"] - eR) < 1e-9 and r["method"] == m:
            v = r.get(key)
            if isinstance(v, dict):
                return v
            return np.nan if v is None else float(v)
    return np.nan


def vals(kind, lev, eR, m, key="auc_S"):
    return np.array([get1(R, kind, lev, eR, m, key) for R in REPS], dtype=float)


def levels(kind):
    return sorted({r["level"] for r in REPS[0] if r["kind"] == kind})


def ms(v):
    v = v[np.isfinite(v)]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0)


plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.4))
for ax, (k, title, xl) in zip(axs, KINDS):
    L = levels(k)
    key = "auc_V" if k == "heldcorr" else "auc_S"
    for m, lab, c, ls in METH:
        mu = np.array([ms(vals(k, l, 0.2, m, key))[0] for l in L])
        sd = np.array([ms(vals(k, l, 0.2, m, key))[1] for l in L])
        ax.plot(L, mu, ls=ls, color=c, marker="o", ms=3.5, lw=2.0 if m == "triad" else 1.2, label=lab)
        ax.fill_between(L, mu - sd, mu + sd, color=c, alpha=0.10, lw=0)
    if k == "heldcorr":
        for m, lab, c, ls in METH:
            if m in ("report", "triad"):
                ax.plot(L, [ms(vals(k, l, 0.2, m, "auc_S"))[0] for l in L], color=c, lw=0.8, alpha=0.6, ls=(0, (1, 2)))
        ax.set_ylabel("AUC against held-out $V$ (lines)\nAUC against $S$ (dotted, B2 and TRIAD)", fontsize=7.5)
    else:
        ax.set_ylabel("deployed detector, AUC against $S$", fontsize=7.5)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xl)
    ax.grid(alpha=0.25)
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
fig.savefig(os.path.join(ROOT, "paper", "figures", "fig_violations.pdf"))
fig.savefig(os.path.join(ROOT, "paper", "figures", "fig_violations.png"), dpi=200)

# main table: mean (sd) over replicates
SHORT = {"cond": "B1", "report": "B2", "twohead": "B4", "raykar": "B8", "triad_cq": "T$_{\\tau=0}$", "triad": "TRIAD"}
NAME = {"demand": "Demand $\\lambda$", "corr": "Corr.\\ error $\\rho$", "xconf": "Phys.\\ confound $\\omega$"}
fmt = lambda v: "%.3f\\,{\\tiny(%.3f)}" % ms(v) if NREP > 1 else "%.3f" % ms(v)[0]
out = ["\\begin{tabular}{llc" + "c" * 6 + "cc c}", "\\toprule",
       "$\\varepsilon_R$ & Violation & Level & " + " & ".join(SHORT[m] for m, *_ in METH) + " & post.\\ B8 & post.\\ TRIAD & $\\hat\\pi_{\\text{fail}}$ \\\\", "\\midrule"]
summary = {}
for eR in (0.2, 0.35):
    first = True
    for k in ("demand", "corr", "xconf"):
        for j, l in enumerate(levels(k)):
            V = [vals(k, l, eR, m) for m, *_ in METH]
            means = [ms(v)[0] for v in V]
            best = np.nanmax(means)
            cells = [("\\textbf{%s}" % fmt(v)) if abs(mu - best) < 5e-4 else fmt(v) for v, mu in zip(V, means)]
            pf = [get1(R, k, l, eR, "triad", "pi_hat") for R in REPS]
            pt = [get1(R, k, l, eR, "triad", "pi_true") for R in REPS]
            pfh = np.mean([p["stressFail"] for p in pf if isinstance(p, dict)])
            pft = np.mean([p["stressFail"] for p in pt if isinstance(p, dict)])
            out.append(f"{'%.2f' % eR if first else ''} & {NAME[k] if j == 0 else ''} & {l:.2f} & " + " & ".join(cells)
                       + f" & {ms(vals(k, l, eR, 'raykar', 'auc_post'))[0]:.3f} & {ms(vals(k, l, eR, 'triad', 'auc_post'))[0]:.3f} & {pfh:.2f} ({pft:.2f}) \\\\")
            first = False
            summary[f"{eR}/{k}/{l}"] = {m: ms(v) for (m, *_), v in zip(METH, V)}
            summary[f"{eR}/{k}/{l}"]["post_triad"] = ms(vals(k, l, eR, "triad", "auc_post"))
            summary[f"{eR}/{k}/{l}"]["post_raykar"] = ms(vals(k, l, eR, "raykar", "auc_post"))
            summary[f"{eR}/{k}/{l}"]["pi_fail"] = (float(pfh), float(pft))
            # how often TRIAD is the best detector across replicates
            rowsets = [[get1(R, k, l, eR, m) for m, *_ in METH] for R in REPS]
            rowsets = [r for r in rowsets if np.all(np.isfinite(r))]
            wins = np.mean([int(np.argmax(r) == len(METH) - 1) for r in rowsets]) if rowsets else np.nan
            summary[f"{eR}/{k}/{l}"]["triad_best_frac"] = float(wins)
        out.append("\\addlinespace[2pt]")
    if eR == 0.2:
        out.append("\\midrule")
out[-1] = "\\bottomrule"
out.append("\\end{tabular}")
open(os.path.join(ROOT, "paper", "tables", "violations.tex"), "w").write("\n".join(out) + "\n")

# held-out fidelity: per replicate Kendall tau between the orderings by V and by S, and agreement on the best method
H = ["\\begin{tabular}{cc" + "c" * 6 + "cc}", "\\toprule",
     "$\\varepsilon_R$ & $\\rho$ & " + " & ".join(SHORT[m] for m, *_ in METH) + " & Kendall $\\tau$ & same best \\\\", "\\midrule"]
for eR in (0.2, 0.35):
    for j, l in enumerate(levels("heldcorr")):
        cells = []
        for m, *_ in METH:
            cells.append("%.3f/%.3f" % (ms(vals("heldcorr", l, eR, m, "auc_V"))[0], ms(vals("heldcorr", l, eR, m))[0]))
        taus, same = [], []
        for R in REPS:
            S = [get1(R, "heldcorr", l, eR, m) for m, *_ in METH]
            V = [get1(R, "heldcorr", l, eR, m, "auc_V") for m, *_ in METH]
            taus.append(kendalltau(S, V).correlation)
            same.append(int(np.argmax(S) == np.argmax(V)))
        t = ms(np.array(taus))
        summary[f"held/{eR}/{l}"] = dict(tau=t, same=float(np.mean(same)))
        H.append(f"{'%.2f' % eR if j == 0 else ''} & {l:.2f} & " + " & ".join(cells) + f" & {t[0]:.2f} ({t[1]:.2f}) & {sum(same)}/{len(same)} \\\\")
    if eR == 0.2:
        H.append("\\midrule")
H += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(ROOT, "paper", "tables", "violations_heldout.tex"), "w").write("\n".join(H) + "\n")

# agreement-subset bias: Kendall tau between orderings by AUC_agree and by AUC_S, per replicate
for k in ("demand", "corr", "xconf"):
    for l in levels(k):
        taus = []
        for R in REPS:
            a = [get1(R, k, l, 0.2, m, "auc_agree") for m, *_ in METH]
            s = [get1(R, k, l, 0.2, m) for m, *_ in METH]
            taus.append(kendalltau(a, s).correlation)
        summary[f"agree/{k}/{l}"] = ms(np.array(taus))
        b1a, b1s = ms(vals(k, l, 0.2, "cond", "auc_agree"))[0], ms(vals(k, l, 0.2, "cond"))[0]
        print(f"{k:7s} {l:4.2f} agree-vs-S tau={ms(np.array(taus))[0]:+.2f}({ms(np.array(taus))[1]:.2f})  B1 agree={b1a:.3f} S={b1s:.3f}")
json.dump(summary, open(os.path.join(ROOT, "results", "sensitivity_summary.json"), "w"), indent=1)
print("replicates:", NREP)
for key, v in summary.items():
    if key.startswith("0.2/") or key.startswith("0.35/"):
        sel = ("cond", "report", "raykar", "triad_cq", "triad", "post_triad")
        print(key, {m: f"{v[m][0]:.3f}+-{v[m][1]:.3f}" for m in sel}, "best", v["triad_best_frac"])
    elif key.startswith("held"):
        print(key, v)
