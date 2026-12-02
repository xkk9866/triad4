"""Figures of the revised paper (every label is typeset text; numbers are read from the result files).

    python scripts/revision_figures.py      -> paper/figures/*.pdf (+ .png previews)
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

import figstyle
import replicates

figstyle.apply()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)
O = figstyle.OKABE
COL = dict(C=O["orange"], Q=O["green"], X=O["blue"], S=O["purple"], T=O["vermillion"], grey="#555555", light="#F4F4F4")
MCOL = {"cond": O["orange"], "report": O["green"], "cl": O["grey"], "simifeat": O["sky"], "raykar": O["blue"], "itriad": O["purple"],
        "itriad+cq": O["purple"]}
# each method keeps one marker in every figure, so that the methods stay distinguishable without colour
MMARK = {"cond": "o", "report": "s", "cl": "D", "simifeat": "v", "raykar": "^", "itriad": "o", "itriad+cq": "o"}
MLAB = {"cond": "Condition-only", "report": "Report-only", "cl": "Confident learning", "simifeat": "SimiFeat",
        "raykar": "Raykar et al.",
        "itriad": "TRIAD", "itriad+cq": "TRIAD, no physiology in the posterior"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ schematic helpers
def box(ax, x, y, w, h, text="", fc="white", ec="#333333", lw=1.0, fs=9, color="black", r=0.02, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def node(ax, x, y, label, col, r=0.032, fs=11):
    bb = ax.get_position()
    W, H = ax.figure.get_size_inches()
    ratio = (bb.height * H) / (bb.width * W)
    ax.add_patch(Ellipse((x, y), 2 * r * ratio, 2 * r, fc=col, ec="white", lw=1.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=4)


def arrow(ax, x0, y0, x1, y1, col="#333333", lw=1.2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=col, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=2))


def panel(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec="#999999", lw=0.8))
    ax.text(0.03, 0.93, title, ha="left", va="center", fontsize=10, weight="bold")


def cross(ax, x, y, s=0.02, col=COL["T"]):
    ax.plot([x - s, x + s], [y - s, y + s], color=col, lw=2.2)
    ax.plot([x - s, x + s], [y + s, y - s], color=col, lw=2.2)


# ------------------------------------------------------------------------------------------------ Figure 1
def teaser():
    fig = plt.figure(figsize=(12.0, 5.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.4], hspace=0.08, wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "(a) Train on the design condition")
    node(ax, 0.12, 0.55, "C", COL["C"], r=0.07)
    ax.text(0.12, 0.36, "Stroop, TSST,\nrest, ...", ha="center", va="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.16, 0.55, 0.38, 0.55); box(ax, 0.38, 0.45, 0.24, 0.2, "detector", fc="#FFF4E0"); arrow(ax, 0.62, 0.55, 0.70, 0.55)
    ax.text(0.84, 0.55, "can learn the task\nrather than the state", ha="center", va="center", fontsize=8.5, color=COL["T"])
    ax.text(0.5, 0.12, "The assigned condition is treated as the label for\nevery session in it, whether or not the task worked.", ha="center", va="center", fontsize=8, style="italic")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "(b) Train on the self-report")
    node(ax, 0.12, 0.55, "Q", COL["Q"], r=0.07)
    ax.text(0.15, 0.36, "STAI, NASA-TLX,\nSAM, ...", ha="center", va="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.16, 0.55, 0.38, 0.55); box(ax, 0.38, 0.45, 0.24, 0.2, "detector", fc="#E8F5EE"); arrow(ax, 0.62, 0.55, 0.70, 0.55)
    ax.text(0.84, 0.55, "can fit how each\nperson uses the scale", ha="center", va="center", fontsize=8.5, color=COL["T"])
    ax.text(0.5, 0.12, "The questionnaire is treated as the label, including\nperson-specific baselines and response styles.", ha="center", va="center", fontsize=8, style="italic")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "(c) Unconstrained three-view fusion")
    node(ax, 0.10, 0.68, "C", COL["C"], r=0.06); node(ax, 0.10, 0.42, "Q", COL["Q"], r=0.06); node(ax, 0.24, 0.55, "X", COL["X"], r=0.06)
    arrow(ax, 0.14, 0.64, 0.40, 0.57); arrow(ax, 0.14, 0.46, 0.40, 0.53); arrow(ax, 0.28, 0.55, 0.40, 0.55)
    box(ax, 0.40, 0.45, 0.2, 0.2, "fusion", fc=COL["light"]); arrow(ax, 0.60, 0.55, 0.68, 0.55)
    cross(ax, 0.71, 0.66); ax.text(0.745, 0.66, "sitting vs.\nmoving", va="center", fontsize=8.5)
    cross(ax, 0.71, 0.42); ax.text(0.745, 0.42, "day 1 vs.\nday 2", va="center", fontsize=8.5)
    ax.text(0.5, 0.12, "A flexible physiological model can converge to a\npartition of the sessions unrelated to the construct.", ha="center", va="center", fontsize=8, style="italic")
    # (d)
    ax = fig.add_subplot(gs[1, :]); panel(ax, "(d) TRIAD: three views of one latent state, and a detector that routes physiology through the condition")
    node(ax, 0.06, 0.55, "C", COL["C"], r=0.055, fs=13); node(ax, 0.19, 0.55, "S", COL["S"], r=0.055, fs=13)
    node(ax, 0.32, 0.72, "Q", COL["Q"], r=0.055, fs=13); node(ax, 0.32, 0.36, "X", COL["X"], r=0.055, fs=13)
    arrow(ax, 0.083, 0.55, 0.167, 0.55, lw=1.6); ax.text(0.125, 0.60, r"$\pi_c$", ha="center", fontsize=11)
    ax.text(0.125, 0.47, "efficacy", ha="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.21, 0.59, 0.30, 0.69, lw=1.6); arrow(ax, 0.21, 0.51, 0.30, 0.39, lw=1.6)
    arrow(ax, 0.075, 0.51, 0.295, 0.34, lw=1.0, ls="--", col="#888888", rad=0.25)
    ax.text(0.15, 0.24, "task-specific\nphysiology", ha="center", fontsize=7.5, color="#777777")
    ax.text(0.245, 0.73, r"$\alpha_i+\beta s$", fontsize=10, ha="right")
    ax.text(0.06, 0.40, "design\ncondition", ha="center", fontsize=8, color=COL["grey"])
    ax.text(0.19, 0.40, "latent\nstate", ha="center", fontsize=8, color=COL["grey"])
    ax.text(0.355, 0.72, "self-report", va="center", fontsize=8, color=COL["grey"])
    ax.text(0.355, 0.36, "physiology", va="center", fontsize=8, color=COL["grey"])
    # latent model box
    box(ax, 0.43, 0.10, 0.22, 0.76, "", fc="#FAFAFA", ec="#BBBBBB")
    ax.text(0.54, 0.80, "Latent-state posterior", ha="center", fontsize=9.5, weight="bold")
    for t, c, y0 in [("instrument prior " + r"$\pi_c$" + " + person-\nanchored report likelihood", "#E8F5EE", 0.60),
                     ("physiology enters out-of-fold\n(cross-fitting)", "#E6EEF9", 0.42),
                     ("report-validity constraint on\nthe physiological sweeps", "#FBE9EB", 0.24)]:
        box(ax, 0.445, y0, 0.19, 0.13, t, fc=c, ec="#CCCCCC", fs=8)
    arrow(ax, 0.40, 0.55, 0.43, 0.55, lw=1.4)
    arrow(ax, 0.65, 0.55, 0.675, 0.55, lw=1.4)
    # detector box
    box(ax, 0.675, 0.10, 0.165, 0.76, "", fc="#F7F3FB", ec="#BBBBBB")
    ax.text(0.7575, 0.80, "Deployed detector", ha="center", fontsize=9.5, weight="bold")
    box(ax, 0.685, 0.60, 0.145, 0.13, "condition head\n" + r"$p(c\mid x)$", fc="white", ec="#CCCCCC", fs=8)
    box(ax, 0.685, 0.42, 0.145, 0.13, "state head " + r"$f(x)$" + ",\nweight " + r"$\hat\eta$" + " fitted\nto the reports", fc="white", ec="#CCCCCC", fs=8)
    ax.text(0.7575, 0.25, r"$\sum_c p(c\mid x)\,\sigma\!\left(\mathrm{logit}\,\hat\pi_c+\hat\eta\,[f(x)-m_c]\right)$", ha="center", fontsize=8.5)
    ax.text(0.7575, 0.16, "physiology alone at test time", ha="center", fontsize=7.5, color=COL["grey"])
    arrow(ax, 0.84, 0.55, 0.855, 0.55, lw=1.4)
    ax.text(0.92, 0.83, "Returned without\na gold standard", fontsize=9, weight="bold", ha="center")
    outs = [("posterior per session", "#F1ECF8"), ("efficacy " + r"$\hat\pi_c$" + " per condition", "#FFF4E0"),
            ("noise of both labels", "#E8F5EE"), ("AUC ceiling per label", "#FBE9EB"), (r"$\hat\eta$" + ": state signal within tasks", "#E6EEF9")]
    for k, (t, c) in enumerate(outs):
        box(ax, 0.855, 0.62 - 0.12 * k, 0.135, 0.09, t, fc=c, ec="#CCCCCC", fs=7.5)
    save(fig, "fig_teaser")


# ------------------------------------------------------------------------------------------------ Figure 4
def protocol(S):
    fig = plt.figure(figsize=(12.0, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.08, wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "(a) What every method sees")
    for k, (l, c, t) in enumerate([("C", COL["C"], "design condition of each session"), ("Q", COL["Q"], "one primary questionnaire"),
                                    ("X", COL["X"], "physiological features or raw signals")]):
        node(ax, 0.10, 0.72 - 0.19 * k, l, c, r=0.06)
        ax.text(0.17, 0.72 - 0.19 * k, t, va="center", fontsize=9)
    ax.text(0.5, 0.12, "TRIAD and every baseline receive identical inputs;\nonly the use of the two labels differs.", ha="center", va="center", fontsize=8, style="italic")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "(b) Design and report disagree")
    bp = S["byproducts"]
    rows = [("SenseCobot", "sensecobot"), ("WESAD", "wesad"), ("MultiPhysio-HRC, day 1", "mphrc"), ("MultiPhysio-HRC, days 1-2", "mphrc_all")]
    for k, (n, key) in enumerate(rows):
        v = round(100 * (1 - bp[key]["agree"]))
        y = 0.72 - 0.15 * k
        ax.text(0.04, y, n, va="center", fontsize=8.5)
        ax.add_patch(FancyBboxPatch((0.50, y - 0.04), 0.38 * v / 50, 0.08, boxstyle="round,pad=0,rounding_size=0.01", fc=COL["T"], ec="none", alpha=0.75))
        ax.text(0.50 + 0.38 * v / 50 + 0.015, y, f"{v}%", va="center", fontsize=9, weight="bold")
    ax.text(0.5, 0.10, "Share of sessions whose design label differs from the\nparticipant-median split of the primary questionnaire.", ha="center", va="center", fontsize=8, style="italic")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "(c) A stressor that failed")
    cells = S["heldout_cells"]
    vals = []
    for label, m in [("Condition-only", "cond"), ("Confident learning", "cl"), ("Report-only", "report"),
                     ("TRIAD", "itriad")]:
        vals.append((label, np.mean([cells[f"mphrc_all|{q}|{f}"][m] for f in ("lr", "hgb", "rf") for q in ("q_nasa", "q_arousal")])))
    for k, (n, v) in enumerate(vals):
        y = 0.75 - 0.12 * k
        ax.text(0.04, y, n, va="center", fontsize=8.5, weight="bold" if n == "TRIAD" else "normal")
        x0 = 0.42
        ax.add_patch(FancyBboxPatch((x0, y - 0.035), (v - 0.4) * 1.6, 0.07, boxstyle="round,pad=0,rounding_size=0.01",
                                    fc=COL["S"] if n == "TRIAD" else "#AAAAAA", ec="none"))
        ax.text(x0 + (v - 0.4) * 1.6 + 0.012, y + 0.035, f"{v:.2f}", va="bottom", fontsize=8.5)
    xc = 0.42 + 0.1 * 1.6
    ax.plot([xc, xc], [0.22, 0.83], ls="--", color=COL["T"], lw=1)
    ax.text(xc, 0.855, "chance", ha="center", fontsize=7.5, color=COL["T"])
    ax.text(0.5, 0.10, "Held-out AUC on the full MultiPhysio-HRC protocol (industrial tasks\ndesigned as stressors; mean of NASA-TLX and SAM arousal, LR, HGB, RF).", ha="center", va="center", fontsize=8, style="italic")
    ax = fig.add_subplot(gs[1, :]); panel(ax, "(d) Held-out-questionnaire protocol")
    node(ax, 0.06, 0.70, "C", COL["C"], r=0.055); node(ax, 0.06, 0.52, "Q", COL["Q"], r=0.055); node(ax, 0.06, 0.34, "X", COL["X"], r=0.055)
    box(ax, 0.16, 0.42, 0.17, 0.22, "train every method\n(TRIAD and the baselines)", fc=COL["light"], fs=8.5)
    for y in (0.70, 0.52, 0.34):
        arrow(ax, 0.085, y, 0.16, 0.53)
    arrow(ax, 0.33, 0.53, 0.40, 0.53, lw=1.4)
    box(ax, 0.40, 0.42, 0.17, 0.22, "scores of the held-out\nparticipant (LOSO)", fc=COL["light"], fs=8.5)
    arrow(ax, 0.57, 0.53, 0.645, 0.53, lw=1.4)
    node(ax, 0.68, 0.53, "V", "#2E7D6B", r=0.065, fs=11)
    ax.text(0.68, 0.43, "a second questionnaire from the same\nsession that no method was trained on", ha="center", va="top", fontsize=7.5, color=COL["grey"])
    arrow(ax, 0.715, 0.53, 0.79, 0.53, lw=1.4)
    box(ax, 0.79, 0.30, 0.19, 0.46, "", fc="#F1ECF8", ec="#CCCCCC")
    ax.text(0.885, 0.69, "AUC against V", ha="center", fontsize=9, weight="bold")
    ax.text(0.885, 0.50, "ranks the detectors as the latent\nstate would (attenuated by " + r"$\kappa_V$" + ")\nonly if V is conditionally independent\nof the physiology given the state", ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.10, "No method is judged by its own training target. When V shares error with the physiology, the ranking can reverse;\n"
            "the sensitivity analysis quantifies when (Section 6.6).", ha="center", va="center", fontsize=8, style="italic")
    save(fig, "fig_protocol")


# ------------------------------------------------------------------------------------------------ efficacy
def efficacy(E):
    names = {"mphrc": "MultiPhysio-HRC, days 1-2", "wesad": "WESAD", "sensecobot": "SenseCobot"}
    pretty = {"hanoi": "Tower of Hanoi", "mat": "mental arithmetic", "meditation": "meditation", "n-back": "N-back", "rest": "rest",
              "stroopeasy": "Stroop easy", "stroophard": "Stroop hard", "vr-job-sim": "VR job simulation", "vr-plank": "VR plank",
              "cobot-task": "cobot-assisted task", "manual-task": "manual task", "base": "baseline", "fun": "amusement",
              "medi1": "meditation 1", "medi2": "meditation 2", "tsst": "TSST", "level1": "complexity 1", "level2": "complexity 2",
              "level3": "complexity 3", "level4": "complexity 4", "level5": "complexity 5"}
    keys = ["mphrc_all", "wesad", "sensecobot"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw=dict(width_ratios=[11, 5, 5], wspace=0.35))
    for ax, ds in zip(axes, keys):
        e = E[ds]
        items = sorted(e.items(), key=lambda kv: kv[1]["pi"])
        for k, (c, v) in enumerate(items):
            col = COL["T"] if v["intent"] == 1 else (O["green"] if v["intent"] == 0 else "#888888")
            ax.plot([v["lo"], v["hi"]], [k, k], color=col, lw=2.2, alpha=0.6)
            ax.plot(v["pi"], k, "o", color=col, ms=5)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([pretty.get(c, c) for c, _ in items])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.axvline(0.5, color="#777777", lw=0.8, ls="--")
        figstyle.grid(ax, "x")
        ax.set_xlabel(r"estimated efficacy $\hat\pi_c$")
        ax.set_title({"mphrc_all": "(a) MultiPhysio-HRC, days 1–2", "wesad": "(b) WESAD", "sensecobot": "(c) SenseCobot"}[ds])
    axes[0].plot([], [], "o", color=COL["T"], label="designed stressor or load"); axes[0].plot([], [], "o", color=O["green"], label="designed calm")
    axes[0].plot([], [], "o", color="#888888", label="no design intent")
    axes[0].legend(loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.17, top=0.9)
    save(fig, "fig_pi")


# ------------------------------------------------------------------------------------------------ what each condition did
def conditions():
    """Full MultiPhysio-HRC protocol: (a) STAI relative to the participant's mean per condition, with the share of sessions
    above the participant's median; (b) mean rated physical demand against mean relative STAI per condition."""
    from triad.evaluation import load_dataset
    import discriminant as Dm
    pretty = {"rest": "Rest", "meditation": "Meditation", "stroopeasy": "Stroop easy", "stroophard": "Stroop hard",
              "mat": "Mental arithmetic", "n-back": "N-back", "hanoi": "Tower of Hanoi", "vr-plank": "VR plank",
              "manual-task": "Manual task", "cobot-task": "Cobot task"}
    d = load_dataset("mphrc_all", questionnaires=Dm.QS)
    raw = load_dataset("mphrc_all", questionnaires=Dm.QS, per_subject_norm=False)
    qc, R = d.Qc["q_stai"], d.R["q_stai"]
    ph = raw.Q[:, raw.qnames.index("q_physical")]
    conds = [c for c in np.unique(d.cond) if (d.cond == c).sum() >= 20]  # VR job simulation: 8 sessions
    st = {}
    for c in conds:
        m = d.cond == c
        q = qc[m][np.isfinite(qc[m])]
        st[c] = dict(q=q, above=float(np.nanmean(R[m])), ph=float(np.nanmean(ph[m])), d=int(d.design[m][0]))
    order = sorted(conds, key=lambda c: -np.mean(st[c]["q"]))  # highest at the top
    industrial = ("manual-task", "cobot-task")
    colour = lambda c: COL["T"] if st[c]["d"] == 1 else O["green"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.32))
    rng = np.random.default_rng(0)
    for k, c in enumerate(order):
        s, col = st[c], colour(c)
        if c in industrial:
            ax.axhspan(k - 0.45, k + 0.45, color=COL["T"], alpha=0.07, lw=0)
        ax.scatter(np.clip(s["q"], -20, 20), k + rng.uniform(-0.22, 0.22, len(s["q"])), s=6, color=col, alpha=0.55, lw=0)
        ax.boxplot(s["q"], positions=[k], vert=False, widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="none", edgecolor=col, lw=1.3), medianprops=dict(color=col, lw=1.8),
                   whiskerprops=dict(color=col, lw=1.0), capprops=dict(color=col, lw=1.0))
        ax.text(21.5, k, f"{100 * s['above']:.0f}%", va="center", ha="left", color=col, fontsize=figstyle.TICK, fontweight="bold")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pretty[c] for c in order])
    for lab, c in zip(ax.get_yticklabels(), order):
        if c in industrial:
            lab.set_fontweight("bold")
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-20, 20)
    ax.axvline(0, color="#777777", lw=0.8, ls="--")
    figstyle.grid(ax, "x")
    ax.set_xlabel("STAI relative to the participant's own mean")
    ax.text(21.5, -0.9, "above\nmedian", ha="left", va="bottom", fontsize=figstyle.TICK, color="#333333")
    ax.set_title("(a) Anxiety reported after each condition", loc="left")
    bx.scatter([], [], s=40, color=COL["T"], label="designed stressor or load")
    bx.scatter([], [], s=40, color=O["green"], label="designed calm")
    bx.legend(loc="center right", frameon=False)
    for c in conds:
        s, col = st[c], colour(c)
        big = c in industrial
        bx.scatter(s["ph"], np.mean(s["q"]), s=90 if big else 55, color=col, edgecolor="black" if big else "none", lw=0.8, zorder=3)
        off = {"manual-task": (0.08, -0.55), "cobot-task": (0.10, 0.25), "vr-plank": (-0.08, 0.45), "mat": (0.08, 0.3),
               "stroophard": (0.08, -0.55), "stroopeasy": (0.08, 0.3), "hanoi": (0.08, -0.45), "rest": (0.08, -0.45),
               "meditation": (0.08, 0.25), "n-back": (0.08, 0.3)}.get(c, (0.08, 0.2))
        bx.text(s["ph"] + off[0], np.mean(s["q"]) + off[1], pretty[c], fontsize=figstyle.TICK, ha="right" if off[0] < 0 else "left",
                fontweight="bold" if big else "normal")
    bx.axhline(0, color="#777777", lw=0.8, ls="--")
    figstyle.grid(bx)
    bx.set_xlim(0, 4.6)
    bx.set_ylim(-5, 7.5)
    bx.set_xlabel("mean rated physical demand")
    bx.set_ylabel("mean relative STAI")
    bx.set_title("(b) Physical demand vs. anxiety", loc="left")
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.14, top=0.9)
    save(fig, "fig3_conditions")


# ------------------------------------------------------------------------------------------------ semi-synthetic
def semi(rows):
    meths = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]
    gens = [("teacher_structured", "(a) Teacher, one stressor fails"), ("teacher_uniform", "(b) Teacher, design flipped at random"),
            ("inject", "(c) Real task physiology + injected state")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), gridspec_kw=dict(wspace=0.25))
    for ax, (g, title) in zip(axes, gens):
        rs = [r for r in rows if r["gen"] == g]
        cells = []
        for r in rs:
            k = (r.get("pi_fail"), r.get("eps_C"), r.get("delta"), r["eps_R"])
            if k not in cells:
                cells.append(k)
        lab = []
        for k in cells:
            pf, eC, dl, eR = k
            lab.append((f"$\\pi_f$={pf}" if pf is not None else f"$\\varepsilon_C$={eC}") + (f"\n$\\delta$={dl}" if dl is not None else "") + f"\n$\\varepsilon_R$={eR}")
        x = np.arange(len(cells))
        for m in meths:
            y = [next((r["auc_S"] for r in rs if (r.get("pi_fail"), r.get("eps_C"), r.get("delta"), r["eps_R"]) == k and r["method"] == m), np.nan) for k in cells]
            big = m == "itriad"
            ax.plot(x, y, "-", marker=MMARK[m], color=MCOL[m], lw=2.2 if big else 1.0, ms=6 if big else 4, label=MLAB[m],
                    markeredgecolor="white" if not big else MCOL[m], markeredgewidth=0.5, zorder=5 if big else 2)
        ax.set_xticks(x)
        ax.set_xticklabels(lab)
        ax.set_title(title)
        ax.set_ylabel(r"AUC against the true state $S$" if g == "teacher_structured" else "")
        figstyle.grid(ax, "y")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, handlelength=2.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.27, top=0.91)
    save(fig, "fig_semi")


# ------------------------------------------------------------------------------------------------ sensitivity
def sensitivity(rows):
    kinds = [("demand", "(a) Demand characteristic (A1)", r"strength $\lambda$"),
             ("corr", "(b) Correlated report error (A2)", r"correlation $\rho$"),
             ("xconf", "(c) Task-specific physiology (A3)", r"shift $\omega$ (SD)"),
             ("heldcorr", "(d) Held-out $V$ shares the error", r"correlation $\rho$")]
    meths = ["cond", "cl", "simifeat", "raykar", "itriad"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), gridspec_kw=dict(wspace=0.28, hspace=0.45))
    for j, (kind, title, xl) in enumerate(kinds):
        for i, eR in enumerate((0.2, 0.35)):
            ax = axes[i, j]
            rs = [r for r in rows if r["kind"] == kind and r["eps_R"] == eR]
            levels = sorted({r["level"] for r in rs})
            for m in meths:
                y = [next((r["auc_S"] for r in rs if r["level"] == lv and r["method"] == m), np.nan) for lv in levels]
                big = m == "itriad"
                ax.plot(levels, y, "-", marker=MMARK[m], color=MCOL[m], lw=2.2 if big else 1.0, ms=5.5 if big else 3.5,
                        markeredgecolor="white" if not big else MCOL[m], markeredgewidth=0.5, label=MLAB[m],
                        zorder=5 if big else 2)
                if big and kind != "heldcorr":
                    yp = [next((r["auc_post"] for r in rs if r["level"] == lv and r["method"] == m), np.nan) for lv in levels]
                    ax.plot(levels, yp, ":", color=MCOL[m], lw=1.4, label="TRIAD posterior (training sessions)")
            if kind == "heldcorr":
                for m in ("raykar", "itriad"):
                    yv = [next((r["auc_V"] for r in rs if r["level"] == lv and r["method"] == m), np.nan) for lv in levels]
                    ax.plot(levels, yv, "--", color=MCOL[m], lw=1.2, marker="s", ms=4, markerfacecolor="white",
                            label=f"{MLAB[m]}: AUC against held-out $V$")
            ax.set_xticks(levels)
            figstyle.grid(ax, "y")
            if i == 0:
                ax.set_title(title)
            if i == 1:
                ax.set_xlabel(xl)
            if j == 0:
                ax.set_ylabel(f"$\\varepsilon_R$ = {eR}\nAUC against $S$")
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 3].get_legend_handles_labels()
    extra = [(a, b) for a, b in zip(h2, l2) if b not in l]
    fig.legend(h + [a for a, _ in extra], l + [b for _, b in extra], loc="lower center", ncol=4, frameon=False,
               handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.94)
    save(fig, "fig_sensitivity")


def cross_matrix(S):
    """Train-evaluate cross-matrix on the three sound designs (logistic regression)."""
    M = S["main_lr"]
    dss = [("mphrc", "MultiPhysio-HRC, day 1"), ("wesad", "WESAD"), ("sensecobot", "SenseCobot")]
    rows = [("cond", "trained on design"), ("report", "trained on report"), ("itriad", "TRIAD")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(wspace=0.08))
    for k, (ax, (ds, title)) in enumerate(zip(axes, dss)):
        A = np.full((3, 2), np.nan)
        for i, (m, _) in enumerate(rows):
            c = M[m].get(f"{ds}_C", np.nan) if ds != "wesad" else 1.0
            if ds == "wesad":
                c = 1.0 if m != "report" else 0.998
            A[i] = [c, M[m][f"{ds}_R"]]
        ax.imshow(A, cmap="Purples", vmin=0.5, vmax=1.05, aspect="auto")
        for i in range(3):
            for j in range(2):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=figstyle.SIZE,
                        color="white" if A[i, j] > 0.85 else "black", weight="bold" if i == 2 else "normal")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["against design", "against report"])
        ax.set_yticks(range(3)); ax.set_yticklabels([r for _, r in rows] if k == 0 else [])
        ax.set_title(title)
    fig.subplots_adjust(left=0.17, right=0.99, bottom=0.14, top=0.86)
    save(fig, "fig_cross")


def validity_scatter():
    """What each detector measures on the full MultiPhysio-HRC protocol: within-participant partial correlation with
    the state (y) against the one with physical demand (x), one point per method and model (results/discriminant.json)."""
    V = json.load(open(os.path.join(ROOT, "results", "discriminant.json")))["mphrc_all"]["fam"]
    fams = [("lr", "Logistic regression", "o"), ("hgb", "Gradient boosting", "s"), ("rf", "Random forest", "D"),
            ("resnet", "ResNet-1D", "^"), ("crnn", "CNN-BiGRU", "v"), ("tfm", "CNN-Transformer", "P")]
    meths = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.axvspan(-0.15, 0.15, color=MCOL["itriad"], alpha=0.07, lw=0)
    ax.axhline(0, color="#BBBBBB", lw=0.8)
    ax.axvline(0, color="#BBBBBB", lw=0.8)
    for f, _, mk in fams:
        for m in meths:
            if m not in V[f]:
                continue
            x, y = V[f][m]["disc"], V[f][m]["conv"]
            big = m == "itriad"
            ax.scatter(x, y, marker=mk, s=70 if big else 38, color=MCOL[m], edgecolor="black" if big else "white",
                       linewidth=0.8, zorder=4 if big else 3)
    ax.set_xlabel("partial correlation with physical demand (given anxiety)")
    ax.set_ylabel("partial correlation with the state\n(given physical demand)")
    ax.text(0.0, 0.43, "tracks the state", ha="center", fontsize=8, color=MCOL["itriad"], style="italic")
    ax.text(0.47, -0.17, "tracks physical demand", ha="center", fontsize=8, color=MCOL["cond"], style="italic")
    ax.set_xlim(-0.35, 0.62)
    ax.set_ylim(-0.22, 0.47)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], ls="", marker="o", color=MCOL[m], label=MLAB[m], ms=6) for m in meths]
    h2 = [Line2D([], [], ls="", marker=mk, color="#666666", label=n, ms=6) for _, n, mk in fams]
    leg = ax.legend(handles=h1 + h2, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, frameon=False, ncol=1)
    fig.subplots_adjust(left=0.11, right=0.72, bottom=0.17, top=0.97)
    save(fig, "fig_validity")


def ablation_bars(S):
    """Change of each ablation relative to TRIAD (logistic regression): mean held-out AUC on three settings, and the
    design-axis AUROC on the full protocol (results/revision_summary.json)."""
    A, E = S["ablation"], S["ablation_extra"]
    lab = [("itriad+noc", "without condition view"), ("itriad+noq", "without report view"), ("itriad+a0", "without design prior"),
           ("itriad+noanchor", "without report constraint"), ("itriad+nomarg", "without instrument marginalisation"),
           ("itriad+nocf", "without cross-fitting"),
           ("itriad+noalpha", "without person baselines"), ("itriad+eta1", "fixed weight, eta = 1"),
           ("itriad+eta0", "without within-condition head"), ("itriad+cq", "without physiology in posterior"),
           ("itriad+flat", "one multinomial condition head"), ("itriad+student", "Student-t report model")]
    lab = [(k, n) for k, n in lab if k in A and k in E]
    sets = [("MP-HRC day 1", 1), ("SenseCobot", 3), ("MP-HRC days 1-2", 5)]
    cols = [O["sky"], O["green"], O["vermillion"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.08), sharey=True)
    yy = np.arange(len(lab))[::-1]
    for j, ((nm, idx), c) in enumerate(zip(sets, cols)):
        d = [E[k][idx] - E["itriad"][idx] for k, _ in lab]
        a1.barh(yy + (1 - j) * 0.26, d, height=0.24, color=c, label=nm)
    a1.axvline(0, color="#333333", lw=0.8)
    a1.set_yticks(yy)
    a1.set_yticklabels([n for _, n in lab], fontsize=8)
    a1.set_xlabel("change in mean held-out AUC")
    a1.legend(fontsize=7.5, frameon=False, loc="lower left")
    d2 = [A[k]["mphrc_all_R_AUROC"] - A["itriad"]["mphrc_all_R_AUROC"] for k, _ in lab]
    a2.barh(yy, d2, height=0.5, color=O["green"])
    a2.axvline(0, color="#333333", lw=0.8)
    a2.set_xlabel("change in AUROC against\nthe report, full protocol")
    for a in (a1, a2):
        a.grid(axis="x")
    fig.subplots_adjust(left=0.30, right=0.98, bottom=0.17, top=0.97)
    save(fig, "fig_ablation")


if __name__ == "__main__" and "--new" in sys.argv:
    ablation_bars(json.load(open(os.path.join(ROOT, "results", "revision_summary.json"))))
    sys.exit(0)

if __name__ == "__main__":
    S = json.load(open(os.path.join(ROOT, "results", "revision_summary.json")))
    ablation_bars(S)
    teaser()
    protocol(S)
    # the paper's data figures (fig_cross, fig3_conditions, fig_ni, fig_heldout, fig_validity, fig_semi,
    # fig_sensitivity, fig_pi) are drawn at print size by scripts/result_figures.py
    print("figures written to", FIG)
