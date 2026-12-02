"""Result figures of the paper at print size: 7.2 in is the text width of the ACM review format, so 9 pt and 8 pt in
the figure are 9 pt and 8 pt on the page.  Every number is read from the result files; nothing is re-estimated here.

    python scripts/result_figures.py            -> all figures below
    python scripts/result_figures.py cross ni   -> selected figures
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

import figstyle
import revision_figures as RF  # applies the shared style

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

O, MCOL, MMARK, MLAB, ROOT = RF.O, RF.MCOL, RF.MMARK, RF.MLAB, RF.ROOT
W = 7.2                       # text width of the review format, in inches
TS, LS = figstyle.TICK, figstyle.SIZE
BAND = "#F5E6EF"              # light tint of TRIAD's colour, for its rows
INK = "#4D4D4D"


def save(fig, name):
    target = os.path.join(RF.FIG, name)
    figstyle.illustrate_headings(fig)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(target + ".svg")
    fig.savefig(target + ".pdf")
    fig.savefig(target + ".png", dpi=4096 / fig.get_figwidth())
    plt.close(fig)


def J(*p):
    return json.load(open(os.path.join(ROOT, "results", *p)))


def bold_labels(ax, flags, size=None):
    for t, b in zip(ax.get_yticklabels(), flags):
        if b:
            t.set_fontweight("bold")
            t.set_color(figstyle.TITLE_COLOR)
            if size:
                t.set_fontsize(size)


# ------------------------------------------------------------------------------------------------ train-evaluate
def cross():
    """Each training label evaluated against both ground truths, on the three sound designs (logistic regression)."""
    S = J("revision_summary.json")["main_lr"]
    dss = [("mphrc", "MultiPhysio-HRC, day 1"), ("wesad", "WESAD"), ("sensecobot", "SenseCobot")]
    meths = [("cond", "Trained on design"), ("report", "Trained on report"), ("itriad", "TRIAD")]
    val = {}
    for ds, _ in dss:
        for m, _ in meths:
            # WESAD's design is separated perfectly by every design-aware method (main table omits its columns)
            c = (J("runs", ds, "q_stai6", "task", "lr", f"{m}_s0.json")["auc_C"]
                 if ds == "wesad" else S[m][f"{ds}_C"])
            val[ds, m] = (c, S[m][f"{ds}_R"])
    ys, ticks, labs, head = {}, [], [], []
    y = 0.0
    for ds, title in dss:
        ticks.append(y); labs.append(title); head.append(True)
        for m, lab in meths:
            y += 1
            ys[ds, m] = y
            ticks.append(y); labs.append(lab); head.append(False)
        y += 1.5
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.05), sharey=True, gridspec_kw=dict(wspace=0.05))
    titles = ["(a) Task design label", "(b) Participant self-report"]
    for j, (ax, title) in enumerate(zip(axes, titles)):
        for ds, _ in dss:
            yt = ys[ds, "itriad"]
            ax.axhspan(yt - 0.45, yt + 0.45, color=BAND, lw=0, zorder=0)
            for m, _ in meths:
                v, yy, big = val[ds, m][j], ys[ds, m], m == "itriad"
                ax.plot([0.5, v], [yy, yy], color="#C4C4C4", lw=0.9, zorder=1, solid_capstyle="butt")
                ax.scatter(v, yy, s=62 if big else 40, marker=MMARK[m], color=MCOL[m], zorder=3,
                           edgecolor="black" if big else "white", linewidth=0.7)
                ax.text(v + (0.02 if big else 0.013), yy, (f"{v:.3f}" if 0.995 <= v < 1 else f"{v:.2f}"), va="center", ha="left", fontsize=TS, zorder=4,
                        weight="bold" if big else "normal")
            dc, dr = val[ds, "cond"][j], val[ds, "report"][j]
            if abs(dr - dc) >= 0.05:      # the comparisons the text makes
                xb, y0, y1 = max(dc, dr) + 0.085, ys[ds, "cond"], ys[ds, "report"]
                ax.plot([xb - 0.008, xb, xb, xb - 0.008], [y0, y0, y1, y1], color=INK, lw=0.8)
                ax.text(xb + 0.009, (y0 + y1) / 2, f"{dr - dc:+.2f}".replace("-", "−"), va="center", ha="left",
                        fontsize=TS, color=INK)
        ax.set_xlim(0.5, 1.08)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        ax.set_xlabel("Held-out AUC (0.5 = chance)")
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        figstyle.grid(ax, "x")
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labs)
    bold_labels(axes[0], head, LS)
    axes[0].set_ylim(y - 1.5 + 0.65, -0.65)
    fig.subplots_adjust(left=0.215, right=0.995, top=0.91, bottom=0.135)
    save(fig, "fig_cross")


# ------------------------------------------------------------------------------------------------ non-inferiority
def noninferiority():
    """Forest plot of TRIAD minus condition-only training: six designs (logistic regression, 95% intervals) and the
    pooled estimate of every classifier family (183 participants), against the non-inferiority margin."""
    P = J("review4.json")["pooling"]
    N = J("heldout_pooled.json")["pooled_ni"]
    designs = [("mphrc", "MultiPhysio-HRC, day 1"), ("sensecobot", "SenseCobot"), ("swell", "SWELL-KW"),
               ("wdd", "Stress-and-Exercise"), ("case", "CASE"), ("loadx", "LOADX")]
    fams = [("lr", "Logistic regression"), ("hgb", "Gradient-boosted trees"), ("rf", "Random forest")]
    ticks, labs, head = [-1.0], ["Per design (logistic regression)"], [True]
    yd = {}
    for k, (ds, lab) in enumerate(designs):
        yd[ds] = float(k)
        ticks.append(k); labs.append(f"{lab} ({P['C']['rows'][ds]['n']})"); head.append(False)
    ticks.append(6.3); labs.append(f"Pooled, {N['lr']['n_participants']} participants"); head.append(True)
    yf = {f: 7.3 + k for k, (f, _) in enumerate(fams)}
    for f, lab in fams:
        ticks.append(yf[f]); labs.append(lab); head.append(False)
    M = 0.03
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True, gridspec_kw=dict(wspace=0.05))
    titles = ["(a) Against the design label", "(b) Against the self-report"]
    for ax, axis, title in zip(axes, "CR", titles):
        ax.axvspan(-0.08, -M, color=O["vermillion"], alpha=0.07, lw=0, zorder=0)
        ax.axvline(-M, color=O["vermillion"], lw=0.9, ls=(0, (4, 2)), zorder=1)
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        ax.text(-M + 0.002, -1.0, f"Margin −{M:.2f}", ha="left", va="center", fontsize=TS, color=INK)
        ax.axhspan(6.85, 9.75, color=BAND, lw=0, zorder=0)
        for ds, _ in designs:
            r = P[axis]["rows"][ds]
            lo, hi = r["raw"]
            ax.plot([lo, hi], [yd[ds]] * 2, color=INK, lw=1.0, zorder=2, solid_capstyle="butt")
            ax.scatter(r["diff"], yd[ds], marker="s", s=10 + 1.3 * r["n"], color=INK, edgecolor="white",
                       linewidth=0.5, zorder=3)
        for f, _ in fams:
            q, yy, h = N[f][axis], yf[f], 0.32
            ax.fill([q["loB"], q["diff"], q["hiB"], q["diff"]], [yy, yy - h, yy, yy + h], color=MCOL["itriad"],
                    ec="black", lw=0.6, zorder=3)
        ax.set_xlim(-0.06, 0.05)
        ax.set_xticks([-0.06, -0.03, 0, 0.03])
        ax.set_xticklabels([f"{t:+.2f}".replace("-", "−") if t else "0" for t in (-0.06, -0.03, 0, 0.03)])
        ax.set_xlabel("AUC difference (positive favours TRIAD)")
        ax.set_title(title, loc="left")
        ax.tick_params(axis="y", length=0)
        figstyle.grid(ax, "x")
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels(labs)
    bold_labels(axes[0], head)
    axes[0].set_ylim(9.85, -1.6)
    fig.subplots_adjust(left=0.26, right=0.99, top=0.91, bottom=0.13)
    save(fig, "fig_ni")


# ------------------------------------------------------------------------------------------------ held-out matrix
def heldout_matrix():
    """Every method on every held-out view. Size: rank within the column (largest = best); shade: distance to the
    column's best AUC (darkest = best). The column of means also prints each method's mean AUC."""
    H = J("revision_summary.json")["heldout_cells"]
    views = [("mphrc", "q_nasa", "TLX"), ("mphrc", "q_arousal", "SAM"), ("wesad", "q_panas_na", "NA"),
             ("wesad", "q_arousal", "SAM"), ("mphrc_all", "q_nasa", "TLX"), ("mphrc_all", "q_arousal", "SAM")]
    groups = [(0, 1, "day 1", INK), (2, 3, "WESAD", INK), (4, 5, "days 1–2", O["vermillion"])]
    fams = [("lr", "Logistic regression"), ("hgb", "Gradient-boosted trees"), ("rf", "Random forest")]
    meths = ["itriad", "cond", "report", "cl", "simifeat", "raykar"]
    gap, GMAX = 1.7, 0.12
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("gap", ["#16324A", "#5E7F96", "#C9D6DF", "#EEF2F5"])
    norm = Normalize(0, GMAX)
    SIZES = {1: 165, 2: 100, 3: 62}
    fig = plt.figure(figsize=(W, 2.85))
    ax = fig.add_axes([0.155, 0.2, 0.835, 0.685])
    xt, xl = [], []
    for b, (f, fname) in enumerate(fams):
        x0 = b * (7 + gap)
        cols = [[H[f"{ds}|{q}|{f}"][m] for m in meths] for ds, q, _ in views]
        cols.append(list(np.mean(np.array(cols), axis=0)))
        for c, col in enumerate(cols):
            x = x0 + c + (0.3 if c == 6 else 0)
            r = np.round(col, 3)
            best = max(r)
            for i, (m, v, rv) in enumerate(zip(meths, col, r)):
                rk = 1 + sum(u > rv for u in r)
                ax.scatter(x, i, s=SIZES.get(rk, 34), color=cmap(norm(min(best - rv, GMAX))), edgecolor="white",
                           linewidth=0.5, zorder=3)
                if c == 6:
                    ax.text(x + 0.42, i, f"{v:.3f}", va="center", ha="left", fontsize=TS - 0.25,
                            weight="bold" if m == "itriad" else "normal", color="black" if m == "itriad" else INK)
            xt.append(x)
            xl.append("Mean" if c == 6 else views[c][2])
        ax.text(x0 + 3.15, -1.62, fname, ha="center", va="bottom", fontsize=LS, weight="bold")
        for c0, c1, lab, col in groups:
            ax.plot([x0 + c0 - 0.32, x0 + c1 + 0.32], [-0.92] * 2, color=col, lw=0.7)
            ax.text(x0 + (c0 + c1) / 2, -1.0, lab, ha="center", va="bottom", fontsize=TS - 0.5,
                    color=col)
        if b:
            ax.axvline(x0 - 0.62, color="#D5D5D5", lw=0.6)
    ax.axhspan(-0.46, 0.46, color=BAND, lw=0, zorder=0)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=TS - 1)
    for t in ax.get_xticklabels():
        if t.get_text() == "Mean":
            t.set_fontweight("bold")
    ax.set_yticks(range(len(meths)))
    ax.set_yticklabels([MLAB[m] for m in meths])
    bold_labels(ax, [m == "itriad" for m in meths])
    ax.set_ylim(len(meths) - 0.5, -1.75)
    ax.set_xlim(-0.6, xt[-1] + 1.45)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    yl = 0.075
    fig.text(0.185, yl, "rank", ha="right", va="center", fontsize=TS)
    for k, rk in enumerate([1, 2, 3, 4]):
        xx = 0.205 + k * 0.075
        fig.add_artist(Line2D([xx], [yl], marker="o", markersize=np.sqrt(SIZES.get(rk, 34)) * 0.86,
                              color=cmap(norm(0.0 if rk == 1 else 0.05)), markeredgecolor="white",
                              markeredgewidth=0.5, transform=fig.transFigure))
        fig.text(xx + 0.016, yl, ["best", "2nd", "3rd", "4th–6th"][k], va="center", fontsize=TS - 1)
    cax = fig.add_axes([0.765, yl - 0.016, 0.2, 0.032])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.04, 0.08, 0.12])
    cb.set_ticklabels(["0", "0.04", "0.08", "≥0.12"])
    cb.ax.tick_params(labelsize=TS - 0.25, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    fig.text(0.752, yl, "AUC below the column's best", ha="right", va="center", fontsize=TS)
    save(fig, "fig_heldout")


# ------------------------------------------------------------------------------------------------ construct validity
def validity_shift():
    """What each detector measures on the full MultiPhysio-HRC protocol. Arrows run from condition-only training to
    TRIAD within each classifier; the other baselines are shown without arrows."""
    V = J("discriminant.json")["mphrc_all"]["fam"]
    fams = [("lr", "Logistic regression", "o"), ("hgb", "Gradient-boosted trees", "s"), ("rf", "Random forest", "D"),
            ("resnet", "ResNet-1D", "^"), ("crnn", "CNN-BiGRU", "v"), ("tfm", "CNN-Transformer", "P")]
    base = ["report", "cl", "simifeat", "raykar"]
    fig = plt.figure(figsize=(W, 3.35))
    ax = fig.add_axes([0.085, 0.14, 0.60, 0.80])
    ax.add_patch(Rectangle((0.30, -0.25), 0.40, 0.75, color=O["orange"], alpha=0.09, lw=0, zorder=0))
    ax.add_patch(Rectangle((-0.15, 0.15), 0.30, 0.35, color=MCOL["itriad"], alpha=0.13, lw=0, zorder=0))
    ax.text(0.60, -0.205, "tracks physical demand", ha="right", fontsize=TS, color="#A86F00")
    ax.text(0.0, 0.455, "tracks held-out reports", ha="center", fontsize=TS, color="#A0507F")
    ax.axhline(0, color="#B5B5B5", lw=0.7, zorder=1)
    ax.axvline(0, color="#B5B5B5", lw=0.7, zorder=1)
    for f, _, mk in fams:
        for m in base:
            if m in V[f]:
                ax.scatter(V[f][m]["disc"], V[f][m]["conv"], marker=mk, s=26, color=MCOL[m], edgecolor="white",
                           linewidth=0.4, alpha=0.85, zorder=2)
        a, b = V[f]["cond"], V[f]["itriad"]
        ax.add_patch(FancyArrowPatch((a["disc"], a["conv"]), (b["disc"], b["conv"]), arrowstyle="->",
                                     capstyle="round", joinstyle="round",
                                     mutation_scale=10, color=MCOL["itriad"], lw=1.35, alpha=0.82, shrinkA=5, shrinkB=6,
                                     connectionstyle="arc3,rad=0.18", zorder=3))
        ax.scatter(a["disc"], a["conv"], marker=mk, s=44, color=MCOL["cond"], edgecolor="black", linewidth=0.6,
                   zorder=4)
        ax.scatter(b["disc"], b["conv"], marker=mk, s=70, color=MCOL["itriad"], edgecolor="black", linewidth=0.7,
                   zorder=5)
    ax.set_xlim(-0.35, 0.65)
    ax.set_ylim(-0.25, 0.50)
    ax.set_xlabel("correlation with physical demand (adjusted for anxiety)")
    ax.set_ylabel("correlation with held-out reports\n(adjusted for physical demand)")
    figstyle.grid(ax)
    h1 = [Line2D([], [], ls="", marker="o", ms=6, color=MCOL[m], markeredgecolor="black" if m in ("cond", "itriad")
                 else "white", markeredgewidth=0.6, label=MLAB[m]) for m in ["cond", "itriad"] + base]
    h1.insert(2, Line2D([], [], color=MCOL["itriad"], lw=1.0, marker=">", ms=4, label="Condition-only → TRIAD"))
    h2 = [Line2D([], [], ls="", marker=mk, ms=6, color="#8C8C8C", markeredgecolor="white", label=lab)
          for _, lab, mk in fams]
    l1 = fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.705, 0.95), title="Training method",
                    title_fontproperties=dict(weight="bold", size=TS), handletextpad=0.4, labelspacing=0.45)
    l2 = fig.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.705, 0.47), title="Classifier",
               title_fontproperties=dict(weight="bold", size=TS), handletextpad=0.4, labelspacing=0.45)
    l1._legend_box.align = "left"
    l2._legend_box.align = "left"
    save(fig, "fig_validity")


# ------------------------------------------------------------------------------------------------ shared names
PRETTY = {"rest": "Rest", "meditation": "Meditation", "stroopeasy": "Stroop easy", "stroophard": "Stroop hard",
          "mat": "Mental arithmetic", "n-back": "N-back", "hanoi": "Tower of Hanoi", "vr-plank": "VR plank",
          "vr-job-sim": "VR job simulation", "manual-task": "Manual task", "cobot-task": "Cobot-assisted task",
          "base": "Baseline", "fun": "Amusement", "medi1": "Meditation 1", "medi2": "Meditation 2", "tsst": "TSST",
          "level1": "Complexity 1", "level2": "Complexity 2", "level3": "Complexity 3", "level4": "Complexity 4",
          "level5": "Complexity 5"}
INTENT_MARKER = {1: "o", 0: "s", -1: "D"}
INTENT = {1: O["vermillion"], 0: O["green"], -1: "#8C8C8C"}
INDUSTRIAL = ("manual-task", "cobot-task")


def legend_methods(fig, meths, anchor, ncol, extra=(), lines=True):
    h = [Line2D([], [], color=MCOL[m], lw=2.0 if m == "itriad" else 1.0, ls="-" if lines else "", marker=MMARK[m],
                ms=6 if m == "itriad" else 4.5, markeredgecolor="black" if m == "itriad" else "white",
                markeredgewidth=0.6 if m == "itriad" else 0.4, label=MLAB[m]) for m in meths]
    return fig.legend(handles=h + list(extra), loc="center", bbox_to_anchor=anchor, ncol=ncol, handlelength=2.2,
                      columnspacing=1.3, handletextpad=0.5, labelspacing=0.5)


# ------------------------------------------------------------------------------------------------ semi-synthetic
def semi_strips():
    """Known-state studies: one row per cell, every method's AUC against the true state on one line, TRIAD's lead
    over the best baseline (purple bar and right-hand column)."""
    import replicates
    rows = replicates.load("revision_semisynth")
    meths = ["cond", "report", "cl", "simifeat", "raykar", "itriad"]
    base = meths[:-1]

    def key(r):
        return (r.get("pi_fail"), r.get("eps_C"), r.get("delta"), r["eps_R"])

    def lab(k):
        pf, eC, dl, eR = k
        parts = [rf"$\pi_f={pf:g}$" if pf is not None else rf"$\varepsilon_C={eC:g}$"]
        if dl is not None:
            parts.append(rf"$\delta={dl:g}$")
        parts.append(rf"$\varepsilon_R={eR:g}$")
        return ",  ".join(parts)

    def strip(ax, gen, xlim, title, ticklabels=True):
        rs = [r for r in rows if r["gen"] == gen]
        cells = []
        for r in rs:
            if key(r) not in cells:
                cells.append(key(r))
        for i, k in enumerate(cells):
            v = {r["method"]: r["auc_S"] for r in rs if key(r) == k}
            b = max(v[m] for m in base)
            ax.plot([min(v.values()), max(v.values())], [i, i], color="#CFCFCF", lw=0.9, zorder=1)
            if v["itriad"] >= b:
                ax.plot([b, v["itriad"]], [i, i], color=MCOL["itriad"], lw=4.0, alpha=0.35, zorder=2,
                        solid_capstyle="butt")
            for m in base:
                ax.scatter(v[m], i, marker=MMARK[m], s=24, color=MCOL[m], edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter(v["itriad"], i, marker="o", s=52, color=MCOL["itriad"], edgecolor="black", linewidth=0.7,
                       zorder=4)
            d = v["itriad"] - b
            ax.text(1.03, i, f"{d:+.3f}".replace("-", "−"), transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=TS - 0.5, color="#334049" if d >= 0 else "#535E65",
                    weight="normal")
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels([lab(k) for k in cells], fontsize=TS - 0.5)
        ax.set_ylim(len(cells) - 0.4, -0.6)
        ax.set_xlim(*xlim)
        ax.set_xticks([0.7, 0.8, 0.9])
        ax.tick_params(axis="y", length=0)
        if not ticklabels:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_title(title, loc="left")
        ax.text(1.03, -0.75, r"$\Delta$ AUC", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=TS - 0.25,
                color=INK)
        figstyle.grid(ax, "x")
        return len(cells)

    fig = plt.figure(figsize=(W, 3.75))
    H, top, u = 3.75, 0.93, 0.228
    fa, fb, fc = 4.8 * u / H, 6.8 * u / H, 8.8 * u / H
    gap = 1.45 * u / H
    axA = fig.add_axes([0.175, top - fa, 0.27, fa])
    axB = fig.add_axes([0.175, top - fa - gap - fb, 0.27, fb], sharex=axA)
    axC = fig.add_axes([0.70, top - fc, 0.225, fc])
    strip(axA, "teacher_structured", (0.64, 0.99), "(a) One stressor fails", ticklabels=False)
    strip(axB, "teacher_uniform", (0.64, 0.99), "(b) Design flipped at random")
    strip(axC, "inject", (0.64, 0.99), "(c) Injected state")
    for ax in (axB, axC):
        ax.set_xlabel(r"AUC against the true state $S$")
    legend_methods(fig, ["itriad", "cond", "report", "cl", "simifeat", "raykar"], (0.775, 0.13), 2,
                   extra=[Line2D([], [], color=MCOL["itriad"], lw=4.0, alpha=0.35, label="lead over best baseline")],
                   lines=False)
    save(fig, "fig_semi")


# ------------------------------------------------------------------------------------------------ sensitivity
def sensitivity_grid():
    """One assumption violated at a time (columns) at two report-noise levels (rows). Shaded: TRIAD above the best
    baseline. Panel (d) adds the AUC against a held-out questionnaire that shares the violated error."""
    import replicates
    rows = replicates.load("revision_sensitivity")
    kinds = [("demand", "(a) Demand\ncharacteristic (A1)", r"strength $\lambda$"),
             ("corr", "(b) Correlated\nreport error (A2)", r"correlation $\rho$"),
             ("xconf", "(c) Task-specific\nphysiology (A3)", r"shift $\omega$ (SD)"),
             ("heldcorr", "(d) Held-out $V$ shares\nthe report error", r"correlation $\rho$")]
    meths = ["cond", "cl", "simifeat", "raykar", "itriad"]
    base = meths[:-1]
    fig, axes = plt.subplots(2, 4, figsize=(W, 4.35), sharex="col",
                             gridspec_kw=dict(wspace=0.12, hspace=0.12, width_ratios=[1, 1, 1, 1.12]))
    # Compare noise levels, violations and validation targets on the same AUC scale.
    values = [r["auc_S"] for r in rows if r["method"] in meths]
    values += [r["auc_V"] for r in rows if r["kind"] == "heldcorr" and r["method"] in ("raykar", "itriad")]
    limits = (np.floor((min(values)-0.005)*20)/20, np.ceil((max(values)+0.005)*20)/20)
    for i, eR in enumerate((0.2, 0.35)):
        for j, (kind, title, xl) in enumerate(kinds):
            ax = axes[i, j]
            rs = [r for r in rows if r["kind"] == kind and r["eps_R"] == eR]
            lv = sorted({r["level"] for r in rs})
            get = lambda m, f="auc_S": np.array([next(r[f] for r in rs if r["level"] == l and r["method"] == m)
                                                  for l in lv])
            tri, best = get("itriad"), np.max([get(m) for m in base], axis=0)
            ax.fill_between(lv, best, tri, where=tri >= best, interpolate=True, color=MCOL["itriad"], alpha=0.18,
                            lw=0, zorder=1)
            for m in meths:
                big = m == "itriad"
                y = get(m)
                ax.plot(lv, y, "-", marker=MMARK[m], color=MCOL[m], lw=2.0 if big else 0.9, ms=5.5 if big else 3.5,
                        markeredgecolor="black" if big else "white", markeredgewidth=0.6 if big else 0.4,
                        zorder=5 if big else 3)
            if kind == "heldcorr":
                for m in ("raykar", "itriad"):
                    ax.plot(lv, get(m, "auc_V"), "--", color=MCOL[m], lw=1.1, marker="s", ms=3.8,
                            markerfacecolor="white", markeredgecolor=MCOL[m], zorder=4)
                ax.yaxis.tick_right()
            ax.set_xticks(lv)
            ax.set_xticklabels([f"{l:g}" for l in lv])
            figstyle.grid(ax, "y")
            if i == 0:
                ax.set_title(title, loc="left", multialignment="left")
            else:
                ax.set_xlabel(xl)
        for j in range(4):
            axes[i, j].set_ylim(*limits)
            if j in (1, 2):
                axes[i, j].tick_params(axis="y", labelleft=False)
        axes[i, 0].set_ylabel(rf"$\varepsilon_R={eR:g}$" + "\n" + "AUC")
    extra = [plt.matplotlib.patches.Patch(color=MCOL["itriad"], alpha=0.18, lw=0,
                                          label="TRIAD above the best baseline"),
             Line2D([], [], ls="--", color=INK, marker="s", ms=3.8, markerfacecolor="white", lw=1.1,
                    label=r"(d) AUC against held-out $V$")]
    legend_methods(fig, meths, (0.5, 0.045), 4, extra=extra)
    fig.subplots_adjust(left=0.1, right=0.935, top=0.9, bottom=0.2)
    save(fig, "fig_sensitivity")


# ------------------------------------------------------------------------------------------------ efficacy
def efficacy_forest():
    """Estimated manipulation efficacy per condition with participant-bootstrap 95% intervals; colour: design intent.
    MultiPhysio-HRC: open circles give the day-1 fit next to the full-protocol fit."""
    E = J("revision_extras.json")["efficacy"]
    fig = plt.figure(figsize=(W, 3.4))
    specs = [("mphrc_all", "(a) MultiPhysio-HRC, days 1–2", [0.165, 0.135, 0.30, 0.79]),
             ("wesad", "(b) WESAD", [0.665, 0.6, 0.255, 0.32]),
             ("sensecobot", "(c) SenseCobot", [0.665, 0.135, 0.255, 0.32])]
    for ds, title, rect in specs:
        ax = fig.add_axes(rect)
        items = sorted(E[ds].items(), key=lambda kv: -kv[1]["pi"])
        ax.axvline(0.5, color="#9A9A9A", lw=0.8, ls=(0, (4, 2)), zorder=1)
        for k, (c, v) in enumerate(items):
            col = INTENT[v["intent"]]
            if c in INDUSTRIAL:
                ax.axhspan(k - 0.45, k + 0.45, color=O["vermillion"], alpha=0.07, lw=0, zorder=0)
            ax.plot([v["lo"], v["hi"]], [k, k], color=col, lw=2.6, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.scatter(v["pi"], k, s=34, marker=INTENT_MARKER[v["intent"]], color=col, edgecolor="white", linewidth=0.5, zorder=4)
            ax.text(1.04, k, f"{v['pi']:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=TS - 0.5, color=INK)
            if ds == "mphrc_all" and c in E["mphrc"]:
                ax.scatter(E["mphrc"][c]["pi"], k, s=26, marker=INTENT_MARKER[v["intent"]], facecolor="white", edgecolor=col, linewidth=0.9, zorder=3)
            if c == "manual-task":
                ax.text(v["hi"] + 0.03, k, "coded as load", va="center", ha="left",
                        fontsize=TS - 0.25, color=O["vermillion"], linespacing=0.95)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([PRETTY.get(c, c) for c, _ in items], fontsize=TS)
        for t, (c, _) in zip(ax.get_yticklabels(), items):
            if c in INDUSTRIAL:
                t.set_fontweight("bold")
        ax.set_ylim(len(items) - 0.4, -0.6)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(axis="y", length=0)
        figstyle.grid(ax, "x")
        ax.set_title(title, loc="left")
        ax.text(1.04, -0.75, r"$\hat\pi_c$", transform=ax.get_yaxis_transform(), va="bottom", ha="left",
                fontsize=TS)
        if ds != "wesad":
            ax.set_xlabel(r"estimated efficacy $\hat\pi_c$")
        if ds == "mphrc_all":
            h = [Line2D([], [], ls="", marker="o", ms=5.5, color=INTENT[1], label="coded stressor / load"),
                 Line2D([], [], ls="", marker="s", ms=5.5, color=INTENT[0], label="designed calm"),
                 Line2D([], [], ls="", marker="D", ms=5.5, color=INTENT[-1], label="no design intent"),
                 Line2D([], [], ls="", marker="o", ms=5, markerfacecolor="white", markeredgecolor=INK,
                        label="day-1 fit")]
            ax.legend(handles=h, loc="upper left", handletextpad=0.3, labelspacing=0.4, borderaxespad=0.4)
    save(fig, "fig_pi")


# ------------------------------------------------------------------------------------------------ conditions
def conditions_rain():
    """Full MultiPhysio-HRC protocol. (a) Raincloud of STAI relative to the participant's own mean per condition
    (density, quartile box, sessions), with the share of sessions above the participant's median; (b) mean rated
    physical demand against mean relative STAI per condition, sized by sessions."""
    from scipy.stats import gaussian_kde
    from triad.evaluation import load_dataset
    import discriminant as Dm
    E = J("revision_extras.json")["efficacy"]["mphrc_all"]
    d = load_dataset("mphrc_all", questionnaires=Dm.QS)
    raw = load_dataset("mphrc_all", questionnaires=Dm.QS, per_subject_norm=False)
    qc, R = d.Qc["q_stai"], d.R["q_stai"]
    ph = raw.Q[:, raw.qnames.index("q_physical")]
    conds = [c for c in np.unique(d.cond) if (d.cond == c).sum() >= 20]  # VR job simulation: 8 sessions
    st = {}
    for c in conds:
        m = d.cond == c
        q = qc[m][np.isfinite(qc[m])]
        st[c] = dict(q=q, above=float(np.nanmean(R[m])), ph=float(np.nanmean(ph[m])), d=int(d.design[m][0]),
                     n=int(m.sum()))
    order = sorted(conds, key=lambda c: -E[c]["pi"])          # the order of the efficacy figure
    col = lambda c: INTENT[st[c]["d"]]
    fig = plt.figure(figsize=(W, 3.75))
    ax = fig.add_axes([0.164, 0.20, 0.346, 0.71])
    bx = fig.add_axes([0.675, 0.20, 0.309, 0.71])
    rng = np.random.default_rng(0)
    lim = np.ceil(max(np.abs(np.concatenate([st[c]["q"] for c in conds]))) / 5) * 5
    grid = np.linspace(-lim, lim, 300)
    for k, c in enumerate(order):
        s, cc = st[c], col(c)
        if c in INDUSTRIAL:
            ax.axhspan(k - 0.5, k + 0.5, color=O["vermillion"], alpha=0.07, lw=0, zorder=0)
        dens = gaussian_kde(s["q"])(grid)
        dens = 0.42 * dens / dens.max()
        ax.fill_between(grid, k - dens, k, color=cc, alpha=0.30, lw=0, zorder=2)
        ax.plot(grid, k - dens, color=cc, lw=0.8, zorder=3)
        q1, med, q3 = np.percentile(s["q"], [25, 50, 75])
        ax.add_patch(Rectangle((q1, k + 0.04), q3 - q1, 0.13, fc="white", ec=cc, lw=0.9, zorder=4))
        ax.plot([med, med], [k + 0.04, k + 0.17], color=cc, lw=1.6, zorder=5)
        ax.scatter(s["q"], k + 0.3 + rng.uniform(-0.07, 0.07, len(s["q"])), s=3, color=cc, alpha=0.45, lw=0, zorder=2)
        ax.text(1.03, k, f"{100 * s['above']:.0f}%", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=TS - 0.5, color=INK, weight="bold" if c in INDUSTRIAL else "normal")
    ax.axvline(0, color="#9A9A9A", lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([PRETTY[c] for c in order], fontsize=TS)
    for t, c in zip(ax.get_yticklabels(), order):
        if c in INDUSTRIAL:
            t.set_fontweight("bold")
    ax.set_ylim(len(order) - 0.45, -0.75)
    ax.set_xlim(-lim, lim)
    ax.tick_params(axis="y", length=0)
    figstyle.grid(ax, "x")
    ax.set_xlabel("STAI relative to the participant's own mean")
    ax.set_title("(a) Anxiety reported after each condition", loc="left")
    ax.text(1.03, -0.62, "Above own\nmedian", transform=ax.get_yaxis_transform(), va="bottom", ha="left",
            fontsize=TS - 0.25, color=INK, linespacing=0.95)
    # (b) quadrant map
    bx.add_patch(Rectangle((1.75, -6), 3.0, 6, color=O["vermillion"], alpha=0.07, lw=0, zorder=0))
    bx.text(4.48, -5.05, "higher demand\nbelow-usual anxiety", ha="right", va="center", fontsize=TS - 0.25,
            color=O["vermillion"], linespacing=0.95)
    bx.axhline(0, color="#9A9A9A", lw=0.8, ls=(0, (4, 2)), zorder=1)
    off = {"manual-task": (-0.12, -0.75, "right"), "cobot-task": (0.22, 1.12, "left"), "vr-plank": (0.0, -0.75, "center"),
           "mat": (0.12, 0.0, "left"), "stroophard": (0.12, -0.25, "left"), "stroopeasy": (0.12, 0.0, "left"),
           "hanoi": (0.12, -0.35, "left"), "rest": (0.12, -0.45, "left"), "meditation": (0.1, 0.4, "left"),
           "n-back": (0.12, 0.0, "left")}
    for c in conds:
        s, cc, big = st[c], col(c), c in INDUSTRIAL
        y = float(np.mean(s["q"]))
        bx.scatter(s["ph"], y, marker=INTENT_MARKER[s["d"]], s=0.55 * s["n"] + 20, color=cc, alpha=0.9, edgecolor="black" if big else "white",
                   linewidth=0.8 if big else 0.5, zorder=3)
        dx, dy, ha = off.get(c, (0.12, 0.0, "left"))
        bx.text(s["ph"] + dx, y + dy, PRETTY[c], fontsize=TS - 0.5, ha=ha, va="center",
                fontweight="bold" if big else "normal", zorder=4)
    bx.set_xlim(0, 4.6)
    bx.set_ylim(-6, 8)
    figstyle.grid(bx)
    bx.set_xlabel("mean rated physical demand")
    bx.set_ylabel("mean relative STAI")
    bx.set_title("(b) Physical demand against anxiety", loc="left")
    h = [Line2D([], [], ls="", marker="o", ms=5.5, color=INTENT[1], label="coded stressor / load"),
         Line2D([], [], ls="", marker="s", ms=5.5, color=INTENT[0], label="designed calm")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.0), handletextpad=0.3)
    save(fig, "fig3_conditions")


FIGS = dict(cross=cross, ni=noninferiority, heldout=heldout_matrix, validity=validity_shift, semi=semi_strips,
            sensitivity=sensitivity_grid, efficacy=efficacy_forest, conditions=conditions_rain)

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
        print("written", name)
