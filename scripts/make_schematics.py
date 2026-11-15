"""Vector schematics for Figure 1 (teaser) and Figure 4 (held-out-view protocol).

Every label is typeset text (no generated imagery), so the figures are legible at any zoom and can be checked against
the paper.  Numbers in Figure 4(b,c) are read from the paper's tables:
  (b) design--report disagreement on the primary questionnaire (Table 'byproducts', column Agree.)
  (c) held-out NASA-TLX AUC on the full MultiPhysio-HRC protocol, mean over LR / HGB / RF (Table 'heldout').
    python scripts/make_schematics.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})

COL = dict(C="#E8873A", Q="#3A9E6F", X="#3A72C4", S="#8A5CC2", T="#B03A48", grey="#666666", light="#F4F4F4")


def box(ax, x, y, w, h, text="", fc="white", ec="#333333", lw=1.0, fs=9, color="black", r=0.02, weight="normal", ha="center", style="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.01
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, style=style, wrap=True)


def node(ax, x, y, label, col, r=0.032, fs=11):
    """A circle of radius r (in axes-height units), corrected for the axes' aspect ratio."""
    bb = ax.get_position()
    W, H = ax.figure.get_size_inches()
    ratio = (bb.height * H) / (bb.width * W)
    ax.add_patch(Ellipse((x, y), 2 * r * ratio, 2 * r, fc=col, ec="white", lw=1.2, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=4)


def arrow(ax, x0, y0, x1, y1, col="#333333", lw=1.2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=col, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=2))


def panel(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.005, 0.005), 0.99, 0.99, boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec="#999999", lw=0.8))
    ax.text(0.03, 0.93, title, ha="left", va="center", fontsize=10, weight="bold")


def cross(ax, x, y, s=0.025, col=COL["T"]):
    ax.plot([x - s, x + s], [y - s, y + s], color=col, lw=2.2)
    ax.plot([x - s, x + s], [y + s, y - s], color=col, lw=2.2)


# ----------------------------------------------------------------------------------------------- Figure 1
def teaser():
    fig = plt.figure(figsize=(12.0, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35], hspace=0.08, wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)
    # (a) train on the design
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "(a) Train on the design condition")
    node(ax, 0.12, 0.55, "C", COL["C"], r=0.07)
    ax.text(0.12, 0.38, "Stroop, TSST,\nrest, ...", ha="center", va="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.16, 0.55, 0.38, 0.55)
    box(ax, 0.38, 0.45, 0.24, 0.2, "detector", fc="#FFF4E0")
    arrow(ax, 0.62, 0.55, 0.70, 0.55)
    ax.text(0.84, 0.55, "learns the task,\nnot the state", ha="center", va="center", fontsize=8.5, color=COL["T"])
    ax.text(0.5, 0.13, "Experimenter intent is treated as truth;\ndesign and report disagree on 13-45% of sessions.", ha="center", va="center", fontsize=8, style="italic")
    # (b) train on the report
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "(b) Train on the self-report")
    node(ax, 0.12, 0.55, "Q", COL["Q"], r=0.07)
    ax.text(0.12, 0.38, "STAI, NASA-TLX,\nSAM, ...", ha="center", va="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.16, 0.55, 0.38, 0.55)
    box(ax, 0.38, 0.45, 0.24, 0.2, "detector", fc="#E8F5EE")
    arrow(ax, 0.62, 0.55, 0.70, 0.55)
    ax.text(0.84, 0.55, "fits the report's\nnoise", ha="center", va="center", fontsize=8.5, color=COL["T"])
    ax.text(0.5, 0.13, "The questionnaire is treated as truth, including\nperson-specific baselines and response styles.", ha="center", va="center", fontsize=8, style="italic")
    # (c) unconstrained fusion
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "(c) Unconstrained three-view fusion")
    node(ax, 0.10, 0.68, "C", COL["C"], r=0.06); node(ax, 0.10, 0.42, "Q", COL["Q"], r=0.06); node(ax, 0.24, 0.55, "X", COL["X"], r=0.06)
    arrow(ax, 0.14, 0.64, 0.40, 0.57); arrow(ax, 0.14, 0.46, 0.40, 0.53); arrow(ax, 0.28, 0.55, 0.40, 0.55)
    box(ax, 0.40, 0.45, 0.2, 0.2, "EM", fc=COL["light"])
    arrow(ax, 0.60, 0.55, 0.68, 0.55)
    cross(ax, 0.71, 0.66, s=0.02); ax.text(0.745, 0.66, "sitting vs.\nmoving", va="center", fontsize=8.5)
    cross(ax, 0.71, 0.42, s=0.02); ax.text(0.745, 0.42, "day 1 vs.\nday 2", va="center", fontsize=8.5)
    ax.text(0.5, 0.13, "A rich physiological classifier can converge to a\npartition unrelated to the construct.", ha="center", va="center", fontsize=8, style="italic")
    # (d) TRIAD
    ax = fig.add_subplot(gs[1, :]); panel(ax, "(d) TRIAD: three views of one latent state")
    ax.text(0.33, 0.93, "C: instrument.  Q: person-anchored measurement.  X: cross-fitted, constrained measurement.",
            ha="left", va="center", fontsize=8.5, color=COL["grey"])
    # graphical model
    node(ax, 0.07, 0.55, "C", COL["C"], r=0.06, fs=13)
    node(ax, 0.22, 0.55, "S", COL["S"], r=0.06, fs=13)
    node(ax, 0.37, 0.72, "Q", COL["Q"], r=0.06, fs=13)
    node(ax, 0.37, 0.36, "X", COL["X"], r=0.06, fs=13)
    arrow(ax, 0.095, 0.55, 0.195, 0.55, lw=1.6); ax.text(0.145, 0.60, r"$\pi_c$", ha="center", fontsize=11)
    ax.text(0.145, 0.46, "induces", ha="center", fontsize=8, color=COL["grey"])
    arrow(ax, 0.24, 0.59, 0.35, 0.69, lw=1.6); arrow(ax, 0.24, 0.51, 0.35, 0.39, lw=1.6)
    ax.text(0.26, 0.71, r"$\alpha_i+\beta s$", fontsize=10, ha="right")
    ax.text(0.27, 0.35, r"$f_\theta$", fontsize=10, ha="right")
    ax.text(0.07, 0.40, "design\ncondition", ha="center", fontsize=8, color=COL["grey"])
    ax.text(0.43, 0.72, "self-report", va="center", fontsize=8, color=COL["grey"])
    ax.text(0.43, 0.36, "physiology", va="center", fontsize=8, color=COL["grey"])
    ax.text(0.22, 0.42, "latent\nstate", ha="center", fontsize=8, color=COL["grey"])
    # inference box
    box(ax, 0.52, 0.12, 0.25, 0.72, "", fc="#FAFAFA", ec="#BBBBBB")
    ax.text(0.645, 0.79, "Constrained EM", ha="center", fontsize=9.5, weight="bold")
    steps = [("E-step: sum the log-odds of C, Q, X", "#E8F5EE"),
             ("M-step: closed forms for " + r"$\pi_c,\alpha_i,\beta,\sigma$", "#E8F5EE"),
             ("X enters out-of-fold (cross-fitting)", "#E6EEF9"),
             ("Report-validity constraint: a\nsweep may not raise disagreement\nwith the reports by more than " + r"$\delta$", "#FBE9EB")]
    yy = [0.66, 0.54, 0.42, 0.22]
    hh = [0.09, 0.09, 0.09, 0.15]
    for (t, c), y0, h0 in zip(steps, yy, hh):
        box(ax, 0.535, y0, 0.22, h0, t, fc=c, ec="#CCCCCC", fs=8)
    arrow(ax, 0.42, 0.55, 0.52, 0.55, lw=1.4)
    arrow(ax, 0.77, 0.55, 0.81, 0.55, lw=1.4)
    # outputs
    ax.text(0.895, 0.83, "Returned without\na gold standard", fontsize=9, weight="bold", ha="center")
    outs = [("posterior " + r"$\gamma$" + " + deployed detector", "#F1ECF8"), ("efficacy " + r"$\hat\pi_c$" + " per condition", "#FFF4E0"),
            ("report and design noise rates", "#E8F5EE"), ("AUC ceiling per noisy label", "#FBE9EB"),
            ("held-out-view evaluation", "#E6EEF9")]
    for k, (t, c) in enumerate(outs):
        box(ax, 0.81, 0.62 - 0.12 * k, 0.175, 0.09, t, fc=c, ec="#CCCCCC", fs=8)
    fig.savefig(os.path.join(FIG, "fig_teaser.pdf"))
    fig.savefig(os.path.join(FIG, "fig_teaser.png"), dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- Figure 4
def protocol():
    fig = plt.figure(figsize=(12.0, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.08, wspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)
    # (a) inputs
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "(a) What every method sees")
    items = [("C", COL["C"], "design condition of each session"), ("Q", COL["Q"], "one primary questionnaire"), ("X", COL["X"], "physiological features or raw signals")]
    for k, (l, c, t) in enumerate(items):
        node(ax, 0.10, 0.72 - 0.19 * k, l, c, r=0.06)
        ax.text(0.17, 0.72 - 0.19 * k, t, va="center", fontsize=9)
    ax.text(0.5, 0.12, "TRIAD and every baseline receive identical inputs;\nonly the use of the two labels differs.", ha="center", va="center", fontsize=8, style="italic")
    # (b) disagreement
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "(b) Design and report disagree")
    rows = [("SenseCobot", 13), ("WESAD", 25), ("MultiPhysio-HRC, day 1", 36), ("MultiPhysio-HRC, day 1+2", 45)]
    for k, (n, v) in enumerate(rows):
        y = 0.72 - 0.15 * k
        ax.text(0.04, y, n, va="center", fontsize=8.5)
        ax.add_patch(FancyBboxPatch((0.47, y - 0.04), 0.42 * v / 50, 0.08, boxstyle="round,pad=0,rounding_size=0.01", fc=COL["T"], ec="none", alpha=0.75))
        ax.text(0.47 + 0.42 * v / 50 + 0.015, y, f"{v}%", va="center", fontsize=9, weight="bold")
    ax.text(0.5, 0.10, "Share of sessions whose design label differs from the\nparticipant-median split of the primary questionnaire.", ha="center", va="center", fontsize=8, style="italic")
    # (c) failed manipulation
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "(c) When a manipulation fails")
    vals = [("design-only (B1)", 0.49), ("two-head (B4)", 0.52), ("report-only (B2)", 0.64), ("TRIAD", 0.68)]
    for k, (n, v) in enumerate(vals):
        y = 0.72 - 0.14 * k
        ax.text(0.04, y, n, va="center", fontsize=8.5, weight="bold" if n == "TRIAD" else "normal")
        x0 = 0.42
        ax.add_patch(FancyBboxPatch((x0, y - 0.04), (v - 0.4) * 1.6, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                                    fc=COL["S"] if n == "TRIAD" else "#AAAAAA", ec="none"))
        ax.text(x0 + (v - 0.4) * 1.6 + 0.015, y, f"{v:.2f}", va="center", fontsize=9)
    xc = 0.42 + 0.1 * 1.6
    ax.plot([xc, xc], [0.24, 0.80], ls="--", color=COL["T"], lw=1)
    ax.text(xc, 0.83, "chance", ha="center", fontsize=7.5, color=COL["T"])
    ax.text(0.5, 0.10, "AUC against held-out NASA-TLX, full MultiPhysio-HRC protocol\n(industrial tasks designed as stressors; mean of LR, HGB, RF).", ha="center", va="center", fontsize=8, style="italic")
    # (d) protocol
    ax = fig.add_subplot(gs[1, :]); panel(ax, "(d) Held-out-view protocol")
    node(ax, 0.06, 0.70, "C", COL["C"], r=0.055); node(ax, 0.06, 0.52, "Q", COL["Q"], r=0.055); node(ax, 0.06, 0.34, "X", COL["X"], r=0.055)
    box(ax, 0.16, 0.42, 0.17, 0.22, "train every method\n(TRIAD and B1-B8)", fc=COL["light"], fs=8.5)
    for y in (0.70, 0.52, 0.34):
        arrow(ax, 0.085, y, 0.16, 0.53)
    arrow(ax, 0.33, 0.53, 0.40, 0.53, lw=1.4)
    box(ax, 0.40, 0.42, 0.17, 0.22, "scores of the held-out\nparticipant (LOSO)", fc=COL["light"], fs=8.5)
    arrow(ax, 0.57, 0.53, 0.645, 0.53, lw=1.4)
    node(ax, 0.68, 0.53, "Q*", "#2E7D6B", r=0.065, fs=10)
    ax.text(0.68, 0.43, "a second questionnaire from the same\nsession that no method was trained on", ha="center", va="top", fontsize=7.5, color=COL["grey"])
    arrow(ax, 0.715, 0.53, 0.79, 0.53, lw=1.4)
    box(ax, 0.79, 0.32, 0.19, 0.42, "", fc="#F1ECF8", ec="#CCCCCC")
    ax.text(0.885, 0.67, "AUC against Q*", ha="center", fontsize=9, weight="bold")
    ax.text(0.885, 0.50, "ranks methods as the latent\nstate would, attenuated by "+r"$\kappa_{Q^*}$" + ",\nonly if Q* is conditionally\nindependent of X given S", ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.10, "No method is judged by its own training target. The premise Q* " + r"$\perp$" + " X | S can fail when the two questionnaires share error that is "
            "itself physiological;\nthe semi-synthetic sensitivity analysis quantifies how the ranking degrades in that case.", ha="center", va="center", fontsize=8, style="italic")
    fig.savefig(os.path.join(FIG, "fig_protocol.pdf"))
    fig.savefig(os.path.join(FIG, "fig_protocol.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    teaser()
    protocol()
    print("saved", FIG)
