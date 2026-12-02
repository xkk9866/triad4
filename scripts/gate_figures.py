"""Figures of the GATE paper (paper_gate/figures/*.pdf)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RES = os.path.join(ROOT, "results", "gate")
OUT = os.path.join(ROOT, "paper_gate", "figures")
BASE = ["Cond", "Report", "CoNAL", "WeaSEL", "SOP", "GeoCrowdNet", "MaDL", "CCC", "Annot-Mix", "GroupDRO"]
EXTRA = ["GeoCrowdNet-C", "CoNAL-C", "CCC-C"]   # information-matched variants (condition-level annotators)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
C_GATE, C_GREY, C_BLUE, C_RED = "#c0392b", "#7f8c8d", "#2c6fbb", "#c0392b"


def fig_synth():
    r = json.load(open(os.path.join(RES, "synth_fmnist.json")))
    gam, fails, sig = [0.0, 0.5, 1.0, 2.0], [0, 1, 2], [0.5, 1.0, 2.0]
    fig, ax = plt.subplots(1, 3, figsize=(6.75, 1.9), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    # (a) GATE minus best baseline, averaged over report noise
    M = np.zeros((len(fails), len(gam)))
    for i, f in enumerate(fails):
        for j, g in enumerate(gam):
            d = []
            for s in sig:
                v = r[f"g{g}_f{f}_s{s}"]
                d.append(v["GATE"]["auc"] - max(v[m]["auc"] for m in BASE))
            M[i, j] = np.mean(d)
    lim = np.abs(M).max()
    im = ax[0].imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
    for i in range(len(fails)):
        for j in range(len(gam)):
            ax[0].text(j, i, f"{M[i, j]:+.3f}".replace("-", "−"), ha="center", va="center", fontsize=7)
    ax[0].set_xticks(range(len(gam)), [str(g) for g in gam])
    ax[0].set_yticks(range(len(fails)), [str(f) for f in fails])
    ax[0].set_xlabel("task signature $\\gamma$")
    ax[0].set_ylabel("failed stressors $F$")
    ax[0].set_title("(a) GATE $-$ best baseline (AUC)", fontsize=8)
    plt.colorbar(im, ax=ax[0], fraction=0.05, pad=0.03)
    # (b) AUC vs signature with two failed stressors, sigma = 1
    for m, col, lw in [("Cond", C_GREY, 0.8), ("Report", "#95a5a6", 0.8), ("GeoCrowdNet", C_BLUE, 0.8),
                       ("CCC", "#8e44ad", 0.8), ("MaDL", "#16a085", 0.8), ("GATE", C_GATE, 1.6)]:
        y = [r[f"g{g}_f2_s1.0"][m]["auc"] for g in gam]
        ax[1].plot(gam, y, marker="o", ms=2.5, color=col, lw=lw, label=m)
    y = [r[f"g{g}_f2_s1.0"]["Oracle"]["auc"] for g in gam]
    ax[1].plot(gam, y, ls=":", color="k", lw=0.8, label="oracle")
    ax[1].set_xlabel("task signature $\\gamma$")
    ax[1].set_ylabel("AUC (true state)")
    ax[1].set_title("(b) two failed stressors, $\\sigma=1$", fontsize=8)
    ax[1].legend(fontsize=5.5, frameon=False, ncol=2, loc="lower left")
    # (c) efficacy recovery
    pis = np.array([r[f"g1.0_f2_s1.0"]["GATE"]["pi_hat"]])[0]
    true = np.array([0.10, 0.15, 0.20, 0.10, 0.10, 0.10, 0.80, 0.85])
    xs = np.arange(8)
    ax[2].bar(xs - 0.18, true, 0.36, color="#bdc3c7", label="true $\\pi_c$")
    ax[2].bar(xs + 0.18, pis, 0.36, color=C_GATE, label="GATE $\\hat\\pi_c$")
    ax[2].set_xticks(xs, ["c1", "c2", "c3", "c4", "s1*", "s2*", "s3", "s4"])
    ax[2].set_ylim(0, 1)
    ax[2].set_title("(c) efficacies ($\\gamma=1$, $F=2$; * failed)", fontsize=8)
    ax[2].legend(fontsize=6, frameon=False)
    for a in ax[1:]:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "synth.pdf"))


def fig_mphrc():
    from gate_real import get_data
    d = get_data("mphrc_all")
    conds = list(np.unique(d.cond))
    pi = np.load(os.path.join(RES, "real", "mphrc_all", "q_stai", "GATE_pi.npy"))
    intent = np.array([int(np.round(np.median(d.design[d.cond == c]))) for c in conds])
    v = json.load(open(os.path.join(RES, "validity.json")))["mphrc_all"]
    fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.0), gridspec_kw=dict(width_ratios=[1.5, 1]))
    order = np.argsort(pi)
    names = {"cobot-task": "cobot task", "manual-task": "manual task", "vr-plank": "VR plank", "vr-job-sim": "VR job",
             "stroopeasy": "Stroop easy", "stroophard": "Stroop hard", "n-back": "N-back", "mat": "arithmetic",
             "hanoi": "Hanoi", "rest": "rest", "meditation": "meditation"}
    cols = [C_RED if intent[k] == 1 else C_BLUE for k in order]
    ax[0].barh(range(len(order)), pi[order], color=cols)
    ax[0].set_yticks(range(len(order)), [names.get(conds[k], conds[k]) for k in order])
    ax[0].set_xlabel("estimated efficacy $\\hat\\pi_c$ (STAI)")
    ax[0].set_title("(a) MultiPhysio-HRC: stressors (red), controls (blue)", fontsize=8)
    ax[0].set_xlim(0, 1)
    pts = {m: (v[m]["disc"], v[m]["conv"]) for m in BASE + EXTRA + ["GATE"] if m in v}
    groups = []                       # merge labels of points closer than 0.03 in both coordinates
    for m, (x, y) in pts.items():
        for gr in groups:
            gx, gy = pts[gr[0]]
            if abs(gx - x) < 0.03 and abs(gy - y) < 0.03:
                gr.append(m)
                break
        else:
            groups.append([m])
    for gr in groups:
        for m in gr:
            x, y = pts[m]
            ax[1].scatter(x, y, s=28 if m == "GATE" else 12, color=C_GATE if m == "GATE" else C_GREY, zorder=3)
        x, y = pts[gr[0]]
        off = {"CoNAL-C": (3, 4), "GeoCrowdNet-C": (-4, 6)}.get(gr[0], (3, -7 if len(gr) > 1 else 2))
        ha = "right" if gr[0] == "GeoCrowdNet-C" else "left"
        ax[1].annotate(", ".join(gr), (x, y), fontsize=5.2, xytext=off, textcoords="offset points", ha=ha)
    ax[1].axvline(0, color="k", lw=0.4)
    ax[1].set_xlabel("loading on physical demand")
    ax[1].set_ylabel("convergent validity")
    ax[1].set_title("(b) what each detector measures", fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "mphrc.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_synth()
    fig_mphrc()
