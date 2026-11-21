"""One visual style for every figure of the paper: Times New Roman, Okabe-Ito colour-blind-safe palette,
closed axes frames, one light dashed grid, one set of font sizes."""
import matplotlib

# Okabe & Ito (2008) palette; each meaning keeps its colour in every figure
OKABE = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
             vermillion="#D55E00", purple="#CC79A7", black="#000000", grey="#7F7F7F")
ROLE = dict(design=OKABE["orange"], report=OKABE["green"], physiology=OKABE["blue"], state=OKABE["purple"],
            triad=OKABE["purple"], fail=OKABE["vermillion"], neutral=OKABE["grey"])
FONT = "Times New Roman"
SIZE = 9


def apply():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT, "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": SIZE,
        "axes.titlesize": SIZE + 1,
        "axes.labelsize": SIZE,
        "xtick.labelsize": SIZE - 1,
        "ytick.labelsize": SIZE - 1,
        "legend.fontsize": SIZE - 1,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.grid": False,
        "grid.color": "#BBBBBB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def grid(ax):
    ax.grid(True, color="#BBBBBB", linestyle="--", linewidth=0.4)
    ax.set_axisbelow(True)
