"""One visual style for every data figure of the paper: Times New Roman text, STIX mathematics, Okabe-Ito colour-blind-safe palette,
closed axes frames, a light dashed grid on the value axes only, frameless legends and one set of font sizes."""
import matplotlib

# Okabe & Ito (2008) palette; each meaning keeps its colour in every figure
OKABE = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
             vermillion="#D55E00", purple="#CC79A7", black="#000000", grey="#7F7F7F")
ROLE = dict(design=OKABE["orange"], report=OKABE["green"], physiology=OKABE["blue"], state=OKABE["purple"],
            triad=OKABE["purple"], fail=OKABE["vermillion"], neutral=OKABE["grey"])
FONT = "Times New Roman"
TITLE_PT = 9
TITLE_COLOR = "#000000"
SIZE = 9          # base label size
TICK = 8          # tick labels, legends, annotations
GRID = dict(color="#D6DADC", linestyle="--", linewidth=0.4)


def apply():
    matplotlib.rcParams.update({
        "font.family": FONT,
        "mathtext.fontset": "stix",
        "font.size": SIZE,
        "axes.titlesize": TITLE_PT,
        "axes.titlecolor": TITLE_COLOR,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelweight": "normal",
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#38464C",
        "ytick.color": "#38464C",
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#333333",
        "axes.grid": False,
        "grid.color": GRID["color"],
        "grid.linestyle": GRID["linestyle"],
        "grid.linewidth": GRID["linewidth"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def grid(ax, axis="both"):
    """Light dashed grid on the value axis (or axes) only, drawn below the data."""
    ax.grid(True, axis=axis, **GRID)
    ax.set_axisbelow(True)


def illustrate_headings(fig):
    """Use a fine ink frame, dotted guides and brush marks behind existing headings."""
    import re
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_edgecolor("#647275")
            spine.set_capstyle("round")
            spine.set_joinstyle("round")
        for guide in [*ax.get_xgridlines(), *ax.get_ygridlines()]:
            guide.set_linestyle((0, (1.0, 3.2)))
            guide.set_dash_capstyle("round")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # A broad, warm stroke with slightly uneven ends. Its size follows the text
    # at print resolution; the original editable type is drawn above it.
    brush = Path([(0, .06), (.28, -.02), (.67, .04), (.96, 0),
                  (1, .8), (.75, .86), (.29, 1.04), (.02, .91), (0, .06)],
                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
                  Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY])

    def mark(text, fragment, container, zorder):
        bbox = text.get_window_extent(renderer)
        width, height, descent = renderer.get_text_width_height_descent(
            fragment, text.get_fontproperties(), ismath=False)
        pad = fig.dpi / 120
        bottom = bbox.y1 - height - pad
        origin, corner = fig.transFigure.inverted().transform(
            [(bbox.x0-pad, bottom), (bbox.x0+width+pad, bottom+.86*(height+descent))])
        pose = Affine2D().scale(*(corner-origin)).translate(*origin)
        patch = PathPatch(brush, transform=pose+fig.transFigure, facecolor="#F9E6BD",
                          linewidth=0, clip_on=False, zorder=zorder)
        patch.set_in_layout(False)
        container.add_artist(patch)

    for ax in fig.axes:
        title = ax._left_title
        match = re.match(r"\([a-z]\)", title.get_text())
        if match:
            mark(title, match.group(), ax, title.get_zorder()-.1)
    for legend in fig.legends:
        title = legend.get_title()
        if title.get_text():
            mark(title, title.get_text(), fig, legend.get_zorder()-.1)
