"""Editable SVG artwork for the revised manuscript, including embedded illustration assets.

Figure 1 (double column): the entry point -- two labels of the same session disagree, and a detector trained on the
design condition learns the physical demand of the tasks.  Figure 2 (double column): the motivation, the three new
elements and the flow of TRIAD, with real inputs and outputs of participant S1037 of MultiPhysio-HRC.

Every number is read from the result files: results/runs (LOSO scores), results/discriminant.json, the processed
features and questionnaires.  Main-figure text is measured with Times New Roman font metrics and an overflow raises an error.

    python scripts/figures_svg.py   -> paper/figures/fig1_problem.{svg,pdf,png}, fig2_method.{svg,pdf,png}
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from PIL import ImageFont
from scipy.special import expit

FIG = os.path.join(ROOT, "paper", "figures")
FONT = {(False, False): "C:/Windows/Fonts/times.ttf", (True, False): "C:/Windows/Fonts/timesbd.ttf",
        (False, True): "C:/Windows/Fonts/timesi.ttf", (True, True): "C:/Windows/Fonts/timesbi.ttf"}
_FC = {}

# Nature-style semantic colours: darker strokes, light fills
COL = dict(C="#C0601A", Cf="#FAE3CC", Cm="#E39A55", Q="#17784A", Qf="#D9EFE2", Qm="#4FAA7E", X="#1A5C9C", Xf="#DCE8F5",
           Xm="#6C9DCF", S="#8E3479", Sf="#F1DCEB", Sm="#C27BB0", R="#BE2D28", ink="#1E1E1E", mid="#4F4F4F",
           soft="#8A8A8A", line="#BFBFBF", band="#F0F0F0", panel="#F9F9F9")


def width(s, size, bold=False, italic=False):
    key = (bold, italic, size)
    if key not in _FC:
        _FC[key] = ImageFont.truetype(FONT[(bold, italic)], size)
    return _FC[key].getlength(s)


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []
        self.defs = []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=28, bold=False, italic=False, color=None, anchor="start", maxw=None, rotate=0):
        if maxw is not None:
            w = width(s, size, bold, italic)
            if w > maxw + 0.5:
                raise ValueError(f"text overflow ({w:.0f} > {maxw:.0f}): {s!r}")
        fw = "bold" if bold else "normal"
        st = "italic" if italic else "normal"
        s2 = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", " ")  # keep every space
        tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Times New Roman" font-size="{size}" font-weight="{fw}" '
                 f'font-style="{st}" fill="{color or COL["ink"]}" text-anchor="{anchor}"{tr}>{s2}</text>')

    def rich(self, x, y, parts, size=28, color=None, anchor="start", maxw=None):
        """parts: list of (text, style) with style in {'', 'b', 'i', 'bi', 'sub', 'subi', 'hat'}; 'hat' draws a circumflex
        above the italic glyph.  Returns the total width."""
        segs, total = [], 0.0
        for t, st in parts:
            sz = size * 0.68 if st.startswith("sub") else size
            b, it = "b" in st and not st.startswith("sub"), ("i" in st)
            w = width(t, sz, b, it)
            segs.append((t, st, sz, b, it, w))
            total += w
        if maxw is not None and total > maxw + 0.5:
            raise ValueError(f"rich text overflow ({total:.0f} > {maxw:.0f}): {''.join(p[0] for p in parts)!r}")
        x0 = x - total / 2 if anchor == "middle" else (x - total if anchor == "end" else x)
        cx = x0
        for t, st, sz, b, it, w in segs:
            dy = size * 0.28 if st.startswith("sub") else 0
            self.text(cx, y + dy, t, sz, b, it, color)
            if "hat" in st:
                hx, hy = cx + w * 0.55, y - size * 0.72
                self.add(f'<path d="M{hx - size * 0.17:.1f},{hy + size * 0.1:.1f} L{hx:.1f},{hy - size * 0.05:.1f} '
                         f'L{hx + size * 0.17:.1f},{hy + size * 0.1:.1f}" fill="none" stroke="{color or COL["ink"]}" '
                         f'stroke-width="{size * 0.06:.1f}" stroke-linejoin="round"/>')
            cx += w
        return total

    def card(self, x, y, w, h, stroke, fill, r=14, sw=2.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}"{d}/>')

    def rect(self, x, y, w, h, fill, stroke="none", sw=0, r=0, op=1.0):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}" opacity="{op}"/>')

    def circle(self, x, y, r, stroke, fill, sw=3):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, pts, color, sw=3, dash=None, arrow=True, op=1.0):
        mid = self.marker(color) if arrow else None
        d = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{mid})"' if arrow else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" '
                 f'stroke-linecap="round" opacity="{op}"{da}{mk}/>')

    def path(self, d, fill="none", stroke="none", sw=0, op=1.0, extra=""):
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" '
                 f'stroke-linecap="round" opacity="{op}" {extra}/>')

    def marker(self, color):
        mid = "ah" + color.strip("#")
        if mid not in "".join(self.defs):
            self.defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" '
                             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
        return mid

    def icon(self, name, x, y, w=None, h=None, tile=None):
        """Embed an icon of paper/figures/assets (cropped to its visible area) at (x, y), keeping its aspect ratio;
        give w or h.  Returns the (w, h) used."""
        import base64
        import io
        from PIL import Image
        im = Image.open(os.path.join(FIG, "assets", name + ".png")).convert("RGBA")
        if tile is not None:
            column, row = tile
            cell_w, cell_h = im.width // 3, im.height // 2
            im = im.crop((column * cell_w, row * cell_h, (column + 1) * cell_w, (row + 1) * cell_h))
        im = im.crop(im.getchannel("A").getbbox())
        ar = im.width / im.height
        w, h = (w, w / ar) if w is not None else (h * ar, h)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        self.add(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="xMidYMid meet" '
                 f'href="data:image/png;base64,{b64}"/>')
        return w, h

    def icon_person(self, x, y, color, filled):
        """A small participant glyph centred at x with its feet at y."""
        self.circle(x, y - 34, 8, color, color if filled else "white", 2.2)
        self.path(f"M{x - 13},{y} Q{x - 13},{y - 22} {x},{y - 22} Q{x + 13},{y - 22} {x + 13},{y} Z",
                  fill=color if filled else "white", stroke=color, sw=2.2)

    def cross(self, x, y, r, color, sw=7):
        self.path(f"M{x - r},{y - r} L{x + r},{y + r} M{x + r},{y - r} L{x - r},{y + r}", stroke=color, sw=sw)

    def check(self, x, y, r, color, sw=6):
        self.path(f"M{x - r},{y} L{x - r * 0.3},{y + r * 0.7} L{x + r},{y - r * 0.8}", stroke=color, sw=sw)

    def number(self, x, y, k, r=19, color="#6E6E6E"):
        self.circle(x, y, r, color, color, 0)
        self.text(x, y + r * 0.42, str(k), int(r * 1.25), True, False, "white", "middle")

    def node(self, x, y, r, letter, key, sub=None):
        self.circle(x, y, r, COL[key], COL[key + "f"], 3.4)
        self.text(x, y + r * 0.36, letter, int(r * 1.0), True, True, COL[key], "middle")
        if sub:
            for k, s in enumerate(sub):
                self.text(x, y + r + 30 + 28 * k, s, 25, False, False, COL["mid"], "middle")

    def save(self, name):
        body = "\n".join(self.el)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
               f'<defs>{"".join(self.defs)}</defs>\n<rect width="{self.w}" height="{self.h}" fill="white"/>\n{body}\n</svg>\n')
        p = os.path.join(FIG, name)
        open(p + ".svg", "w", encoding="utf-8").write(svg)
        import cairosvg
        data = svg.encode("utf-8")
        open(p + ".pdf", "wb").write(cairosvg.svg2pdf(bytestring=data))
        open(p + ".png", "wb").write(cairosvg.svg2png(bytestring=data, output_width=3840))
        return p


# ------------------------------------------------------------------------------------------------ illustrations
def worker(g, x, y, s=1.0, shirt="#3E78B2", strained=False, lifting=False):
    """A flat vector worker; (x, y) is the base of the torso centre, s a scale."""
    skin, hair, pants, glove = "#F0C7A0", "#2B2B2B", "#4A4F57", "#9AA0A6"
    if lifting:  # bent torso carrying a box
        g.path(f"M{x - 34 * s},{y + 60 * s} L{x - 30 * s},{y + 118 * s} M{x + 6 * s},{y + 60 * s} L{x + 22 * s},{y + 118 * s}",
               stroke=pants, sw=22 * s)
        g.path(f"M{x - 52 * s},{y + 66 * s} Q{x - 40 * s},{y - 14 * s} {x + 26 * s},{y - 30 * s} L{x + 40 * s},{y + 6 * s} "
               f"Q{x - 8 * s},{y + 20 * s} {x + 14 * s},{y + 70 * s} Z", fill=shirt)
        g.circle(x + 52 * s, y - 46 * s, 25 * s, skin, skin, 0)
        g.path(f"M{x + 28 * s},{y - 56 * s} Q{x + 50 * s},{y - 88 * s} {x + 78 * s},{y - 58 * s} Q{x + 60 * s},{y - 66 * s} "
               f"{x + 40 * s},{y - 48 * s} Z", fill=hair)
        g.rect(x + 18 * s, y + 18 * s, 78 * s, 54 * s, "#B9BEC4", "#6E747B", 2.5 * s, 6 * s)
        g.path(f"M{x + 12 * s},{y - 6 * s} L{x + 40 * s},{y + 30 * s}", stroke=shirt, sw=18 * s)
        g.circle(x + 44 * s, y + 34 * s, 9 * s, glove, glove, 0)
        if strained:
            for k, (dx, dy, ex, ey) in enumerate([(84, -86, 98, -104), (92, -62, 112, -68), (70, -98, 76, -118)]):
                g.path(f"M{x + dx * s},{y + dy * s} L{x + ex * s},{y + ey * s}", stroke=COL["S"], sw=5 * s)
        return
    # standing at a bench: torso, head, arms towards the bench on the left side of the figure
    g.path(f"M{x - 48 * s},{y} L{x - 44 * s},{y - 118 * s} Q{x},{y - 140 * s} {x + 44 * s},{y - 118 * s} L{x + 48 * s},{y} Z",
           fill=shirt)
    g.rect(x - 47 * s, y - 92 * s, 94 * s, 16 * s, "#262626")  # chest strap
    g.rect(x - 10 * s, y - 95 * s, 20 * s, 22 * s, "#3A3A3A", "#111111", 1.5 * s, 3 * s)
    g.rect(x - 12 * s, y - 150 * s, 24 * s, 18 * s, skin)
    g.circle(x, y - 176 * s, 32 * s, skin, skin, 0)
    g.path(f"M{x - 33 * s},{y - 180 * s} Q{x - 30 * s},{y - 216 * s} {x + 4 * s},{y - 212 * s} Q{x + 34 * s},{y - 210 * s} "
           f"{x + 33 * s},{y - 182 * s} Q{x + 10 * s},{y - 196 * s} {x - 33 * s},{y - 180 * s} Z", fill=hair)
    for side in (-1,):
        g.path(f"M{x + side * 40 * s},{y - 108 * s} Q{x + side * 70 * s},{y - 70 * s} {x + side * 104 * s},{y - 52 * s}",
               stroke=shirt, sw=22 * s)
        g.circle(x + side * 110 * s, y - 50 * s, 13 * s, glove, glove, 0)


def cobot(g, x, y, s=1.0):
    """A flat collaborative-robot arm standing on (x, y)."""
    body, joint = "#C9CED6", "#3D8BD9"
    g.rect(x - 34 * s, y - 22 * s, 68 * s, 22 * s, "#9AA1AB", r=5 * s)
    g.path(f"M{x},{y - 22 * s} L{x - 6 * s},{y - 120 * s}", stroke=body, sw=28 * s)
    g.circle(x - 6 * s, y - 124 * s, 18 * s, joint, joint, 0)
    g.path(f"M{x - 6 * s},{y - 124 * s} L{x - 70 * s},{y - 190 * s}", stroke=body, sw=24 * s)
    g.circle(x - 70 * s, y - 192 * s, 15 * s, joint, joint, 0)
    g.path(f"M{x - 70 * s},{y - 192 * s} L{x - 120 * s},{y - 150 * s}", stroke=body, sw=18 * s)
    g.rect(x - 134 * s, y - 150 * s, 26 * s, 26 * s, "#7E8590", r=4 * s)
    g.path(f"M{x - 128 * s},{y - 124 * s} L{x - 128 * s},{y - 108 * s} M{x - 114 * s},{y - 124 * s} L{x - 114 * s},{y - 108 * s}",
           stroke="#55595F", sw=4 * s)


def bench(g, x, y, w, s=1.0):
    g.rect(x, y, w, 16 * s, "#B9BEC5", r=3)
    g.rect(x + w * 0.10, y + 16 * s, 12 * s, 40 * s, "#C9CDD2")
    g.rect(x + w * 0.86, y + 16 * s, 12 * s, 40 * s, "#C9CDD2")
    bx = x + w * 0.30
    g.rect(bx, y - 56 * s, 120 * s, 56 * s, "#4E555E", "#2F343A", 2, 5 * s)
    g.rect(bx + 6 * s, y - 64 * s, 108 * s, 10 * s, "#E8B93A", r=3)
    for k in range(1, 5):
        g.path(f"M{bx + k * 24 * s},{y - 52 * s} L{bx + k * 24 * s},{y - 4 * s}", stroke="#6F7780", sw=2)


def wave(g, x, y, w, h, color, kind="ecg", sw=3):
    pts = []
    n = 160
    for k in range(n + 1):
        t = k / n
        if kind == "ecg":
            ph = (t * 4) % 1
            v = 0.0
            if 0.40 < ph < 0.44:
                v = -0.25
            elif 0.44 < ph < 0.48:
                v = 1.0
            elif 0.48 < ph < 0.52:
                v = -0.45
            elif 0.62 < ph < 0.80:
                v = 0.22 * np.sin((ph - 0.62) / 0.18 * np.pi)
        elif kind == "eda":
            v = 0.15 * np.sin(t * 7) + 0.6 * (1 - np.exp(-max(t - 0.35, 0) * 9)) * (t > 0.35) - 0.3
        else:
            v = 0.7 * np.sin(t * 2 * np.pi * 3.2)
        pts.append((x + t * w, y - v * h / 2))
    g.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), stroke=color, sw=sw)


# ------------------------------------------------------------------------------------------------ data
# ------------------------------------------------------------------------- wide manuscript figures
from pathlib import Path
from xml.sax.saxutils import escape
from functools import lru_cache

from figstyle import TITLE_COLOR, TITLE_PT

INK, MUTED, RULE = "#193344", "#495E69", "#BCCBD0"
BLUE, SKY, PALE = "#215F88", "#AACDDF", "#EAF3F8"
TEAL, MINT = "#136B61", "#E8F4EF"
OCHRE, CREAM = "#985925", "#FBF1E3"
WHITE = "#FFFFFF"


@lru_cache(None)
def label_font(bold):
    from matplotlib.font_manager import FontProperties, findfont
    props = FontProperties(family=["Times New Roman"],
                           weight="bold" if bold else "normal")
    return ImageFont.truetype(findfont(props, fallback_to_default=False), 200)


class Plate(SVG):
    """Editable lettering, measured before export. Coordinates are in design units."""
    def label(self, x, y, value, size=14, bold=False, color=INK, align="start", limit=None):
        size = max(size, 13.2) if self.w == 900 else size
        value = str(value)
        length = label_font(bold).getlength(value) * size / 200
        left = x - length * {"start": 0, "middle": 0.5, "end": 1}[align]
        if left < -0.1 or left + length > self.w + 0.1 or (limit and length > limit):
            raise ValueError(f"Label exceeds available width: {value} ({length:.1f}, {limit})")
        self.add(f'<text xml:space="preserve" x="{x}" y="{y}" font-family="Times New Roman" '
                 f'font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" '
                 f'text-anchor="{align}">{escape(value)}</text>')

    def section(self, x, y, letter, title):
        size = TITLE_PT * self.w / (183 * 72 / 25.4)
        w = label_font(True).getlength(f"({letter})") * size / 200
        self.path(f"M{x-2},{y-size*.65} q{w*.38},-2 {w+3},-1.2 "
                  f"l1,{size*.78} q{-w*.5},1 {-w-4},.2 Z", "#F9E6BD")
        self.label(x, y, f"({letter}) {title}", size, True, TITLE_COLOR)

    def note(self, x, y, w, h, fill, edge):
        """A lightly bowed paper slip with a turned corner, in the original footprint."""
        right, bottom = x+w, y+h
        self.path(f"M{x+5} {y+1} Q{x+w*.48} {y-.8} {right-9} {y+1} "
                  f"L{right-1} {y+9} Q{right+.5} {y+h*.58} {right-1} {bottom-4} "
                  f"Q{right-1} {bottom} {right-5} {bottom-1} "
                  f"Q{x+w*.43} {bottom+1} {x+4} {bottom-1} Q{x} {bottom-1} {x+1} {bottom-5} "
                  f"L{x+.6} {y+5} Q{x} {y+1} {x+5} {y+1} Z", fill, edge, .95)
        self.path(f"M{right-9} {y+1.2} l.3 6.6 q3.8 -.7 7.4 1", WHITE, edge, .85)

    def pen_ticks(self, x, y):
        """A little hand-inked glint and a short motion stroke by the character."""
        self.path(f"M{x-4.6} {y-8.5} q.4 3.5 3.6 4.2 q-2.8 1 -3.3 4.2 "
                  f"q-.8 -3 -3.8 -3.8 q2.9 -1.2 3.5 -4.6 Z", "#FFE0A2", "#AF7C44", .9)
        self.path(f"M{x+.5} {y-6} q1 -1.8 2.8 -3", stroke="#B2814D", sw=1.45)

    def smiling_fold(self, x, y, w, h, fill, edge):
        """A discreet ink face in the free upper corner of a large paper note."""
        self.note(x, y, w, h, fill, edge)
        cx, cy = x+w-23, y+18
        for dx in (-4.8, 4.8):
            self.circle(cx+dx, cy, 1.05, INK, INK, 0)
        self.path(f"M{cx-2.6} {cy+2.7} q2.6 3.7 5.2 -.2", stroke=INK, sw=1.1)
        for dx in (-8, 7):
            self.path(f"M{cx+dx} {cy+2.9} l1.6 -.6", stroke="#CC937D", sw=1.6)

    def rule(self, x, y, x2, y2, color=RULE, sw=1, dash=None):
        self.line([(x,y), (x2,y2)], color, sw, dash, arrow=False)

    def arrow(self, points, color=INK, dash=None):
        from math import atan2, degrees, dist
        # Round the bends and give long straight shafts a subtle pen arc.
        # Anchors stay fixed so all routes still touch their original ports.
        clean = [p for i,p in enumerate(points) if not i or p != points[i-1]]
        if len(clean) < 2:
            return
        start, *rest = clean
        d = f"M{start[0]} {start[1]}"
        for i, tip in enumerate(rest):
            dx, dy = tip[0]-start[0], tip[1]-start[1]
            length = dist(start, tip)
            if length == 0:
                continue
            finish = tip
            if i+1 < len(rest):
                following = rest[i+1]
                out = dist(tip, following)
                if out:
                    radius = min(5.2, .25*length, .25*out)
                    finish = (tip[0]-radius*dx/length, tip[1]-radius*dy/length)
                    start_next = tuple(t+(n-t)*radius/out for t,n in zip(tip, following))
            bow = min(2.1, length*.025)
            cx = (start[0]+finish[0])/2 - bow*dy/length
            cy = (start[1]+finish[1])/2 + bow*dx/length
            d += f" Q{cx:.2f} {cy:.2f} {finish[0]:.2f} {finish[1]:.2f}"
            start = tip
            if finish != tip:
                d += f" Q{tip[0]} {tip[1]} {start_next[0]:.2f} {start_next[1]:.2f}"
                start = start_next
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.path(d, "none", color, 2.3, extra=dash_attr)
        # Draw an undashed nib in its own local coordinates. SVG-to-PDF backends
        # can disagree on automatic marker rotation after a quadratic bend.
        x, y = clean[-1]
        angle = degrees(atan2(y-cy, x-cx))
        scale = min(1.0, dist(clean[-2], clean[-1])/13)
        pose = f'transform="translate({x} {y}) rotate({angle:.3f}) scale({scale:.4f})"'
        self.path("M-7.2 -4 Q-4 -1.5 0 0 Q-3.8 1.2 -6.9 4.2 M-4.2 0 L0 0",
                  "none", color, 2.25, extra=pose)

    def export(self, stem, title):
        import cairosvg
        target = Path(FIG) / stem
        height = 183 * self.h / self.w
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="{height:.5f}mm" '
               f'viewBox="0 0 {self.w} {self.h}"><title>{escape(title)}</title>'
               f'<defs>{"".join(self.defs)}</defs><rect width="{self.w}" height="{self.h}" fill="white"/>'
               + "\n".join(self.el) + "</svg>\n")
        target.with_suffix(".svg").write_text(svg, encoding="utf-8")
        data = svg.encode("utf-8")
        cairosvg.svg2pdf(bytestring=data, write_to=str(target.with_suffix(".pdf")))
        cairosvg.svg2png(bytestring=data, output_width=4096, write_to=str(target.with_suffix(".png")))


def load_real():
    """Locate the example in the same participant sessions used for the report median."""
    from triad.evaluation import load_dataset
    d = load_dataset("mphrc_all")
    raw = load_dataset("mphrc_all", per_subject_norm=False)
    assert np.array_equal(d.session, raw.session)
    subject = "S1037"
    conditions = ["rest", "stroopeasy", "stroophard", "mat", "n-back", "hanoi", "vr-plank",
                  "manual-task", "cobot-task"]
    person = d.subj == subject
    rows = np.concatenate([np.flatnonzero(person & (d.cond == c)) for c in conditions])
    assert len(rows) == person.sum() == 18
    sessions = d.session[rows]
    q = raw.Q[rows, raw.qnames.index("q_stai")]
    return dict(sessions=sessions, design=d.design[rows], stai=q,
                example=list(sessions).index("S1037_manual-task_r2"))


def disagreement():
    from triad.evaluation import DATASETS, load_dataset
    values = []
    for key in ("sensecobot", "wesad", "mphrc", "mphrc_all"):
        data = load_dataset(key)
        report = data.R[DATASETS[key]["primary"]]
        mask = np.isfinite(report) & np.isin(data.design, [0, 1])
        values.append((int((data.design[mask] != report[mask]).sum()), int(mask.sum())))
    return values


def figure1(D=None):
    D = load_real() if D is None else D
    k = D["example"]
    assert D["design"][k] == 1 and D["stai"][k] < np.median(D["stai"])
    g = Plate(900, 401)
    g.section(8,23,"a","One recording, opposite training labels")
    g.icon("session_cartoons",7,48,w=144,tile=(0,1))
    g.label(80,160,"Manual disassembly",13.8,False,TITLE_COLOR,"middle")

    # Both labelling conventions see the same recording. Their votes reach one detector.
    g.rule(151,90,161,90,INK,2.1)
    for y,col,fill,img,source,reason,vote in [
        (62,BLUE,PALE,"assigned_task","Task code","Disassembly counts as load.","Positive"),
        (122,TEAL,MINT,"self_report","Self-report","Anxiety below own median.","Negative"),
    ]:
        g.arrow([(161,90),(161,y),(175,y)],col)
        g.icon(img,180,y-16,h=32)
        g.label(217,y-3,source,14,False,MUTED)
        g.label(217,y+15,reason,15.3,False,TITLE_COLOR,limit=194)
        g.arrow([(410,y+2),(426,y+2)],col)
        g.note(432,y-13,87,31,fill,col)
        g.label(475.5,y+9,vote,18,True,TITLE_COLOR,"middle")
    g.rule(520,64,548,64,INK,2.1)
    g.rule(520,124,548,124,INK,2.1)
    g.rule(548,64,548,124,INK,2.1)
    g.arrow([(548,94),(561,94),(561,184),(538,184)],INK)
    g.icon("ai_detector_thinking",477,151,h=67)
    g.pen_ticks(479,153)
    g.label(503,235,"AI detector",13.3,False,TITLE_COLOR,"middle")

    # Only the character is raster artwork. The bubble, tail and text stay editable.
    g.path("M153 158 H452 Q460 158 460 166 V176 L473 184 L460 188 V209 Q460 217 452 217 "
           "H153 Q145 217 145 209 V166 Q145 158 153 158 Z",
           "#F6F8FA","#A8B6BD",1.1)
    g.label(159,181,"If I learn from the task label,",16.4,False,TITLE_COLOR,limit=288)
    g.label(159,202,"how can I tell anxiety from task load?",15.5,True,TITLE_COLOR,limit=292)

    g.section(587,23,"b","How often do the labels disagree?")
    rates = disagreement()
    ordered = sorted(rates, key=lambda pair: pair[0]/pair[1])
    low, high = ordered[0], ordered[-1]
    assert low == rates[0] and high == rates[-1]
    # A grid normalises each cohort to 100 percentage points, irrespective of cohort size.
    for x,name,(conflicts,total) in [
        (589,"SenseCobot",low),(747,"MultiPhysio-HRC",high)
    ]:
        percent = round(100 * conflicts / total)
        g.label(x,61,name,15,False,TITLE_COLOR)
        for i in range(100):
            col, row = i % 10, i // 10
            g.circle(x+3+col*7,146-row*7,2.55,"none",OCHRE if i<percent else "#DDE3E4",0)
        g.label(x+76,120,f"{percent}%",19,True,TITLE_COLOR)
    g.circle(592,180,3,"none",OCHRE,0)
    g.label(603,185,"1 coloured dot = 1% of sessions",14,False,MUTED)

    g.rule(8,245,892,245,"#D4DCDD",0.95)
    g.section(8,272,"c","Task recognition can mask poor anxiety sensing")
    g.label(8,295,"One task-trained detector, tested on new participants.",14,False,MUTED)
    result_file = Path(ROOT,"results","runs","mphrc_all","q_stai","task","lr","cond_s0.json")
    scores = json.loads(result_file.read_text(encoding="utf-8"))
    # The same held-out scores are evaluated against each label. Ten units express rounded AUC.
    for y,key,label,col in [(324,"auc_C","Against task codes",BLUE),
                            (369,"auc_R","Against anxiety reports",TEAL)]:
        units = round(10 * scores[key])
        g.label(8,y+1,label,15.5,True,TITLE_COLOR,limit=184)
        for i in range(10):
            g.rect(198+15*i,y-9,12,10,col if i<units else WHITE,col if i<units else "#9EABAF",0.8,2)
        result = f"About {units}/10 pairs correct" if key=="auc_C" else f"About {units}/10 (chance)"
        g.label(361,y+1,result,15.2,False,TITLE_COLOR,limit=192)

    g.section(587,272,"d","What TRIAD estimates")
    for y,img,heading,detail in [
        (303,"assigned_task","Task efficacy","How often each task elicits anxiety"),
        (357,"wristband","Within-task signal","How closely physiology tracks self-reports"),
    ]:
        g.icon(img,590,y-5,h=29)
        g.label(625,y+2,heading,15.4,True,TITLE_COLOR)
        g.label(625,y+22,detail,14.1,False,MUTED,limit=268)
    g.export("fig1_problem","One trial, conflicting labels and the wearable sensing problem")


class FigureMath:
    """Typeset figure mathematics with STIX mathematics and retain its TeX source in SVG."""
    def __init__(self, formulas):
        from tempfile import TemporaryDirectory
        import subprocess
        from lxml import etree

        self.symbols = {}
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            mark = r'\special{dvisvgm:raw <g id="origin" data-y="{?y}"/>}'
            pages = [r"\noindent" + mark + r"$\textstyle " + equation + "$" for equation in formulas]
            tex = (r"\documentclass{article}\usepackage{amsmath}\usepackage{stix}"
                   r"\pagestyle{empty}\begin{document}"
                   + "\n" + "\n\\newpage\n".join(pages) + "\n" + r"\end{document}")
            (tmp / "formula.tex").write_text(tex, encoding="ascii")
            subprocess.run(["latex", "-interaction=batchmode", "-halt-on-error", "formula.tex"],
                           cwd=tmp, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "--page=1-",
                            "--output=math-%p.svg", "formula.dvi"], cwd=tmp, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            files = sorted(tmp.glob("math-*.svg"), key=lambda f: int(f.stem.split("-")[-1]))
            if len(files) != len(formulas):
                raise RuntimeError(f"TeX produced {len(files)} vector pages for {len(formulas)} formulas")
            for i, (equation, file) in enumerate(zip(formulas, files), 1):
                root = etree.fromstring(file.read_bytes())
                left, _, width, _ = map(float, root.get("viewBox").split())
                origin = root.xpath("//*[@id='origin']")[0]
                baseline = float(origin.get("data-y"))
                origin.getparent().remove(origin)
                for element in root.iter():
                    if "id" in element.attrib:
                        element.set("id", f"tex{i}-" + element.get("id"))
                    href = "{http://www.w3.org/1999/xlink}href"
                    if href in element.attrib:
                        element.set(href, f"#tex{i}-" + element.get(href)[1:])
                content = "".join(etree.tostring(child, encoding="unicode") for child in root)
                self.symbols[equation] = (f"math-{i}",content,left,baseline,width)

    def mixed_label(self, g, x, baseline, parts, size, color, align="start"):
        """Set prose in Times New Roman and $...$ spans with the same STIX engine as display math."""
        runs = []
        for part in parts:
            is_math = part.startswith("$") and part.endswith("$")
            value = part[1:-1] if is_math else part
            if is_math:
                advance = self.symbols[value][-1] * size / (10 * 72 / 72.27)
            else:
                advance = label_font(False).getlength(value) * size / 200
            runs.append((value, is_math, advance))
        if align == "end":
            x -= sum(advance for _, _, advance in runs)
        for value, is_math, advance in runs:
            if is_math:
                self.draw(g, x, baseline, value, size, color)
            else:
                g.label(x, baseline, value, size, color=color)
            x += advance

    def draw(self, g, x, baseline, equation, size, color=INK, align="start", limit=None):
        from xml.sax.saxutils import quoteattr
        key,content,left,base,width = self.symbols[equation]
        scale = size / (10 * 72 / 72.27)
        measured = width * scale
        if limit and measured > limit:
            raise ValueError(f"Formula exceeds available width: {equation} ({measured:.1f} > {limit})")
        target_x = x - {"start":0,"middle":.5,"end":1}[align] * measured
        definition = f'<g id="{key}">{content}</g>'
        if definition not in g.defs:
            g.defs.append(definition)
        g.add(f'<g role="img" data-tex={quoteattr(equation)} fill="{color}" '
              f'transform="translate({target_x:.4f} {baseline}) scale({scale:.6f}) '
              f'translate({-left:.5f} {-base:.5f})"><title>{escape(equation)}</title>'
              f'<use xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="#{key}"/></g>')


# Colours distinguish the two heads through both the architecture and its readout.
GRAPHITE = "#25332F"
SAGE, LEAF, FOREST = "#E6F1DF", "#88BE91", "#236548"
PEACH, APRICOT, RUST = "#FBEBD8", "#EFB777", "#90521D"
LILAC, PLUM = "#EEE7F3", "#6F5279"
GRAPH_RULE = "#A3ADA5"


def temporal_example(session):
    """Read the actual four-second excerpt displayed in the input monitor."""
    with np.load(Path(ROOT, "data/processed/mphrc_raw16.npz")) as raw:
        i, = np.flatnonzero(raw["session"].astype(str) == session)
        rate = int(raw["fs"])
        assert rate == 64 and raw["length"][i] >= 60 * rate
        begin = int(raw["start"][i]) + 20 * rate
        excerpt = raw["x"][begin:begin + 4 * rate].astype(float)
        channels = raw["channels"].astype(str).tolist()
        assert channels == ["ECG", "EDA", "EMG", "RESP"] and np.isfinite(excerpt).all()
    return excerpt, channels


def figure2(D):
    session = D["sessions"][D["example"]]
    signal, channels = temporal_example(session)
    g = Plate(1100, 548)
    equation = (r"P(s=1\mid w)=\sum_c p(c\mid w)\,"
                r"\sigma\!\left(\operatorname{logit}\hat{\pi}_c+"
                r"\hat{\eta}\,[f(w)-m_c]\right)")
    math = FigureMath([equation, r"\pi_c", r"\alpha_i", r"p(c\mid w)",
                       r"\hat{\pi}_c", r"\gamma", r"\sum", "C", "S", "Q", "X", "+",
                       r"k=9,\ s=2", r"k=9,\ s=1"])


    def txt(x,y,s,size=14,bold=False,color=GRAPHITE,align="start",limit=None):
        # 15.5 design units still resolve to 6 pt in the narrower CHI review proof.
        level = 20 if size >= 19 else 17.2 if size >= 15 else 15.5
        g.label(x,y,s,level,bold,color,align,limit)

    def route(*points, color=GRAPHITE, dash=None):
        g.arrow(points,color,dash)

    def frame(x,y,w,h):
        g.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" '
              f'fill="none" stroke="{GRAPH_RULE}" stroke-width="1.25" stroke-dasharray="8 5"/>')

    def group(name):
        g.add(f'<g id="{name}">')

    def chip(x,y,w,h,s,fill,col,size=14):
        g.rect(x,y,w,h,fill,col,1,3)
        txt(x+w/2,y+h/2+size*.34,s,size,False,TITLE_COLOR,"middle",w-5)

    def node(x,y,s,fill,edge):
        g.circle(x,y,14.3,edge,fill,1.4)
        math.draw(g,x,y+5,s,18,edge,"middle")

    def tensor(x,y,w,h,depth,front,side,top):
        """Axonometric feature map. Front-face grid describes tensor geometry only."""
        dx,dy=depth,depth*.58
        g.path(f"M{x},{y} l{dx},{-dy} h{w} l{-dx},{dy} Z",top,FOREST,1)
        g.path(f"M{x+w},{y} l{dx},{-dy} v{h} l{-dx},{dy} Z",side,FOREST,1)
        g.rect(x,y,w,h,front,FOREST,1)
        for j in (1,2,3,4):
            px=x+w*j/5
            g.rule(px,y+1,px,y+h-1,"#F5FAF4",.8)
        for j in (1,2,3):
            py=y+h*j/4
            g.rule(x+1,py,x+w-1,py,"#F5FAF4",.8)

    group("posterior-training")
    frame(3,3,1094,186)
    g.section(16,29,"a","Training · Learn session targets")
    # Each record enters the stage that actually consumes it.
    for iy,img,label,symbol in [(46,"assigned_task","Assigned task","C"),(87,"self_report","Self-report","Q"),
                                (135,"physiological_traces","Features","X")]:
        g.icon(img,18,iy,h=29)
        math.mixed_label(g,60,iy+20,[label+" ",f"${symbol}$"],15.5,GRAPHITE)
    g.rule(182,61,193,61,GRAPHITE,2.1)
    g.rule(182,103,193,103,GRAPHITE,2.1)
    g.rule(193,61,193,103,GRAPHITE,2.1)
    route((193,81),(209,81))
    route((146,152),(427,152),(427,125),(448,125),color=RUST)
    txt(249,173,"Session physiology",12.8,False,RUST)
    # The topology identifies the task as an instrument and Q as a personal measurement.
    txt(220,56,"Condition + report EM",16.2,True,TITLE_COLOR)
    for x1,x2 in ((250,283),(316,348)):
        route((x1,90),(x2,90))
    node(234,90,"C",SAGE,FOREST); node(300,90,"S",LILAC,PLUM); node(365,90,"Q",PEACH,RUST)
    math.draw(g,266,81,r"\pi_c",17,FOREST,"middle")
    math.draw(g,332,81,r"\alpha_i",17,RUST,"middle")
    txt(220,127,"Fit task and person effects",13.1)
    route((382,90),(448,90))
    # Cross-fitting and the conditional update.
    txt(454,56,"Cross-fit physiology",16.2,True,TITLE_COLOR)
    g.icon("participant_folds",467,68,w=119)
    txt(454,144,"5 participant folds",14,False,FOREST)
    txt(454,164,"Score held-out fold",13.2)
    route((598,98),(628,98))
    txt(641,56,"Report-validity gate",16.2,True,TITLE_COLOR)
    g.path("M639 99 L673 72 L707 99 L673 126 Z",PEACH,RUST,1.4)
    txt(673,103,"Valid?",12.3,True,TITLE_COLOR,"middle")
    route((707,99),(738,99),color=FOREST)
    txt(745,104,"Accept fit",14,False,FOREST)
    route((824,99),(878,99),color=FOREST)
    g.circle(838,99,2.5,FOREST,FOREST,0)
    route((838,99),(838,30),(619,30),(619,79),(587,79),color=FOREST,dash="5 4")
    txt(726,23,"Update and repeat",12.5,False,FOREST,"middle")
    g.path("M673 126 V140 Q673 145 678 145 H704",stroke=RUST,sw=2.1)
    txt(713,150,"Restore fit",13.2,False,RUST)
    route((826,146),(868,146),(868,115),(878,115),color=RUST)
    txt(641,173,"Limit disagreement with reports.",13)
    g.smiling_fold(885,46,193,120,"#F5F3F7","#B5A7BC")
    txt(899,69,"Fitted quantities",15.7,True,TITLE_COLOR)
    for sy,sym,label in [(97,r"\hat{\pi}_c","Task efficacy"),(134,r"\gamma","Session target")]:
        g.circle(911,sy,13,PLUM,WHITE,1.1)
        math.draw(g,911,sy+4,sym,17,PLUM,"middle")
        txt(932,sy+5,label,14.2)
    g.add("</g>")

    group("physiology-only-detector")
    frame(3,198,1094,347)
    g.section(16,225,"b","Inference · Score a new session")
    math.mixed_label(g,620,225,["Heads trained on ", "$C$", " and ", r"$\gamma$"],15.5,PLUM)
    txt(1080,225,"ResNet-1D example",14,False,MUTED,"end")
    # Biomedical monitor: real four-second excerpt from a 60 s model window.
    group("observed-input")
    txt(17,260,"Wearable input",16.3,True,TITLE_COLOR)
    g.rect(16,273,147,121,"#FBFCFB","#788D84",1.2,6)
    g.rect(16,273,147,19,SAGE,r=4)
    for j in range(3):
        g.circle(26+j*8,283,1.9,FOREST,FOREST,0)
    txt(152,287,"20–24 s",11.6,True,TITLE_COLOR,"end")
    for j,(name,trace) in enumerate(zip(channels,signal.T)):
        yy=305+j*23.5
        txt(21,yy+4,name,11.5,False)
        lower,upper=trace.min(),trace.max()
        scaled=(trace-lower)/max(upper-lower,1.e-8)-.5
        g.rule(70,yy,155,yy,"#DFE8E1",.65)
        points=[(70+i*85/(len(trace)-1),yy-15*z) for i,z in enumerate(scaled)]
        g.line(points,[FOREST,RUST,PLUM,FOREST][j],.85,arrow=False)
    txt(18,416,"4 channels × 3,840",14.3)
    txt(18,437,"60 s window · 64 Hz",13.2)
    g.icon("session_cartoons",19,454,w=68,tile=(0,1))
    txt(94,471,"S1037",14.6)
    txt(94,491,"Manual",13.5)
    txt(94,508,"trial 2",13.5)
    g.add("</g>")
    # Each downsampling block halves the time axis; the channel count is printed below.
    group("residual-encoder")
    txt(184,260,"Shared temporal encoder",16.3,True,TITLE_COLOR)
    for i,(cx,ww,hh,depth,name,channels_out,length) in enumerate([
        (209,44,45,5,"Stem",32,960),(286,34,43,7,"R1",32,480),
        (359,27,40,10,"R2",64,240),(427,21,37,13,"R3",64,120),
        (490,16,33,17,"R4",128,60)]):
        by=325-hh/2; bx=cx-ww/2
        prev=163 if i==0 else last
        route((prev,325),(bx-3,325))
        tensor(bx,by,ww,hh,depth,["#A7D2A3","#8DC99C","#74BC90","#65AB83","#4F9A77"][i],
               "#45805C","#CEE7BE")
        txt(cx+depth*.33,289,name,14.2,False,TITLE_COLOR,"middle")
        txt(cx+depth*.33,366,f"{channels_out}×{length}",12.5,False,GRAPHITE,"middle")
        last=bx+ww+depth+3
    route((last,325),(526,325))
    chip(529,311,47,28,"GAP",SAGE,FOREST,13.5)
    txt(552,366,"128-D",12.8,False,GRAPHITE,"middle")
    txt(190,388,"15-tap convolution → ReLU → max-pool",13,False,MUTED)
    # Magnify one true residual block, including the bypass before the final nonlinearity.
    g.rect(184,405,390,109,"#F7FAF5",r=5)
    txt(195,425,"Residual block",15,True,TITLE_COLOR)
    route((204,467),(204,441),(488,441),(488,455),color=FOREST)
    txt(348,436,"Shortcut",11.8,False,FOREST,"middle")
    route((196,467),(215,467))
    chip(218,455,94,25,"Conv 1D",WHITE,FOREST,13.3)
    route((313,467),(331,467))
    chip(334,455,95,25,"Conv 1D",WHITE,FOREST,13.3)
    route((430,467),(474,467))
    g.circle(488,467,11,FOREST,WHITE,1.5)
    math.draw(g,488,471,"+",17,FOREST,"middle")
    route((500,467),(516,467))
    txt(522,472,"ReLU",13.1,True,TITLE_COLOR)
    math.draw(g,265,500,r"k=9,\ s=2",15.5,MUTED,"middle")
    math.draw(g,381,500,r"k=9,\ s=1",15.5,MUTED,"middle")
    g.add("</g>")
    # Two genuinely different output heads, routed from the same pooled embedding.
    group("condition-and-state-heads")
    g.rect(602,251,232,101,"#F0F6E9","#AAC59C",1,4)
    g.rect(602,365,232,74,"#FDF2E6","#D7B78C",1,4)
    txt(613,272,"Condition head",16,True,TITLE_COLOR)
    math.mixed_label(g,821,271,["Fit to ", "$C$"],15.5,FOREST,"end")
    # A compact intent tree: no-intent branch / stated branch split again into calm and stressor.
    for a,b in [((616,304),(636,289)),((616,304),(636,317)),((636,317),(655,308)),((636,317),(655,328))]:
        g.rule(*a,*b,FOREST,1.25)
    for x,y in [(616,304),(636,289),(636,317),(655,308),(655,328)]:
        g.circle(x,y,3.5,FOREST,WHITE,1.2)
    txt(670,292,"Unstated intent",12.2)
    txt(670,312,"Calm",12.2)
    txt(670,333,"Stressor",12.2)
    math.draw(g,821,347,r"p(c\mid w)",17,FOREST,"end")
    txt(613,386,"State head",16,True,TITLE_COLOR)
    math.mixed_label(g,821,385,["Fit to ", r"$\gamma$"],15.5,RUST,"end")
    # Fully-connected linear readout, followed by within-condition centring.
    for yy in (400,411,422):
        g.rule(620,yy,646,411,RUST,1)
        g.circle(618,yy,2.8,RUST,WHITE,1.1)
    g.circle(649,411,4,RUST,APRICOT,1.2)
    txt(669,408,"Linear state score",13.1)
    txt(669,428,"Centre within task",13.1)
    g.rule(576,325,587,325,GRAPHITE,2.1)
    for yy in (302,406):
        route((587,325),(587,yy),(600,yy))
    g.add("</g>")
    group("task-mixture-and-readout")
    txt(854,259,"Task mixture",15.3,True,TITLE_COLOR)
    # Matched paths: task probabilities and calibrated within-task adjustments enter the sum.
    route((835,302),(856,302),(856,329),(876,329),color=FOREST)
    route((835,406),(856,406),(856,355),(876,355),color=RUST)
    g.circle(894,342,22,PLUM,LILAC,1.65)
    math.draw(g,894,350,r"\sum",24,PLUM,"middle")
    txt(894,384,"Over tasks",12.5,False,PLUM,"middle")
    math.draw(g,894,406,r"\hat{\pi}_c",19,PLUM,"middle")
    route((918,342),(938,342))
    g.rect(944,280,137,128,WHITE,"#99A99F",1.25,6)
    g.rect(944,280,137,27,SAGE,r=5)
    txt(1012,299,"Session output",14.3,True,TITLE_COLOR,"middle")
    # Describe what the readout means without plotting a participant's result.
    txt(1012,330,"Probability of",14.3,False,GRAPHITE,"middle")
    txt(1012,351,"elevated anxiety",14.7,True,TITLE_COLOR,"middle")
    g.rule(956,363,1069,363,"#D2DED6",.9)
    txt(1012,382,"Relative to the",12.6,False,MUTED,"middle")
    txt(1012,399,"personal baseline",12.6,False,MUTED,"middle")
    g.rule(603,454,1080,454,"#CED4CE",1)
    txt(604,475,"Window probability",13.6,True,TITLE_COLOR)
    math.draw(g,604,502,equation,20.0,GRAPHITE,limit=478)
    txt(604,531,"Average window log-odds to obtain the session score.",13.1,False,MUTED)
    g.add("</g></g>")
    g.export("fig2_method","TRIAD training mechanism and temporal detector architecture")


def figure_sessions():
    """MultiPhysio-HRC session schematic with matched manual and assisted disassembly scenes."""
    g = Plate(900, 451)
    g.section(8,24,"a","Day 1 · Rest, cognitive and VR conditions")
    g.section(8,250,"b","Day 2 · Industrial tasks")
    g.section(637,24,"c","After every session")

    def illustration(column, row, x, y, width):
        if (column, row) == (1, 1):
            g.icon("cobot_stabilizes_cover", x, y, w=width)
        else:
            g.icon("session_cartoons", x, y, w=width, tile=(column, row))

    def scene(x,y,column,row,title,lines):
        illustration(column,row,x,y,180)
        g.label(x,y+143,title,16,False,TITLE_COLOR,limit=181)
        for j,line in enumerate(lines):
            g.label(x,y+163+j*17,line,13.4,False,MUTED,limit=183)

    for x,column,title,lines in [
        (8,0,"Rest and meditation",["Designed calm"]),
        (208,1,"Cognitive tasks",["Stroop, N-back, arithmetic,","Tower of Hanoi"]),
        (408,2,"Virtual reality",["VR plank and job simulation"])]:
        scene(x,39,column,0,title,lines)
    # Group the two stressor categories without repeating a badge over each illustration.
    g.rule(210,225,588,225,OCHRE,1.2)
    g.rect(325,215,148,19,WHITE)
    g.label(399,229,"Designed stressors",13.5,True,TITLE_COLOR,"middle")
    scene(8,266,0,1,"Manual disassembly",["Worker steadies the pack","and loosens a fastener."])
    scene(208,266,1,1,"Cobot disassembly",["Robot steadies the cover.","Worker loosens a fastener."])
    g.smiling_fold(408,267,181,151,CREAM,"#C0A784")
    g.label(420,292,"How load is coded",15.5,True,TITLE_COLOR)
    g.label(420,316,"The protocol compares",13.5)
    g.label(420,334,"manual and assisted work.",13.5)
    g.rule(420,347,576,347,"#D4C2A9",1)
    g.label(420,368,"Our task-versus-rest rule",13.5)
    g.label(420,388,"codes both as load.",13.5)
    # Both day groups lead to the same post-session instruments.
    g.rule(594,100,613,100,TEAL,2.1)
    g.rule(613,100,613,345,TEAL,2.1)
    g.rule(594,345,613,345,TEAL,2.1)
    g.arrow([(613,179),(631,179)],TEAL)
    illustration(2,1,638,40,252)
    g.pen_ticks(697,65)
    g.label(639,235,"Post-session self-reports",15.5,True,TITLE_COLOR)
    for n,(name,construct) in enumerate([("STAI-Y1","State anxiety"),("NASA-TLX","Workload"),("SAM","Affective state")]):
        y=253+n*53
        g.note(639,y,250,43,MINT if n==0 else "#F2F6F4","#A5BFB3")
        g.label(650,y+27,name,14.8,False,TITLE_COLOR,limit=91)
        g.label(750,y+27,construct,14.1,limit=129)
    g.export("fig_sessions","Session conditions and questionnaires in MultiPhysio-HRC")


def figure4():
    """Show how physiology and a reserved report are paired for one unseen session."""
    import pandas as pd

    session = "S1037_stroopeasy_r1"
    signal, channels = temporal_example(session)
    source = Path(ROOT, "data/processed/mphrc_windows.csv")
    records = pd.read_csv(source, usecols=["subject", "session", "day", "q_arousal"])
    participant = records[(records.subject == "S1037") & (records.day == 1)]
    arousal = participant.drop_duplicates("session").set_index("session").q_arousal
    assert arousal.loc[session] < arousal.median()

    g = Plate(900, 165)
    txt = g.label
    txt(77, 20, "Held-out participant", 16, True, TITLE_COLOR, "middle")
    g.icon("session_cartoons", 7, 32, w=142, tile=(1, 0))
    txt(77, 151, "S1037 · Easy Stroop", 15, color=INK, align="middle")

    g.rule(149, 79, 170, 79, GRAPHITE,2.1)
    for y, color in [(42, BLUE), (122, TEAL)]:
        g.arrow([(170, 79), (170, y), (191, y)], color)

    g.rect(201, 6, 203, 76, WHITE, "#AABCBF", 1, 4)
    g.rect(202, 7, 201, 21, PALE, r=3)
    txt(211, 22, "Wearable recording", 15.5, True, TITLE_COLOR)
    for j, name in enumerate(("ECG", "RESP")):
        y = 42 + 24*j
        txt(211, y+5, name, 13.8, color=BLUE)
        trace = signal[:, channels.index(name)]
        normalized = (trace-trace.min()) / max(np.ptp(trace), 1.e-8) - .5
        g.rule(259, y, 393, y, "#E4EAEB", .65)
        g.line([(259+134*i/(len(trace)-1), y-17*z) for i,z in enumerate(normalized)],
               [BLUE, TEAL][j], 1, arrow=False)

    g.icon("self_report", 208, 104, h=40)
    txt(262, 118, "SAM arousal report", 16, True, TITLE_COLOR)
    txt(262, 140, "Reserved for testing", 14.2, color=TEAL)
    for y, color in [(42, BLUE), (122, TEAL)]:
        g.arrow([(410, y), (436, y)], color)
        g.arrow([(644, y), (674, y)], color)

    g.icon("ai_detector_thinking", 446, 16, h=53)
    g.pen_ticks(447,22)
    txt(496, 39, "Fitted detector", 16, True, TITLE_COLOR)
    txt(496, 59, "Trained on other people", 14.1, color=MUTED)
    g.icon("session_cartoons", 443, 102, w=46, tile=(2, 1))
    txt(496, 118, "Personal reference", 16, True, TITLE_COLOR)
    txt(496, 139, "Own median across sessions", 14.1, color=MUTED)

    # Keep the two aligned outputs in one bracket to show the session-level pairing.
    g.note(682, 22, 199, 40, PALE, "#99B5C8")
    g.note(682, 102, 199, 40, MINT, "#96B8AA")
    txt(781, 48, "Detector score", 17, True, TITLE_COLOR, "middle")
    txt(781, 128, "Below-median arousal", 17, True, TITLE_COLOR, "middle")
    g.line([(883, 42), (891, 42), (891, 122), (883, 122)], GRAPHITE, 1.2, arrow=False)
    txt(782, 86, "Paired for this session", 14.3, color=MUTED, align="middle")
    g.export("fig4_protocol", "Paired detector score and reserved report from one held-out session")


def figure_sensors():
    """Supplementary figure: sensor placements of the analysed protocols, photographed in the authors' lab (face-free
    crops in paper/figures/assets/photo_*.png); not participants of the analysed datasets."""
    W, gap, m = 2000, 24, 20
    rows = [[("photo_battery", "(a) Battery disassembly next to a cobot (MultiPhysio-HRC)"),
             ("photo_chest", "(b) Chest belt: respiration and ECG")],
            [("photo_eda", "(c) EDA on two fingers"), ("photo_emg", "(d) EMG, right trapezius"),
             ("photo_wrist", "(e) Wrist band, volar side (SenseCobot)")]]
    from PIL import Image
    ar = {n: (lambda im: im.width / im.height)(Image.open(os.path.join(FIG, "assets", n + ".png"))) for r in rows for n, _ in r}
    hs = [(W - 2 * m - gap * (len(r) - 1)) / sum(ar[n] for n, _ in r) for r in rows]
    H = int(m + sum(h + 56 for h in hs) + gap * (len(rows) - 1) + m)
    g = SVG(W, H)
    y = m
    for r, h in zip(rows, hs):
        x = m
        for n, cap in r:
            w = ar[n] * h
            g.icon(n, x, y, w=w)
            g.card(x, y, w, h, "#BDBDBD", "none", 6, 2)
            g.text(x + w / 2, y + h + 38, cap, 28, True, anchor="middle", maxw=w)
            x += w + gap
        y += h + 56 + gap
    g.save("figS_sensors")


if __name__ == "__main__":
    if "--main-only" not in sys.argv:
        figure_sensors()
        figure4()
        figure_sessions()
    data = load_real()
    figure1(data)
    figure2(data)
    print("figures written to", FIG)
