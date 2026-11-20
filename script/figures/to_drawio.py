#!/usr/bin/env python3
"""Export the concept diagrams as editable draw.io files.

Each diagram script is run as usual, but instead of writing its PDF the figure
is walked artist by artist and written as native draw.io cells to
benchmarks/figures/<name>.drawio, in drawing (z) order:

  Rectangle / square box     rectangle            (fill, border, dashes, alpha)
  FancyBboxPatch "round"     rounded rectangle    (absolute corner radius)
  Circle, circle markers     ellipse
  hatched patch              the patch + a draw.io hatch fill on top (draw.io
                             hatches have no background of their own)
  FancyArrowPatch, annotate  connector (straight, or curved through the arc3
                             control point); block / open arrow heads
  Line2D                     connector without heads, waypoints per vertex
  Text                       HTML label; maths becomes <i>/<sub>/<sup> and
                             Unicode (x, ->, ~ ...) in the same font
  anything else (polygons,   a custom shape (draw.io stencil) with the exact
  arcs, other markers)       outline; movable, recolourable, resizable

One draw.io unit is one point, so the page is the figure's size (7.01 in =
505 units for a two-column figure) and font sizes stay in pt.

    python script/figures/to_drawio.py                    # all diagrams
    python script/figures/to_drawio.py pim_scoring bin_layout
"""
import base64
import html
import importlib
import re
import sys
import zlib
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axis import Axis
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.path import Path as MPath
from matplotlib.spines import Spine
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parent))              # the diagrams
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))  # style.py
import style  # noqa: E402

DIAGRAMS = ["impress_workflow", "pim_scoring", "pim_architecture", "bin_layout",
            "encrypted_bin_layout", "ann_overview"]
GOOGLE_FONTS = {"EB Garamond": "https://fonts.googleapis.com/css2?family=EB+Garamond:"
                               "ital,wght@0,400;0,700;1,400;1,700"}


# ---------------------------------------------------------------- maths -> HTML
GREEK = {n: chr(c) for n, c in zip(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
    "varsigma sigma tau upsilon phi chi psi omega".split(), range(0x3B1, 0x3CA))}
GREEK.update({n.capitalize(): chr(ord(c) - 0x20) for n, c in GREEK.items()
              if n not in ("varsigma",)})
GREEK.update({"varepsilon": "ε", "vartheta": "ϑ", "varphi": "φ", "varrho": "ϱ"})
SYMBOLS = {
    "times": "×", "cdot": "·", "to": "→", "rightarrow": "→", "leftarrow": "←",
    "Rightarrow": "⇒", "leftrightarrow": "↔", "in": "∈", "notin": "∉", "vdots": "⋮",
    "ldots": "…", "cdots": "⋯", "dots": "…", "equiv": "≡", "ell": "ℓ", "leq": "≤", "le": "≤",
    "geq": "≥", "ge": "≥", "approx": "≈", "neq": "≠", "ne": "≠", "pm": "±", "mp": "∓",
    "oplus": "⊕", "otimes": "⊗", "infty": "∞", "sum": "∑", "prod": "∏", "lceil": "⌈",
    "rceil": "⌉", "lfloor": "⌊", "rfloor": "⌋", "langle": "⟨", "rangle": "⟩", "mid": "|",
    "ast": "∗", "star": "⋆", "circ": "∘", "bullet": "•", "sim": "∼", "propto": "∝",
    "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃",
    "partial": "∂", "nabla": "∇", "{": "{", "}": "}", "%": "%", "$": "$", "_": "_", "#": "#",
    "&": "&", "|": "‖", "backslash": "\\", "prime": "′", "dagger": "†", "lbrace": "{",
    "rbrace": "}", "vert": "|", "Vert": "‖", "gets": "←", "mapsto": "↦", "uparrow": "↑",
    "downarrow": "↓", "leftarrow": "←",
}
ITALIC_SYMBOLS = {"ell"} | {n for n in GREEK if n[0].islower()}
FUNCS = {"log", "ln", "exp", "max", "min", "mod", "bmod", "sin", "cos", "arg", "argmax",
         "argmin", "deg", "det", "dim", "gcd", "lim", "sup", "inf", "Pr"}
SPACES = {" ": " ", ",": " ", ";": " ", ":": " ", "!": "", "quad": " ",
          "qquad": "  "}
ACCENTS = {"tilde": "̃", "widetilde": "̃", "hat": "̂", "widehat": "̂",
           "bar": "̄", "overline": "̅", "vec": "⃗", "dot": "̇",
           "ddot": "̈"}
FONT_CMDS = {"mathrm": "rm", "text": "rm", "mathsf": "rm", "mathtt": "rm", "operatorname": "rm",
             "mathcal": "rm", "mathbf": "bf", "boldsymbol": "bf", "mathit": "it"}
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[{}^_]|.", re.S)


def _math(tokens, i, font, stop="}"):
    out = []
    while i < len(tokens):
        t = tokens[i]
        if t == stop:
            return "".join(out), i + 1
        if t in "^_":
            arg, i = _atom(tokens, i + 1, font)
            tag = "sup" if t == "^" else "sub"
            out.append(f"<{tag}>{arg}</{tag}>")
            continue
        h, i = _atom(tokens, i, font)
        out.append(h)
    return "".join(out), i


def _atom(tokens, i, font):
    if i >= len(tokens):
        return "", i
    t = tokens[i]
    if t == "{":
        return _math(tokens, i + 1, font)
    if t.startswith("\\"):
        name = t[1:]
        if name in FONT_CMDS:
            sub = FONT_CMDS[name]
            arg, i = _atom(tokens, i + 1, sub)
            return (f"<b>{arg}</b>" if sub == "bf" else arg), i
        if name in ACCENTS:
            arg, i = _atom(tokens, i + 1, font)
            m = re.search(r"(</[ib]>)+$", arg)
            cut = m.start() if m else len(arg)
            return arg[:cut] + ACCENTS[name] + arg[cut:], i
        if name in SPACES:
            return SPACES[name], i + 1
        if name in FUNCS:
            return ("mod" if name == "bmod" else name), i + 1
        sym = GREEK.get(name) or SYMBOLS.get(name)
        if sym is None:
            return html.escape(name), i + 1
        sym = html.escape(sym, quote=False)
        return (f"<i>{sym}</i>" if name in ITALIC_SYMBOLS and font == "it" else sym), i + 1
    if t.isspace():
        return "", i + 1
    if t.isalpha():
        return (f"<i>{t}</i>" if font == "it" else t), i + 1
    return {"-": "−", "*": "∗", "'": "′"}.get(t, html.escape(t, quote=False)), i + 1


def label_html(s):
    """Matplotlib text (with $...$ maths) -> draw.io HTML label."""
    parts = re.split(r"(?<!\\)\$", s)
    out = []
    for k, part in enumerate(parts):
        if k % 2:
            m = _math(TOKEN.findall(part), 0, "it", stop=None)[0]
            # maths digits are lining figures, as in matplotlib's mathtext
            out.append(f'<span style="font-variant-numeric: lining-nums">{m}</span>'
                       if re.search(r"\d", m) else m)
        else:
            out.append(html.escape(part.replace(r"\$", "$"), quote=False))
    text = "".join(out).replace("</i><i>", "").replace("</b><b>", "")
    return text.replace("\n", "<br>")


# ---------------------------------------------------------------- helpers
def hexa(c):
    """(hex colour, opacity 0-100) or (None, 0) for invisible."""
    if c is None:
        return None, 0
    r, g, b, a = to_rgba(c)
    if a <= 0:
        return None, 0
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}", round(a * 100)


def num(x):
    return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) > 5e-4 else "0"


def stencil(xml):
    """draw.io's shape=stencil(...) payload: raw deflate of the URI-encoded XML."""
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    data = comp.compress(quote(xml, safe="-_.!~*'()").encode()) + comp.flush()
    return base64.b64encode(data).decode()


def dash_style(dashes, lw):
    """dashes: (offset, seq) in points, already scaled by the line width."""
    if not dashes or dashes[1] is None or not len(dashes[1]):
        return ""
    seq = " ".join(num(d / max(lw, 1e-3)) for d in dashes[1])
    return f"dashed=1;dashPattern={seq};"


def hatch_style(hatch, colour, lw):
    """draw.io fill pattern equivalent of a matplotlib hatch string. Matplotlib
    tiles 72 pt with (count x 6) lines; draw.io's gap is the line spacing."""
    if not hatch or colour is None:
        return None
    kind, angle = None, -45          # '/' runs up to the right
    n = hatch.count("/") + hatch.count("\\") + hatch.count("x") + hatch.count("X")
    if hatch.count("x") or hatch.count("X") or ("/" in hatch and "\\" in hatch):
        kind = "cross-hatch"
    elif "/" in hatch:
        kind = "hatch"
    elif "\\" in hatch:
        kind, angle = "hatch", 45
    elif "-" in hatch or "|" in hatch or "+" in hatch:
        n = hatch.count("-") + hatch.count("|") + hatch.count("+")
        kind = "cross-hatch" if ("+" in hatch or ("-" in hatch and "|" in hatch)) else "hatch"
        angle = -90 if "-" in hatch else 0
        gap = 72 / max(n * 6, 1)
        return (f"fillStyle={kind};fillColor={colour};hachureGap={num(gap)};"
                f"fillWeight={num(lw)};hachureAngle={angle};")
    elif any(c in hatch for c in "oO.*"):
        n = sum(hatch.count(c) for c in "oO.*")
        return f"fillStyle=dots;fillColor={colour};hachureGap={num(72 / max(n * 3, 1))};"
    if kind is None:
        return None
    gap = 72 / max(n * 6, 1) / np.sqrt(2)
    return (f"fillStyle={kind};fillColor={colour};hachureGap={num(gap)};"
            f"fillWeight={num(lw)};hachureAngle={angle};")


# ---------------------------------------------------------------- the writer
class Drawio:
    def __init__(self, fig):
        self.fig = fig
        fig.canvas.draw()
        self.r = fig.canvas.get_renderer()
        self.k = 72.0 / fig.dpi                     # display px -> pt
        self.W = fig.get_figwidth() * 72
        self.H = fig.get_figheight() * 72
        self.cells = []
        self.skipped = {}

    # coordinates ------------------------------------------------------------
    def pt(self, xy):
        return xy[0] * self.k, self.H - xy[1] * self.k

    def pts(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.column_stack([xy[:, 0] * self.k, self.H - xy[:, 1] * self.k])

    # cells ------------------------------------------------------------------
    def vertex(self, x, y, w, h, style, value=""):
        cid = f"c{len(self.cells) + 2}"
        self.cells.append(
            f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" '
            f'parent="1"><mxGeometry x="{num(x)}" y="{num(y)}" width="{num(max(w, 0.01))}" '
            f'height="{num(max(h, 0.01))}" as="geometry"/></mxCell>')

    def edge(self, points, style):
        cid = f"c{len(self.cells) + 2}"
        (sx, sy), (tx, ty) = points[0], points[-1]
        mid = "".join(f'<mxPoint x="{num(x)}" y="{num(y)}"/>' for x, y in points[1:-1])
        arr = f'<Array as="points">{mid}</Array>' if mid else ""
        self.cells.append(
            f'<mxCell id="{cid}" value="" style={quoteattr(style)} edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{num(sx)}" y="{num(sy)}" as="sourcePoint"/>'
            f'<mxPoint x="{num(tx)}" y="{num(ty)}" as="targetPoint"/>{arr}'
            f'</mxGeometry></mxCell>')

    def paint(self, face, edge, lw, dashes=None, alpha=None):
        f, fo = hexa(face)
        e, eo = hexa(edge)
        if alpha is not None:
            fo, eo = round(fo * alpha), round(eo * alpha)
        if lw <= 0:
            e = None
        s = f"fillColor={f or 'none'};strokeColor={e or 'none'};"
        if f and fo < 100:
            s += f"fillOpacity={fo};"
        if e:
            s += f"strokeWidth={num(lw)};" + dash_style(dashes, lw)
            if eo < 100:
                s += f"strokeOpacity={eo};"
        return s, f is not None, e is not None

    def path_shape(self, path, paint, filled, stroked, extra=""):
        """Exact outline as a draw.io stencil (path in display px)."""
        verts = [self.pts(v) for v, _ in path.iter_segments(curves=True, simplify=False)]
        if not verts:
            return
        allv = np.vstack(verts)
        x0, y0 = allv.min(0)
        x1, y1 = allv.max(0)
        w, h = max(x1 - x0, 0.01), max(y1 - y0, 0.01)
        cmds = []
        for (v, code), p in zip(path.iter_segments(curves=True, simplify=False), verts):
            p = p - [x0, y0]
            if code == MPath.MOVETO:
                cmds.append(f'<move x="{num(p[0, 0])}" y="{num(p[0, 1])}"/>')
            elif code == MPath.LINETO:
                cmds.append(f'<line x="{num(p[0, 0])}" y="{num(p[0, 1])}"/>')
            elif code == MPath.CURVE3:
                cmds.append(f'<quad x1="{num(p[0, 0])}" y1="{num(p[0, 1])}" '
                            f'x2="{num(p[1, 0])}" y2="{num(p[1, 1])}"/>')
            elif code == MPath.CURVE4:
                cmds.append(f'<curve x1="{num(p[0, 0])}" y1="{num(p[0, 1])}" '
                            f'x2="{num(p[1, 0])}" y2="{num(p[1, 1])}" '
                            f'x3="{num(p[2, 0])}" y3="{num(p[2, 1])}"/>')
            elif code == MPath.CLOSEPOLY:
                cmds.append("<close/>")
        op = "<fillstroke/>" if filled and stroked else "<fill/>" if filled else "<stroke/>"
        xml = (f'<shape w="{num(w)}" h="{num(h)}" aspect="variable" strokewidth="inherit">'
               f'<foreground><path>{"".join(cmds)}</path>{op}</foreground></shape>')
        self.vertex(x0, y0, w, h, f"shape=stencil({stencil(xml)});html=1;{paint}{extra}")

    # recognisers --------------------------------------------------------------
    @staticmethod
    def axis_rect(path):
        """(x0, y0, x1, y1) if the path is an axis-aligned rectangle."""
        v = [s[0][-2:] for s in path.iter_segments(simplify=False)
             if s[1] in (MPath.MOVETO, MPath.LINETO)]
        codes = [s[1] for s in path.iter_segments(simplify=False)]
        if any(c in (MPath.CURVE3, MPath.CURVE4) for c in codes):
            return None
        v = np.array(v).reshape(-1, 2)
        if len(v) == 5 and np.allclose(v[0], v[-1]):
            v = v[:4]
        if len(v) != 4:
            return None
        xs, ys = np.unique(np.round(v[:, 0], 3)), np.unique(np.round(v[:, 1], 3))
        if len(xs) <= 2 and len(ys) <= 2:
            return v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()
        return None

    @staticmethod
    def is_circle(path):
        codes = [s[1] for s in path.iter_segments(curves=True, simplify=False)]
        if codes.count(MPath.CURVE4) < 4:
            return False
        v = path.vertices
        w, h = np.ptp(v[:, 0]), np.ptp(v[:, 1])
        return h > 0 and abs(w / h - 1) < 0.02

    # artists ------------------------------------------------------------------
    def patch(self, p, disp_path=None):
        path = disp_path if disp_path is not None else p.get_transform().transform_path(p.get_path())
        lw = p.get_linewidth()
        paint, filled, stroked = self.paint(p.get_facecolor() if p.get_fill() else None,
                                            p.get_edgecolor(), lw,
                                            getattr(p, "_dash_pattern", None), None)
        hcol = getattr(p, "_hatch_color", None)
        hatch = hatch_style(p.get_hatch(), hexa(hcol)[0],
                            getattr(p, "_hatch_linewidth", plt.rcParams["hatch.linewidth"]))
        rect = self.axis_rect(path)
        corner = 0.0
        if isinstance(p, FancyBboxPatch):
            bs = p.get_boxstyle()
            name = type(bs).__name__
            if name == "Round":
                rs = bs.rounding_size if bs.rounding_size is not None else bs.pad
                r_data = rs * p.get_mutation_scale()
                o = p.get_transform().transform([[0, 0], [r_data, 0]])
                corner = np.hypot(*(o[1] - o[0])) * self.k
                bb = path.get_extents()
                rect = (bb.x0, bb.y0, bb.x1, bb.y1)
            elif name != "Square":
                rect = None
        if rect is not None:
            (x0, y1), (x1, y0) = self.pt(rect[:2]), self.pt(rect[2:])
            base = "rounded=1;absoluteArcSize=1;arcSize=%s;" % num(2 * corner) if corner else \
                "rounded=0;"
            self.vertex(x0, y0, x1 - x0, y1 - y0, f"{base}whiteSpace=wrap;html=1;{paint}")
            if hatch:
                self.vertex(x0, y0, x1 - x0, y1 - y0, f"{base}html=1;strokeColor=none;{hatch}")
            return
        if isinstance(p, (Circle, Ellipse)) or self.is_circle(path):
            bb = path.get_extents()
            (x0, y1), (x1, y0) = self.pt((bb.x0, bb.y0)), self.pt((bb.x1, bb.y1))
            self.vertex(x0, y0, x1 - x0, y1 - y0, f"ellipse;whiteSpace=wrap;html=1;{paint}")
            if hatch:
                self.vertex(x0, y0, x1 - x0, y1 - y0, f"ellipse;html=1;strokeColor=none;{hatch}")
            return
        self.path_shape(path, paint, filled, stroked)
        if hatch:
            self.path_shape(path, "strokeColor=none;", True, False, hatch)

    ARROWS = {  # matplotlib ArrowStyle class -> (start marker, end marker, filled)
        "Curve": (None, None, 0), "CurveA": ("open", None, 0), "CurveB": (None, "open", 0),
        "CurveAB": ("open", "open", 0), "CurveFilledA": ("block", None, 1),
        "CurveFilledB": (None, "block", 1), "CurveFilledAB": ("block", "block", 1),
        "BracketA": ("box", None, 0), "BracketB": (None, "box", 0),
        "BracketAB": ("box", "box", 0), "BarAB": ("dash", "dash", 0),
    }

    def arrow(self, p):
        aname = type(p.get_arrowstyle()).__name__
        if aname not in self.ARROWS or p._posA_posB is None:
            return self.patch(p)          # Simple / Fancy / Wedge / path arrows: exact outline
        dpi_cor = self.r.points_to_pixels(1.0)
        pa, pb = p.get_transform().transform(np.asarray(p._posA_posB, float))
        conn = p.get_connectionstyle()(pa, pb, patchA=p.patchA, patchB=p.patchB,
                                       shrinkA=p.shrinkA * dpi_cor, shrinkB=p.shrinkB * dpi_cor)
        v, codes = conn.vertices, conn.codes
        curved = codes is not None and any(c in (MPath.CURVE3, MPath.CURVE4) for c in codes)
        pts = self.pts(v)
        if curved and len(v) == 3:        # arc3: one quadratic, control point in the middle
            straight = np.allclose(v[1], (v[0] + v[2]) / 2, atol=0.5)
            pts = pts[[0, 2]] if straight else pts
            curved = not straight
        start, end, fill = self.ARROWS[aname]
        ast = p.get_arrowstyle()
        lw = p.get_linewidth()
        size = max(getattr(ast, "head_length", 0.4) * p.get_mutation_scale() - lw, 1.5)
        e, eo = hexa(p.get_edgecolor())
        s = (f"html=1;rounded=0;{'curved=1;' if curved else ''}"
             f"strokeColor={e or 'none'};strokeWidth={num(lw)};"
             f"startArrow={start or 'none'};endArrow={end or 'none'};"
             f"startFill={fill};endFill={fill};startSize={num(size)};endSize={num(size)};"
             + dash_style(getattr(p, "_dash_pattern", None), lw))
        if eo < 100:
            s += f"opacity={eo};"
        self.edge(pts, s)

    def line(self, ln):
        path = ln.get_transform().transform_path(ln.get_path())
        v = path.vertices[np.isfinite(path.vertices).all(1)]
        lw = ln.get_linewidth()
        e, eo = hexa(ln.get_color())
        if ln.get_linestyle() not in ("None", "none", "", " ") and e and lw > 0 and len(v) > 1:
            s = (f"html=1;rounded=0;endArrow=none;startArrow=none;strokeColor={e};"
                 f"strokeWidth={num(lw)};" + dash_style(ln._dash_pattern, lw))
            if eo < 100:
                s += f"opacity={eo};"
            self.edge(self.pts(v), s)
        if ln.get_marker() not in (None, "None", "none", "", " "):
            mk = ln._marker
            mpath = mk.get_path()
            mtrans = mk.get_transform().scale(self.r.points_to_pixels(ln.get_markersize()))
            for x, y in v:
                t = mtrans + Affine2D().translate(x, y)
                disp = t.transform_path(mpath)
                paint, f, st = self.paint(ln.get_markerfacecolor() if mk.is_filled() else None,
                                          ln.get_markeredgecolor(), ln.get_markeredgewidth())
                if self.is_circle(disp):
                    bb = disp.get_extents()
                    (x0, y1), (x1, y0) = self.pt((bb.x0, bb.y0)), self.pt((bb.x1, bb.y1))
                    self.vertex(x0, y0, x1 - x0, y1 - y0, f"ellipse;html=1;{paint}")
                else:
                    self.path_shape(disp, paint, f, st)

    def collection(self, c):
        paths = c.get_paths()
        if not len(paths):
            return
        master = c.get_transform()
        trans = c.get_transforms()
        offsets = np.asarray(c.get_offsets())
        has_off = offsets.size and c.get_offset_transform() is not None
        disp_off = c.get_offset_transform().transform(offsets) if has_off else np.zeros((1, 2))
        n = max(len(paths), len(disp_off) if has_off else 1)
        fcs, ecs, lws = c.get_facecolor(), c.get_edgecolor(), c.get_linewidth()
        for i in range(n):
            t = Affine2D(trans[i % len(trans)]) if len(trans) else Affine2D()
            disp = (t + master).transform_path(paths[i % len(paths)])
            if has_off:
                disp = Affine2D().translate(*disp_off[i % len(disp_off)]).transform_path(disp)
            face = fcs[i % len(fcs)] if len(fcs) else None
            edge = ecs[i % len(ecs)] if len(ecs) else None
            lw = lws[i % len(lws)] if len(lws) else 0
            paint, f, st = self.paint(face, edge, lw)
            if not f and not st:
                continue
            if self.is_circle(disp):
                bb = disp.get_extents()
                (x0, y1), (x1, y0) = self.pt((bb.x0, bb.y0)), self.pt((bb.x1, bb.y1))
                self.vertex(x0, y0, x1 - x0, y1 - y0, f"ellipse;html=1;{paint}")
            else:
                self.path_shape(disp, paint, f, st)

    def text(self, t):
        if isinstance(t, Annotation) and t.arrow_patch is not None and t.arrow_patch.get_visible():
            self.arrow(t.arrow_patch)
        s = t.get_text()
        if not s.strip():
            return
        bp = t.get_bbox_patch()
        if bp is not None and bp.get_visible():
            self.patch(bp)
        rot = t.get_rotation()
        bb = t.get_window_extent(self.r)
        cx, cy = self.pt(((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2))
        if rot % 360:
            t.set_rotation(0)
            b0 = t.get_window_extent(self.r)
            t.set_rotation(rot)
            w, h = b0.width * self.k, b0.height * self.k
        else:
            w, h = bb.width * self.k, bb.height * self.k
        fp = t.get_fontproperties()
        try:
            family = font_manager.get_font(font_manager.findfont(fp)).family_name
        except Exception:  # noqa: BLE001
            family = fp.get_family()[0]
        c, co = hexa(t.get_color())
        align = {"left": "left", "right": "right"}.get(t.get_horizontalalignment(), "center")
        if "\n" in s:
            align = {"left": "left", "right": "right"}.get(t._get_multialignment() or
                                                           t.get_horizontalalignment(), "center")
        bold = 1 if str(fp.get_weight()) in ("bold", "heavy", "black", "semibold", "demibold") \
            or (isinstance(fp.get_weight(), int) and fp.get_weight() >= 600) else 0
        ital = 2 if fp.get_style() in ("italic", "oblique") else 0
        st = (f"text;html=1;whiteSpace=nowrap;spacing=0;align={align};verticalAlign=middle;"
              f"strokeColor=none;fillColor=none;fontFamily={family};"
              f"fontSize={num(fp.get_size_in_points())};fontColor={c or '#000000'};"
              f"fontStyle={bold | ital};")
        if family in GOOGLE_FONTS:
            st += f"fontSource={quote(GOOGLE_FONTS[family], safe='')};"
        if co < 100:
            st += f"textOpacity={co};"
        if rot % 360:
            st += f"rotation={num(-rot)};"
        self.vertex(cx - w / 2, cy - h / 2, w, h, st, label_html(s))

    # traversal ----------------------------------------------------------------
    def walk(self, artists):
        for a in sorted(artists, key=lambda a: a.get_zorder()):
            if not a.get_visible():
                continue
            if isinstance(a, plt.Axes):
                kids = [k for k in a.get_children()
                        if not (isinstance(k, (Spine, Axis)) or k is a.patch)]
                if a.axison:
                    self.skipped["axis decorations"] = self.skipped.get("axis decorations", 0) + 1
                self.walk(kids)
            elif isinstance(a, FancyArrowPatch):
                self.arrow(a)
            elif isinstance(a, Patch):
                self.patch(a)
            elif isinstance(a, Text):
                self.text(a)
            elif isinstance(a, Line2D):
                self.line(a)
            elif isinstance(a, Collection):
                self.collection(a)
            else:
                name = type(a).__name__
                if not isinstance(a, Legend):
                    self.skipped[name] = self.skipped.get(name, 0) + 1

    def xml(self, name):
        fig_kids = [a for a in self.fig.get_children() if a is not self.fig.patch]
        self.walk(fig_kids)
        bg, _ = hexa(self.fig.patch.get_facecolor())
        model = (f'<mxGraphModel dx="0" dy="0" grid="0" gridSize="5" guides="1" tooltips="1" '
                 f'connect="1" arrows="1" fold="1" page="1" pageScale="1" '
                 f'pageWidth="{num(self.W)}" pageHeight="{num(self.H)}" '
                 f'background="{bg or "none"}" math="0" shadow="0"><root>'
                 f'<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(self.cells) +
                 "</root></mxGraphModel>")
        return (f'<mxfile host="IMPRESS to_drawio.py"><diagram name="{name}" id="{name}">'
                f"{model}</diagram></mxfile>\n")


def capture(name):
    """Run a diagram script's main() and return its figure (nothing is saved)."""
    figs = []
    original = style.save
    style.save = lambda fig, *args, **kwargs: figs.append(fig)
    try:
        importlib.import_module(name).main()
    finally:
        style.save = original
    return figs[-1]


def main():
    names = sys.argv[1:] or DIAGRAMS
    for name in names:
        fig = capture(name)
        d = Drawio(fig)
        out = style.FIGURES / f"{name}.drawio"
        out.write_text(d.xml(name))
        plt.close(fig)
        extra = f" (skipped: {d.skipped})" if d.skipped else ""
        print(f"Saved: {out}  [{len(d.cells)} cells]{extra}")


if __name__ == "__main__":
    main()
