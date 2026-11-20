"""ACM figure style shared by all paper figures (PVLDB = acmart sigconf).

Format: sized and set for the acmart sigconf page -- single column
241.15 pt (3.34 in), full text width 506.3 pt (7.01 in) -- in Linux Libertine,
the acmart body face (maths upright in Libertine, no italic; newtxmath's libertine
option), 8 pt text against the 9 pt body; a full 0.5 pt box with inward major
and minor ticks on all four sides, no gridlines, thin 1 pt lines, frameless
legends, 600 dpi raster output and vector PDF with embedded TrueType fonts.
Libertine ships as CFF OpenType, which matplotlib embeds with a mismatched font
type, so it is converted once to TrueType outlines (cached in FONT_CACHE).

Colours: Paul Tol's "bright" qualitative scheme (colour-blind safe), with one
colour per entity used identically in every figure. Every bar and marker has
a thin black outline, and lines also differ by marker, so figures remain
readable in grayscale print.

    import style
    style.apply()
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.2))
    ...
    style.save(fig, "figure_name")      # -> benchmarks/plots/figure_name.{pdf,png}
"""
import glob
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import FIGURES, PLOTS

# acmart sigconf widths (inches; TeX points are 1/72.27 in).
COLUMN = 241.147 / 72.27     # \columnwidth
DOUBLE = 506.295 / 72.27     # \textwidth

INK = "black"
INK_2 = "black"
MUTED = "#555555"
SURFACE = "white"
EDGE = "black"
EDGE_WIDTH = 0.5

# ---------------------------------------------------------------------------
# One colour per entity (Paul Tol "bright" + vibrant orange for a 7th system)
# ---------------------------------------------------------------------------
PIM = "#4477AA"          # PIM / PIM_FERMAT / IMPRESS (our system)
CPU = "#DDAA33"          # CPU (EMVP on fflas-ffpack); Tol high-contrast ochre
PIM_RNS = "#228833"
PIM_P24 = "#009988"      # Tol vibrant teal: Limb kernel, any p <= 2^24
PIM_NAIVE = "#AA3377"
CPU_FFLAS = "#CCBB44"
COMPASS = "#66CCEE"
HE_CLUSTER = "#EE7733"
PLAINTEXT = "black"

# Concept figures (ann_overview, bin_layout, encrypted_bin_layout,
# impress_workflow): clusters 1-4 keep one colour each; encrypted data is grey,
# hatched in the colour of the cluster (or bin result) it holds.
CLUSTER = [PIM, "#CC6677", "#44AA99", "#AA3377"]   # blue, rose, teal, purple
ENC = "#DDDDDD"
ENC_HATCH = "//////"

# Pipeline stages around EMVP are neutral grays; the EMVP stage itself takes
# the colour of the backend that ran it.
STAGE = {
    "encrypt": "#BBBBBB",
    "communication": "#E5E5E5",
    "decrypt": "#777777",
    "rank": "#333333",
}

# Reference lines (baselines, bounds): black/gray, told apart by dash.
REFERENCE = {
    "Bruteforce": {"color": "black", "linestyle": (0, (1, 1))},
    "BM25": {"color": "#555555", "linestyle": (0, (4, 1.5))},
    "TF-IDF": {"color": "#999999", "linestyle": (0, (5, 1.5, 1, 1.5))},
}

# Kernels are named after their arithmetic: Generic (emulated 32-bit modular
# multiply), Fermat (p = 2^16 + 1, shift reduction), Limb (8-bit limbs on the
# native 8x8 multiplier), RNS (8-bit residues); the CPU baseline is
# fflas-ffpack (CPU_FFLAS).
LABEL = {
    "PIM": "PIM",
    "CPU": "CPU",
    "PIM_FERMAT": r"PIM$_\mathrm{Fermat}$",
    "PIM_RNS": r"PIM$_\mathrm{RNS}$",
    "PIM_P24": r"PIM$_\mathrm{Limb}$",
    "PIM_FERMAT16": r"PIM$_\mathrm{Fermat}$",
    "PIM_RNS_CRT": r"PIM$_\mathrm{RNS{-}CRT}$",
    "PIM_NAIVE": r"PIM$_\mathrm{Generic}$",
    "CPU_FFLAS": r"CPU$_\mathrm{FFLAS}$",
}

MARKER = {
    "PIM": "o", "PIM_FERMAT": "o", "IMPRESS": "o",
    "PIM_RNS": "s", "PIM_NAIVE": "^",
    "CPU": "D", "Compass": "h", "HE-cluster": "^", "Plaintext": "D",
}

LINE_WIDTH = 1.0
MARKER_SIZE = 3.5


LIBERTINE_OTF = "/usr/share/fonts/opentype/linux-libertine/LinLibertine_{}.otf"
LIBERTINE_FACES = ("R", "RI", "RB", "RBI")   # regular, italic, bold, bold italic
LIBERTINE = "Linux Libertine T"             # family name of the TrueType copies
FONT_CACHE = Path.home() / ".cache" / "impress-fonts"


def _libertine_ttf(face):
    """TrueType copy of one Libertine face (cubic CFF outlines -> quadratic
    glyf), renamed so matplotlib never picks the system OpenType file."""
    dst = FONT_CACHE / f"LinLibertineT_{face}.ttf"
    if dst.is_file():
        return dst
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    font = TTFont(LIBERTINE_OTF.format(face))
    order = font.getGlyphOrder()
    outlines = font.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(outlines)
        outlines[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    font["glyf"], font["loca"] = glyf, newTable("loca")
    font["head"].glyphDataFormat = 0
    for tag in ("CFF ", "VORG"):
        if tag in font:
            del font[tag]
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.maxZones, maxp.maxTwilightPoints, maxp.maxStorage = 1, 0, 0
    maxp.maxFunctionDefs = maxp.maxInstructionDefs = maxp.maxStackElements = 0
    maxp.maxSizeOfInstructions = maxp.maxComponentElements = 0
    font["maxp"] = maxp
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    for rec in font["name"].names:
        if rec.nameID in (1, 3, 4, 6, 16, 18):
            text = rec.toUnicode()
            rec.string = (text.replace("Linux Libertine O", LIBERTINE)
                          .replace("LinLibertineO", "LinLibertineT"))
    font.sfntVersion = "\000\001\000\000"
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    font.save(tmp)
    tmp.replace(dst)
    return dst


def _register_fonts():
    """Linux Libertine (TrueType copies) for the figures; Times New Roman for
    fallbacks and lining digits, visible even when matplotlib's font cache
    predates its installation. Returns whether Libertine is available."""
    patterns = ["/usr/share/fonts/**/Times_New_Roman*.ttf",
                "/Library/Fonts/Times New Roman*.ttf",
                "C:/Windows/Fonts/times*.ttf"]
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            try:
                font_manager.fontManager.addfont(path)
            except (OSError, RuntimeError):
                pass
    try:
        for face in LIBERTINE_FACES:
            font_manager.fontManager.addfont(str(_libertine_ttf(face)))
        return True
    except Exception as exc:  # fonts or fontTools missing: fall back to Times
        print(f"style: Linux Libertine unavailable ({exc}); using Times")
        return False


GARAMOND = "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-{}.ttf"


def concept_fonts():
    """EB Garamond for the concept figures (ann_overview, bin_layout,
    encrypted_bin_layout); call after apply(). Maths in Garamond too
    (custom mathtext), so symbols match the labels. The performance figures
    keep Libertine to match the body text."""
    for face in ("Regular", "Italic", "Bold"):
        try:
            font_manager.fontManager.addfont(GARAMOND.format(face))
        except (OSError, RuntimeError):
            return  # not installed: keep Libertine
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["EB Garamond", LIBERTINE, "Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "EB Garamond",
        "mathtext.it": "EB Garamond",          # upright letters in maths
        "mathtext.bf": "EB Garamond:bold",
        "mathtext.fallback": "stix",   # glyphs Garamond lacks (×, ~, →): serif, not DejaVu
    })


def apply():
    """Install the ACM rcParams."""
    libertine = _register_fonts()
    maths = ({"mathtext.fontset": "custom", "mathtext.rm": LIBERTINE,
              "mathtext.it": LIBERTINE, "mathtext.bf": f"{LIBERTINE}:bold",
              "mathtext.fallback": "stix"} if libertine else
             {"mathtext.fontset": "stix", "mathtext.default": "rm"})
    mpl.rcParams.update({
        # Type: Linux Libertine (the acmart face), 8 pt against the 9 pt body;
        # maths upright in Libertine (no italic), STIX for symbols Libertine lacks.
        "font.family": "serif",
        "font.serif": [LIBERTINE, "Times New Roman", "Times", "Nimbus Roman",
                       "STIXGeneral", "DejaVu Serif"],
        **maths,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.titleweight": "normal",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        # Axes: full thin box, inward ticks on all sides, minor ticks.
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlepad": 4,
        "axes.labelpad": 2,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=[PIM, CPU, PIM_RNS, PIM_NAIVE, CPU_FFLAS]),
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.color": INK,
        "ytick.color": INK,
        # Marks.
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "patch.linewidth": EDGE_WIDTH,
        "hatch.linewidth": HATCH_WIDTH,
        # Legend.
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handleheight": 0.7,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        # Output.
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def categorical_x(ax):
    """Categorical x axis: no minor ticks and no ticks between categories."""
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="major", top=False, bottom=False)


def bar_kwargs(color):
    """Bar fill with the thin black outline used throughout."""
    return {"color": color, "edgecolor": EDGE, "linewidth": EDGE_WIDTH}


def line_kwargs(color, marker):
    """Line with outlined markers."""
    return {"color": color, "marker": marker, "markersize": MARKER_SIZE,
            "markeredgecolor": EDGE, "markeredgewidth": 0.4,
            "linewidth": LINE_WIDTH}


# ---------------------------------------------------------------------------
# Kernel encoding shared by the performance figures. Hue = platform (PIM blue,
# CPU ochre); bars: lightness + hatch = kernel (reads in greyscale; the main
# kernel, PIM Fermat, is the only solid dark bar); lines: marker + dash =
# kernel in the platform hue (pale tints do not show as lines).
# ---------------------------------------------------------------------------
PIM_LIGHT = "#77AADD"    # Tol light blue
PIM_PALE = "#BBCCEE"     # Tol pale blue
CPU_PALE = "#EEDD88"     # Tol light yellow (pale ochre)
HATCH_WIDTH = 0.5

# kernel -> (LABEL key, bar face, bar hatch, line colour, marker, dash)
KERNEL = {
    "fermat": ("PIM_FERMAT16", PIM, None, PIM, "o", "-"),
    "limb": ("PIM_P24", PIM_LIGHT, "////", PIM, "s", (0, (4, 1.5))),
    "rns": ("PIM_RNS", PIM_PALE, "xxxx", PIM, "^", (0, (1.5, 1))),
    "generic": ("PIM_NAIVE", "white", "....", PIM, "v", (0, (4, 1, 1, 1))),
    "fflas": ("CPU_FFLAS", CPU, None, CPU, "D", "-"),
}
# Supported primes, for legends that carry them.
KERNEL_PRIMES = {"fermat": "p = 65537", "limb": r"p < $2^{24}$", "rns": "any p",
                 "generic": "any p"}


def kernel_label(key, primes=False):
    label = LABEL[KERNEL[key][0]]
    return f"{label} ({KERNEL_PRIMES[key]})" if primes and key in KERNEL_PRIMES else label


def kernel_bar(key):
    """ax.bar kwargs for a kernel (face, hatch, outline)."""
    _, face, hatch, _, _, _ = KERNEL[key]
    return {**bar_kwargs(face), "hatch": hatch}


def kernel_line(key):
    """ax.plot kwargs for a kernel (platform hue, kernel marker and dash)."""
    _, _, _, color, marker, dash = KERNEL[key]
    return {**line_kwargs(color, marker), "linestyle": dash}


def kernel_patches(keys, primes=False):
    """Legend handles for bar figures."""
    from matplotlib.patches import Patch

    # facecolor, not color: Patch(color=) would also recolour the edge and hatch.
    return [Patch(label=kernel_label(k, primes), facecolor=KERNEL[k][1], hatch=KERNEL[k][2],
                  edgecolor=EDGE, linewidth=EDGE_WIDTH) for k in keys]


def row_major(handles, ncol):
    """Reorder legend handles so they read row by row (matplotlib fills a
    multi-column legend column by column)."""
    rows = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    return [r[c] for c in range(ncol) for r in rows if c < len(r)]


def kernel_lines(keys, primes=False):
    """Legend handles for line figures."""
    from matplotlib.lines import Line2D

    return [Line2D([], [], label=kernel_label(k, primes), **kernel_line(k)) for k in keys]


def top_legend(fig, handles, ncol=None):
    """One legend row (or ncol columns) above all panels."""
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               ncol=ncol or len(handles), frameon=False)


def reference_line(ax, y=1.0):
    """Dashed reference (e.g. 1x speedup) drawn over the bars."""
    ax.axhline(y, color="black", linewidth=0.8, linestyle=(0, (4, 2)), zorder=3)


def value_label(ax, x, y, text, fontsize=6.5):
    """Small label just above a bar top or marker."""
    ax.annotate(text, (x, y), xytext=(0, 1.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=fontsize)


def y_grid(ax):
    """Faint horizontal grid behind the marks."""
    ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.4)
    ax.set_axisbelow(True)


def subcaption(ax, xlabel, panel):
    """x label with an "(a)" subcaption under it."""
    ax.set_xlabel(f"{xlabel}\n{panel}", linespacing=1.6)


def grouped_x(n_groups, n_bars, slot=0.16, gap=0.35):
    """Group centres, bar offsets and pitch for grouped bars."""
    import numpy as np

    pitch = n_bars * slot + gap
    centres = np.arange(n_groups, dtype=float) * pitch
    offsets = [(i - (n_bars - 1) / 2.0) * slot for i in range(n_bars)]
    return centres, offsets, pitch


def save(fig, stem, out_dir=PLOTS):
    """Write <out_dir>/<stem>.pdf (vector, no timestamp) and .png (600 dpi):
    benchmarks/plots/ for plots, benchmarks/figures/ (FIGURES) for diagrams."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png)
    plt.close(fig)
    print("Saved:", pdf)
    print("Saved:", png)
