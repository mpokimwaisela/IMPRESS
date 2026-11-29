import glob
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import PLOTS

COLUMN = 241.147 / 72.27
DOUBLE = 506.295 / 72.27

INK = "black"
INK_2 = "black"
MUTED = "#555555"
SURFACE = "white"
EDGE = "black"
EDGE_WIDTH = 0.5

PIM = "#4477AA"
CPU = "#DDAA33"
PIM_RNS = "#228833"
PIM_P24 = "#009988"
PIM_NAIVE = "#AA3377"
CPU_FFLAS = "#CCBB44"
COMPASS = "#EE7733"
HE_CLUSTER = "#EE7733"
PLAINTEXT = "black"

CLUSTER = [PIM, "#CC6677", "#44AA99", "#AA3377"]
ENC = "#DDDDDD"
ENC_HATCH = "//////"

STAGE = {
    "encrypt": "#BBBBBB",
    "communication": "#E5E5E5",
    "decrypt": "#777777",
    "rank": "#333333",
}

REFERENCE = {
    "Bruteforce": {"color": "black", "linestyle": (0, (1, 1))},
    "BM25": {"color": "#555555", "linestyle": (0, (4, 1.5))},
    "TF-IDF": {"color": "#999999", "linestyle": (0, (5, 1.5, 1, 1.5))},
}

LABEL = {
    "PIM": "PIM",
    "CPU": "CPU",
    "PIM_FERMAT": r"PIM$_\mathrm{Fermat}$",
    "PIM_RNS": r"PIM$_\mathrm{RNS}$",
    "PIM_P24": r"PIM$_\mathrm{Limb}$",
    "PIM_FERMAT16": r"PIM$_\mathrm{Fermat}$",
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
LIBERTINE_FACES = ("R", "RI", "RB", "RBI")
LIBERTINE = "Linux Libertine T"
FONT_CACHE = Path.home() / ".cache" / "impress-fonts"


def _libertine_ttf(face):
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
    except Exception as exc:
        print(f"style: Linux Libertine unavailable ({exc}); using Times")
        return False


GARAMOND = "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-{}.ttf"


def concept_fonts():
    for face in ("Regular", "Italic", "Bold"):
        try:
            font_manager.fontManager.addfont(GARAMOND.format(face))
        except (OSError, RuntimeError):
            return
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["EB Garamond", LIBERTINE, "Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "EB Garamond",
        "mathtext.it": "EB Garamond",
        "mathtext.bf": "EB Garamond:bold",
        "mathtext.fallback": "stix",
    })


def apply():
    libertine = _register_fonts()
    maths = ({"mathtext.fontset": "custom", "mathtext.rm": LIBERTINE,
              "mathtext.it": LIBERTINE, "mathtext.bf": f"{LIBERTINE}:bold",
              "mathtext.fallback": "stix"} if libertine else
             {"mathtext.fontset": "stix", "mathtext.default": "rm"})
    mpl.rcParams.update({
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
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "patch.linewidth": EDGE_WIDTH,
        "hatch.linewidth": HATCH_WIDTH,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handleheight": 0.7,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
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
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="major", top=False, bottom=False)


def bar_kwargs(color):
    return {"color": color, "edgecolor": EDGE, "linewidth": EDGE_WIDTH}


def line_kwargs(color, marker):
    return {"color": color, "marker": marker, "markersize": MARKER_SIZE,
            "markeredgecolor": EDGE, "markeredgewidth": 0.4,
            "linewidth": LINE_WIDTH}


PIM_LIGHT = "#77AADD"
PIM_PALE = "#BBCCEE"
CPU_PALE = "#EEDD88"
HATCH_WIDTH = 0.5

KERNEL = {
    "fermat": ("PIM_FERMAT16", PIM, None, PIM, "o", "-"),
    "limb": ("PIM_P24", PIM_LIGHT, "////", PIM, "s", (0, (4, 1.5))),
    "rns": ("PIM_RNS", PIM_PALE, "xxxx", PIM, "^", (0, (1.5, 1))),
    "generic": ("PIM_NAIVE", "white", "....", PIM, "v", (0, (4, 1, 1, 1))),
    "fflas": ("CPU_FFLAS", CPU, None, CPU, "D", "-"),
}
KERNEL_PRIMES = {"fermat": "p = 65537", "limb": r"p < $2^{24}$", "rns": "any p",
                 "generic": "any p"}


def kernel_label(key, primes=False):
    label = LABEL[KERNEL[key][0]]
    return f"{label} ({KERNEL_PRIMES[key]})" if primes and key in KERNEL_PRIMES else label


def kernel_bar(key):
    _, face, hatch, _, _, _ = KERNEL[key]
    return {**bar_kwargs(face), "hatch": hatch}


def kernel_line(key):
    _, _, _, color, marker, dash = KERNEL[key]
    return {**line_kwargs(color, marker), "linestyle": dash}


def kernel_patches(keys, primes=False):
    from matplotlib.patches import Patch

    return [Patch(label=kernel_label(k, primes), facecolor=KERNEL[k][1], hatch=KERNEL[k][2],
                  edgecolor=EDGE, linewidth=EDGE_WIDTH) for k in keys]


def row_major(handles, ncol):
    rows = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    return [r[c] for c in range(ncol) for r in rows if c < len(r)]


def kernel_lines(keys, primes=False):
    from matplotlib.lines import Line2D

    return [Line2D([], [], label=kernel_label(k, primes), **kernel_line(k)) for k in keys]


def top_legend(fig, handles, ncol=None):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               ncol=ncol or len(handles), frameon=False)


def reference_line(ax, y=1.0):
    ax.axhline(y, color="black", linewidth=0.8, linestyle=(0, (4, 2)), zorder=3)


def value_label(ax, x, y, text, fontsize=6.5):
    ax.annotate(text, (x, y), xytext=(0, 1.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=fontsize)


def y_grid(ax):
    ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.4)
    ax.set_axisbelow(True)


def subcaption(ax, xlabel, panel):
    ax.set_xlabel(f"{xlabel}\n{panel}", linespacing=1.6)


def grouped_x(n_groups, n_bars, slot=0.16, gap=0.35):
    import numpy as np

    pitch = n_bars * slot + gap
    centres = np.arange(n_groups, dtype=float) * pitch
    offsets = [(i - (n_bars - 1) / 2.0) * slot for i in range(n_bars)]
    return centres, offsets, pitch


def save(fig, stem, out_dir=PLOTS, png=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None})
    print("Saved:", pdf)
    if png:
        fig.savefig(out_dir / f"{stem}.png")
        print("Saved:", out_dir / f"{stem}.png")
    plt.close(fig)
