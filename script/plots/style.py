"""IEEE journal figure style shared by all paper figures.

Format: the IEEE style of SciencePlots (`science` + `ieee`), reproduced here
so no extra package is needed -- Times 8 pt text, single-column 3.5 in /
double-column 7.16 in widths, a full 0.5 pt box with inward major and minor
ticks on all four sides, no gridlines, thin 1 pt lines, frameless legends,
600 dpi raster output and vector PDF with embedded TrueType fonts.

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

from common import PLOTS

# IEEE figure widths (inches).
COLUMN = 3.5
DOUBLE = 7.16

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
CPU = "#EE6677"          # CPU (optimised AVX2 EMVP)
PIM_RNS = "#228833"
PIM_NAIVE = "#AA3377"
CPU_FFLAS = "#CCBB44"
COMPASS = "#66CCEE"
HE_CLUSTER = "#EE7733"
PLAINTEXT = "black"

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

LABEL = {
    "PIM": "PIM",
    "CPU": "CPU",
    "PIM_FERMAT": r"PIM$_\mathrm{FERMAT}$",
    "PIM_RNS": r"PIM$_\mathrm{RNS}$",
    "PIM_NAIVE": r"PIM$_\mathrm{NAIVE}$",
    "CPU_OPT": r"CPU$_\mathrm{OPT}$",
    "CPU_FFLAS": r"CPU$_\mathrm{FFLAS}$",
}

MARKER = {
    "PIM": "o", "PIM_FERMAT": "o", "IMPRESS": "o",
    "PIM_RNS": "s", "PIM_NAIVE": "^",
    "CPU": "D", "Compass": "s", "HE-cluster": "^", "Plaintext": "D",
}

LINE_WIDTH = 1.0
MARKER_SIZE = 3.5


def _register_fonts():
    """Make Times New Roman visible even when matplotlib's font cache
    predates its installation."""
    patterns = ["/usr/share/fonts/**/Times_New_Roman*.ttf",
                "/Library/Fonts/Times New Roman*.ttf",
                "C:/Windows/Fonts/times*.ttf"]
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            try:
                font_manager.fontManager.addfont(path)
            except (OSError, RuntimeError):
                pass


def apply():
    """Install the IEEE rcParams."""
    _register_fonts()
    mpl.rcParams.update({
        # Type: Times, 8 pt (IEEE body size), STIX maths to match.
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral",
                       "DejaVu Serif"],
        "mathtext.fontset": "stix",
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


def save(fig, stem):
    """Write benchmarks/plots/<stem>.pdf (vector, no timestamp) and .png
    (600 dpi). Every figure goes to that one folder."""
    out_dir = PLOTS
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png)
    plt.close(fig)
    print("Saved:", pdf)
    print("Saved:", png)
