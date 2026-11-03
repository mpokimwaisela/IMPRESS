"""Shared style for the paper figures: one theme, one colour per entity.

Every figure imports this module so the same system always has the same
colour, marker and label. Colours come from a colour-blind-validated
categorical palette (checked with the dataviz palette validator: every pair
that appears side by side in a figure passes the CVD and normal-vision
separation floors; scatter markers add shape as a second channel).

    import style
    style.apply()
    ...
    style.save(fig, out_dir, "figure_name")
"""
import glob
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# Ink and chrome
# ---------------------------------------------------------------------------
INK = "#1d1d1b"          # titles, primary text
INK_2 = "#52514e"        # axis labels, secondary text
MUTED = "#898781"        # annotations, reference text
GRID = "#e4e3dd"         # hairline gridlines
AXIS = "#9a9890"         # spines and ticks
SURFACE = "#ffffff"      # figure background; also the gap between bars

# ---------------------------------------------------------------------------
# Entities: one colour each, used identically in every figure
# ---------------------------------------------------------------------------
PIM = "#2a78d6"          # PIM / PIM_FERMAT / IMPRESS (our system)
CPU = "#eb6834"          # CPU (optimised AVX2 EMVP)
PIM_RNS = "#1baf7a"
PIM_NAIVE = "#e87ba4"
CPU_FFLAS = "#6250d6"
COMPASS = "#e34948"
HE_CLUSTER = "#008300"
PLAINTEXT = "#52514e"    # reference system: neutral

# Pipeline stages around EMVP are context, so they are neutral grays; the
# EMVP stage itself takes the colour of the backend that ran it.
STAGE = {
    "encrypt": "#b4b2aa",
    "communication": "#d9d8d1",
    "decrypt": "#77756f",
    "rank": "#3f3e3b",
}

# Reference lines (baselines, bounds) are gray and told apart by dash.
REFERENCE = {
    "Bruteforce": {"color": "#3f3e3b", "linestyle": (0, (1, 1.5))},
    "BM25": {"color": "#77756f", "linestyle": (0, (5, 2))},
    "TF-IDF": {"color": "#a8a69e", "linestyle": (0, (6, 2, 1, 2))},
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

# Marker per entity (shape is the second identity channel).
MARKER = {
    "PIM": "o", "PIM_FERMAT": "o", "IMPRESS": "o",
    "PIM_RNS": "s", "PIM_NAIVE": "^",
    "CPU": "D", "Compass": "s", "HE-cluster": "^", "Plaintext": "D",
}

LINE_WIDTH = 1.8
MARKER_SIZE = 6.5
BAR_GAP = 0.8            # white gap (pt) between touching bars/segments


def _register_fonts():
    """Make Arial / Liberation Sans visible even when matplotlib's font cache
    predates their installation."""
    patterns = ["/usr/share/fonts/**/Arial*.ttf", "/usr/share/fonts/**/arial*.ttf",
                "/usr/share/fonts/**/LiberationSans-*.ttf",
                "/Library/Fonts/Arial*.ttf", "C:/Windows/Fonts/arial*.ttf"]
    for pattern in patterns:
        for path in glob.glob(pattern, recursive=True):
            try:
                font_manager.fontManager.addfont(path)
            except (OSError, RuntimeError):
                pass


def apply():
    """Install the shared rcParams."""
    _register_fonts()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.cal": "Arial",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.titlecolor": INK,
        "axes.labelsize": 10,
        "axes.labelcolor": INK_2,
        "axes.labelpad": 4,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": SURFACE,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "legend.fontsize": 9,
        "legend.labelcolor": INK_2,
        "legend.frameon": False,
        "legend.handlelength": 1.2,
        "legend.handleheight": 0.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "patch.linewidth": 0,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def bar_kwargs(color):
    """Fill + thin surface-coloured edge: the gap between touching bars."""
    return {"color": color, "edgecolor": SURFACE, "linewidth": BAR_GAP}


def line_kwargs(color, marker):
    """Line with markers ringed in the surface colour."""
    return {"color": color, "marker": marker, "markersize": MARKER_SIZE,
            "markeredgecolor": SURFACE, "markeredgewidth": 1.0,
            "linewidth": LINE_WIDTH}


def legend_above(fig_or_ax, handles=None, labels=None, ncol=None, y=1.0):
    """One-row legend centred above the plot area."""
    kwargs = {"loc": "lower center", "bbox_to_anchor": (0.5, y), "frameon": False}
    if handles is not None:
        kwargs["handles"] = handles
        if labels is not None:
            kwargs["labels"] = labels
        kwargs["ncol"] = ncol or len(handles)
    return fig_or_ax.legend(**kwargs)


def save(fig, out_dir, stem):
    """Write <stem>.pdf and <stem>.png; the PDF carries no timestamp so
    re-rendering unchanged data gives byte-identical files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", pdf)
    print("Saved:", png)
