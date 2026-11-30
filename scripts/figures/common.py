"""Shared figure code: ACM plot style, colours, and loading of experiment results."""

from pathlib import Path
import csv
import glob

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "results" / "figures"
DATA = ROOT / "results" / "data"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def latest(experiment):
    runs = sorted(r for r in (DATA / experiment).glob("*Z-*") if r.is_dir())
    if not runs:
        raise SystemExit(f"no `{experiment}` run in {DATA}")
    return runs[-1]


LATENCY_QUERIES = 10
CPU_QUERIES = 20


def timed_row(run, backend):
    return run_queries(run) == (CPU_QUERIES if backend == "cpu" else LATENCY_QUERIES)


def run_queries(run):

    for name, column in (
        ("kernels.csv", "queries"),
        ("client.csv", "num_queries"),
        ("server.csv", "samples"),
    ):
        path = Path(run) / name
        if path.is_file():
            row = next(iter(read_csv(path)), None)
            if row and row.get(column):
                return int(float(row[column]))
    return None


def latest_labelled(experiment, label, queries=None):
    runs = sorted((DATA / experiment).glob(f"*-{label}"))
    if queries is not None:
        allowed = queries if isinstance(queries, tuple) else (queries,)
        runs = [r for r in runs if run_queries(r) in allowed]
    if not runs:
        raise SystemExit(
            f"no `{experiment}` run labelled {label!r}"
            + (f" with {queries} queries" if queries is not None else "")
        )
    return runs[-1]


NETWORKS = {
    "fast": {"gbps": 3.0, "rtt_ms": 1.0, "label": "3 Gb/s, 1 ms RTT"},
    "slow": {"gbps": 0.4, "rtt_ms": 80.0, "label": "400 Mb/s, 80 ms RTT"},
}


SEARCH = DATA / "search"
BASELINES = DATA / "baselines"


DATASETS_DIR = ROOT / "datasets"
DATASETS_JSON = DATA / "datasets.json"


def _size(path):
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size if path.is_file() else None


def _first_config(path):
    import json

    return next(iter(json.loads(path.read_text()).values())) if path.is_file() else None


def _facts(name):
    import json

    ds, facts = DATASETS_DIR / name, {}
    for folder in sorted((ds / "ivf").glob("K=*")):
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("prime", 65537) == 65537 and not meta.get("chunks_fixed"):
            state = folder / "impress_state.bin"
            payload = state.with_name(state.name + ".payload.bin")
            if state.is_file() and payload.is_file():
                facts["impress"] = {
                    "index": folder.name,
                    "state_bytes": state.stat().st_size,
                    "payload_bytes": payload.stat().st_size,
                    "points": meta["points"],
                    "dim": meta["dim"],
                }
            break
    comp = ds / "compass"
    if (cfg := _first_config(comp / "config_ring.json")) is not None:
        facts["compass"] = {
            "config": cfg,
            "client_bytes": (_size(comp / "snap" / "client") or 0) + (_size(comp / "pq.index") or 0),
            "server_bytes": _size(comp / "snap" / "server"),
        }
    if (cfg := _first_config(comp / "cluster_config.json")) is not None:
        facts["he_cluster"] = {
            "config": cfg,
            "client_bytes": sum(
                _size(comp / "cluster" / f) or 0 for f in ("centroids.index", "assignment.bin")
            ),
        }
    return facts


_FACTS = None


def dataset_facts():
    import json

    global _FACTS
    if _FACTS is None:
        if DATASETS_DIR.is_dir():
            names = sorted(p.name for p in DATASETS_DIR.iterdir() if p.is_dir())
            _FACTS = {n: f for n in names if (f := _facts(n))}
            DATASETS_JSON.write_text(json.dumps(_FACTS, indent=1, sort_keys=True) + "\n")
        else:
            _FACTS = json.loads(DATASETS_JSON.read_text()) if DATASETS_JSON.is_file() else {}
    return _FACTS


def quality_curves(label="paper"):

    run = latest_labelled("quality", label)
    curves, ceiling = {}, {}
    for r in read_csv(run / "quality.csv"):
        if r["stage"] == "exhaustive":
            ceiling[r["dataset"]] = float(r["mrr_at10"])
        elif r["C"]:
            curves.setdefault((r["dataset"], r["stage"]), {})[int(r["C"])] = (
                float(r["recall_exact"]),
                float(r["mrr_at10"]),
            )
    return curves, ceiling


def interp_log(points, x):
    import math

    xs = sorted(points)
    if x in points:
        return points[x]
    for a, b in zip(xs, xs[1:]):
        if a < x < b:
            t = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a))
            return tuple(pa + t * (pb - pa) for pa, pb in zip(points[a], points[b]))
    return None


COMPASS_LEGACY = {"deep1b-10M": (4, 12), "tripclick": (6, 24), "ms_marco": (8, 24)}


def compass_config(ds):
    return dataset_facts().get(ds, {}).get("compass", {}).get("config", {})


def _current_compass(r):
    cfg = compass_config(r["dataset"])
    if not cfg:
        return True
    used = (
        (int(r["ef_spec"]), int(r["ef_neighbor"])) if r.get("ef_spec") else COMPASS_LEGACY.get(r["dataset"])
    )
    return used == (cfg["ef_spec"], cfg["ef_neighbor"])


def baseline_rows():

    rows = {}
    for run in sorted(BASELINES.glob("*-paper*")):
        if not (run / "results.csv").is_file():
            continue
        for r in read_csv(run / "results.csv"):
            if r["network"] and (r["system"] != "compass" or _current_compass(r)):
                rows[(r["system"], r["dataset"], r["network"], r.get("ef_search", ""))] = r
    swept = {(s, d) for s, d, _, ef in rows if s == "compass" and ef}
    return [r for (s, d, _, ef), r in rows.items() if not ((s, d) in swept and not ef)]


def row_network(row):
    return row.get("network") or "none"


def pick_network(rows, network):
    measured = [r for r in rows if row_network(r) == network]
    return measured[-1] if measured else None


def impress_run(dataset, prime, bins, network="fast", kind="qsweep"):

    runs = sorted(SEARCH.glob(f"*-{kind}-{dataset}-p{prime}-C{bins}"))
    if not runs:
        return None
    return pick_network(read_csv(runs[-1] / "client.csv"), network)


def impress_latency_ms(row, network):
    if row_network(row) != network:
        raise ValueError(f"row measured on {row_network(row)!r}, not {network!r}")
    return float(row["total_avg_ms"])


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

STAGE = {"encrypt": "#BBBBBB", "communication": "#E5E5E5", "decrypt": "#777777", "rank": "#333333"}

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
    "PIM": "o",
    "PIM_FERMAT": "o",
    "IMPRESS": "o",
    "PIM_RNS": "s",
    "PIM_NAIVE": "^",
    "CPU": "D",
    "Compass": "h",
    "HE-cluster": "^",
    "Plaintext": "D",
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
            rec.string = text.replace("Linux Libertine O", LIBERTINE).replace(
                "LinLibertineO", "LinLibertineT"
            )
    font.sfntVersion = "\000\001\000\000"
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    font.save(tmp)
    tmp.replace(dst)
    return dst


def _register_fonts():
    patterns = [
        "/usr/share/fonts/**/Times_New_Roman*.ttf",
        "/Library/Fonts/Times New Roman*.ttf",
        "C:/Windows/Fonts/times*.ttf",
    ]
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
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["EB Garamond", LIBERTINE, "Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "EB Garamond",
            "mathtext.it": "EB Garamond",
            "mathtext.bf": "EB Garamond:bold",
            "mathtext.fallback": "stix",
        }
    )


def apply():
    libertine = _register_fonts()
    maths = (
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": LIBERTINE,
            "mathtext.it": LIBERTINE,
            "mathtext.bf": f"{LIBERTINE}:bold",
            "mathtext.fallback": "stix",
        }
        if libertine
        else {"mathtext.fontset": "stix", "mathtext.default": "rm"}
    )
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                LIBERTINE,
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "STIXGeneral",
                "DejaVu Serif",
            ],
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
        }
    )


def categorical_x(ax):
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="major", top=False, bottom=False)


def bar_kwargs(color):
    return {"color": color, "edgecolor": EDGE, "linewidth": EDGE_WIDTH}


def line_kwargs(color, marker):
    return {
        "color": color,
        "marker": marker,
        "markersize": MARKER_SIZE,
        "markeredgecolor": EDGE,
        "markeredgewidth": 0.4,
        "linewidth": LINE_WIDTH,
    }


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
KERNEL_PRIMES = {"fermat": "p = 65537", "limb": r"p < $2^{24}$", "rns": "any p", "generic": "any p"}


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

    return [
        Patch(
            label=kernel_label(k, primes),
            facecolor=KERNEL[k][1],
            hatch=KERNEL[k][2],
            edgecolor=EDGE,
            linewidth=EDGE_WIDTH,
        )
        for k in keys
    ]


def kernel_lines(keys, primes=False):
    from matplotlib.lines import Line2D

    return [Line2D([], [], label=kernel_label(k, primes), **kernel_line(k)) for k in keys]


def reference_line(ax, y=1.0):
    ax.axhline(y, color="black", linewidth=0.8, linestyle=(0, (4, 2)), zorder=3)


def y_grid(ax):
    ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.4)
    ax.set_axisbelow(True)


def save(fig, stem, out_dir=PLOTS, png=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None})
    print("Saved:", pdf)
    if png:
        fig.savefig(out_dir / f"{stem}.png")
        print("Saved:", out_dir / f"{stem}.png")
    plt.close(fig)


def tight_labels(ax):
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2


def legend_above(fig, handles, labels=None, over=None, gap=0.01, **kw):
    top = max(ax.get_position().y1 for ax in fig.axes)
    x = 0.5 if over is None else (over.get_position().x0 + over.get_position().x1) / 2
    items = {"handles": handles} if labels is None else {"handles": handles, "labels": labels}
    fig.legend(
        **items,
        loc="lower center",
        bbox_to_anchor=(x, top + gap),
        ncol=len(handles),
        frameon=False,
        borderaxespad=0.1,
        **kw,
    )
