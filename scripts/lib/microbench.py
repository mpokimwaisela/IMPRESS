"""Micro-benchmarks of the EMVP binaries: PIM kernel times and the CPU roofline."""

import struct

from . import core
from .core import Dataset, parse_kv_line, run
from .search import CPU_SERVER_THREADS, PIM_SERVER_THREADS, SKIP_DPUS, _drop_page_cache

FALLBACK_SHAPE = "3581,369600,4800"


def state_shape(dataset="deep1b-10M"):
    try:
        state, _ = Dataset.ivf_state(Dataset(dataset).single_ivf())
        with open(state, "rb") as f:
            magic, _, _, m, n, _, _, s, _ = struct.unpack("<4s16sIIIIIII", f.read(48))
        if magic != b"KEY3":
            return FALLBACK_SHAPE
        return f"{m},{n},{s}"
    except (OSError, ValueError, SystemExit):
        return FALLBACK_SHAPE


DEFAULT_PRIMES = "65537,786433,7340033,469762049,998244353"
DEFAULT_KERNELS = "dpu_gemv,dpu_gemv_fermat16,dpu_gemv_p24,dpu_gemv_rns"


def add_kernels_arguments(p):
    p.add_argument("--primes", default=DEFAULT_PRIMES)
    p.add_argument("--dpus", default="0", help="DPU counts to allocate (0 = all)")
    p.add_argument(
        "--kernels", default=DEFAULT_KERNELS, help="DPU binaries (build/<name>.bin), e.g. dpu_gemv_p24_t4"
    )
    p.add_argument("--queries", type=int, default=10, help="timed Answers per configuration")
    p.add_argument(
        "--pim-split",
        choices=["rows", "blocks"],
        default="blocks",
        help="PIM layout: rows (each DPU holds every block of its rows; the whole query is broadcast) or blocks (DPU groups hold block ranges; each DPU gets only its query slice)",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="also time CPU_FFLAS (cpu_fflas) at every prime, after the "
        "DPU kernels, with the search server's CPU settings",
    )
    p.add_argument("--label")


def run_kernels(args):
    kernels = [k for k in args.kernels.split(",") if k]
    build_dir = core.ensure(["pim_u16_compare", *kernels])
    binary = build_dir / "emvp/pim_u16_compare"
    shape = state_shape()
    params = {k: v for k, v in vars(args).items() if k != "func"} | {
        "shape": shape,
        "pim_skip_dpus": SKIP_DPUS,
    }
    with core.start("pim-kernels", params, args.label) as rec:
        rec.record_binary(binary)
        for dpus in [d for d in args.dpus.split(",") if d] if kernels else []:
            env = {
                "SHAPE": shape,
                "PRIMES": args.primes,
                "KERNELS": ",".join(kernels),
                "QUERIES": str(args.queries),
                "DPUS": dpus,
                "CSV": str(rec.path("kernels.csv")),
                "EMVP_PIM_SKIP_DPUS": SKIP_DPUS,
                "EMVP_PIM_SPLIT": args.pim_split,
                "OMP_NUM_THREADS": str(PIM_SERVER_THREADS),
            }
            run([binary], env=env, log=rec.path(f"kernels_dpus{dpus}.log"))
        if args.cpu:
            _drop_page_cache()
            env = {
                "SHAPE": shape,
                "PRIMES": args.primes,
                "KERNELS": "cpu_fflas",
                "QUERIES": str(args.queries),
                "CSV": str(rec.path("kernels.csv")),
                "OMP_NUM_THREADS": str(CPU_SERVER_THREADS),
            }
            run(["numactl", "--interleave=all", binary], env=env, log=rec.path("kernels_cpu.log"))


# The roofline run: thread counts (16 = one socket, pinned there), database
# sizes (GiB), matrix rows, timed queries, DRAM and cache bandwidth arrays
# (MiB), and the in-cache control (rows, queries).
ROOFLINE = dict(
    threads=(16, 32),
    sizes=(1, 5, 10),
    rows=97657,
    queries=10,
    mib=6144,
    cache_mib=16,
    control_rows=1200,
    control_queries=2000,
    socket_cores=16,
)


def add_roofline_arguments(p):
    p.add_argument("--label")


def run_roofline(args):
    build_dir = core.ensure(["emvp_roofline"])
    binary = build_dir / "emvp/emvp_roofline"
    params = {k: v for k, v in vars(args).items() if k != "func"} | ROOFLINE
    r = ROOFLINE
    rows, control = [], []
    with core.start("roofline", params, args.label) as rec:
        rec.record_binary(binary)
        for threads in r["threads"]:
            env = {"OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
            numa = (
                ["numactl", "--cpunodebind=0", "--membind=0"]
                if threads <= r["socket_cores"]
                else ["numactl", "--interleave=all"]
            )

            def measure(tag, *cmd):
                log = rec.path("logs", f"t{threads}_{tag}.log")
                run([*numa, binary, *cmd], env=env, log=log)
                line = next(l for l in log.read_text().splitlines() if l.startswith(cmd[0] + " "))
                return parse_kv_line(line)

            bw = measure("bandwidth", "bandwidth", "--mib", r["mib"], "--cache-mib", r["cache_mib"])
            peak = measure("peak", "peak", "--seconds", 3)
            first = None
            for gib in r["sizes"]:
                e = measure(
                    f"emvp_{gib}gib", "emvp", "--gib", gib, "--rows", r["rows"], "--queries", r["queries"]
                )
                rows.append(
                    {
                        "size_gib": gib,
                        "query_encrypt_ms": e["encrypt_ms"],
                        "emvp_ms": e["answer_ms"],
                        "decrypt_ms": e["decrypt_ms"],
                        **{k: int(e[k]) for k in ("m", "l", "n", "s", "b")},
                        "threads": threads,
                        "b_dram_gbs": bw["read_gbs"],
                        "b_triad_gbs": bw["triad_gbs"],
                        "b_cache_gbs": bw["cache_gbs"],
                        "p_peak_gops": peak["gops"],
                    }
                )
                first = first or e
                core.write_csv(rec.path("roofline.csv"), rows)
            if first:
                c = measure(
                    "emvp_cache",
                    "emvp",
                    "--cols",
                    int(first["l"]),
                    "--rows",
                    r["control_rows"],
                    "--queries",
                    r["control_queries"],
                )
                for case, r in (("dram", first), ("cache", c)):
                    control.append(
                        {
                            "threads": threads,
                            "case": case,
                            "m": int(r["m"]),
                            "n": int(r["n"]),
                            "encoded_mib": r["encoded_mib"],
                            "answer_ms": r["answer_ms"],
                            "answer_gbs": r["answer_gbs"],
                            "answer_gops": r["answer_gops"],
                            "b_dram_gbs": bw["read_gbs"],
                            "b_cache_gbs": bw["cache_gbs"],
                            "p_peak_gops": peak["gops"],
                        }
                    )
                core.write_csv(rec.path("control.csv"), control)
