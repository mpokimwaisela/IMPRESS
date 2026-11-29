import struct

from .. import build, runs
from ..datasets import Dataset
from ..proc import run
from .search import CPU_SERVER_THREADS, PIM_SERVER_THREADS, _drop_page_cache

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


def add_arguments(p):
    p.add_argument(
        "--shape",
        default=None,
        help="rows,columns,blocks (default: the DEEP1B-10M p = 65537 IVF state)",
    )
    p.add_argument("--primes", default=DEFAULT_PRIMES)
    p.add_argument("--dpus", default="0", help="DPU counts to allocate (0 = all)")
    p.add_argument(
        "--kernels",
        default=DEFAULT_KERNELS,
        help="DPU binaries (build/bench/<name>.bin), e.g. dpu_gemv_p24_t4",
    )
    p.add_argument(
        "--queries", type=int, default=10, help="timed Answers per configuration"
    )
    p.add_argument(
        "--pim-skip-dpus",
        default="2.4.2",
        help="DPUs left unused: rank.slice.member or logical index "
        "(default: the faulty DPU 2.4.2; '' = none)",
    )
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


def run_experiment(args):
    kernels = [k for k in args.kernels.split(",") if k]
    build_dir = build.ensure("bench", ["pim_u16_compare", *kernels])
    binary = build_dir / "emvp/pim_u16_compare"
    args.shape = args.shape or state_shape()
    params = {k: v for k, v in vars(args).items() if k != "func"}
    with runs.start("pim-kernels", params, args.label) as rec:
        rec.record_binary(binary)
        for dpus in [d for d in args.dpus.split(",") if d] if kernels else []:
            env = {
                "SHAPE": args.shape,
                "PRIMES": args.primes,
                "KERNELS": ",".join(kernels),
                "QUERIES": str(args.queries),
                "DPUS": dpus,
                "CSV": str(rec.path("kernels.csv")),
                "EMVP_PIM_SKIP_DPUS": args.pim_skip_dpus,
                "EMVP_PIM_SPLIT": args.pim_split,
                "OMP_NUM_THREADS": str(PIM_SERVER_THREADS),
            }
            run([binary], env=env, log=rec.path(f"kernels_dpus{dpus}.log"))
        if args.cpu:
            _drop_page_cache()
            env = {
                "SHAPE": args.shape,
                "PRIMES": args.primes,
                "KERNELS": "cpu_fflas",
                "QUERIES": str(args.queries),
                "CSV": str(rec.path("kernels.csv")),
                "OMP_NUM_THREADS": str(CPU_SERVER_THREADS),
            }
            run(
                ["numactl", "--interleave=all", binary],
                env=env,
                log=rec.path("kernels_cpu.log"),
            )
