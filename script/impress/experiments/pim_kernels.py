"""PIM EMVP kernel micro-benchmarks on one fixed matrix shape.

Runs emvp/pim_u16_compare (bench build) on random field elements of the given
shape (default: that of the DEEP1B-10M p = 65537 IVF state, read from its
header) for every prime x DPU count x kernel
binary; tasklet-sweep builds are kernel binaries named <kernel>_t<N>. Kernels
that do not support a prime are skipped (Fermat: p = 65537 only; Limb:
p <= 2^24); every result is checked against the CPU product. Writes kernels.csv.

  prime sweep (figure prime-sweep):   --label primes --cpu
      (--cpu adds CPU_FFLAS on the same matrix: the search server's CPU
      settings, 32 threads under numactl --interleave=all, page cache dropped)
  DPU/tasklet scaling (pim-scaling):  --label scaling --primes 65537
      --dpus 64,128,256,0 --kernels <kernels and their _t<N> builds>
"""
import struct

from .. import build, runs
from ..datasets import Dataset
from ..proc import run
from .search import CPU_SERVER_THREADS, _drop_page_cache

# Fallback: the DEEP1B-10M IVF state before score-aware rounding (K=3072, C=48):
# 3581 rows x 369600 columns in 77-column blocks (s = 4800).
FALLBACK_SHAPE = "3581,369600,4800"


def state_shape(dataset="deep1b-10M"):
    """"m,n,s" of a dataset's p = 65537 IVF state (BuildState header: uint32
    magic KEY3, 16-byte key, then uint32 p, m, n, l, k, s, b), or the fallback
    when there is none (or the state predates the 128-bit key)."""
    try:
        state, _ = Dataset.ivf_state(Dataset(dataset).single_ivf())
        with open(state, "rb") as f:
            magic, _, _, m, n, _, _, s, _ = struct.unpack("<4s16sIIIIIII", f.read(48))
        if magic != b"KEY3":
            return FALLBACK_SHAPE
        return f"{m},{n},{s}"
    except (OSError, ValueError, SystemExit):
        return FALLBACK_SHAPE
# Fermat 2^16+1; NTT-friendly 3*2^18+1, 7*2^20+1, 7*2^26+1, 119*2^23+1.
DEFAULT_PRIMES = "65537,786433,7340033,469762049,998244353"
DEFAULT_KERNELS = "dpu_gemv,dpu_gemv_fermat16,dpu_gemv_p24,dpu_gemv_rns"


def add_arguments(p):
    p.add_argument("--shape", default=None,
                   help="rows,columns,blocks (default: the DEEP1B-10M p = 65537 IVF state)")
    p.add_argument("--primes", default=DEFAULT_PRIMES)
    p.add_argument("--dpus", default="0", help="DPU counts to allocate (0 = all)")
    p.add_argument("--kernels", default=DEFAULT_KERNELS,
                   help="DPU binaries (build/bench/<name>.bin), e.g. dpu_gemv_p24_t4")
    p.add_argument("--queries", type=int, default=10, help="timed Answers per configuration")
    p.add_argument("--pim-skip-dpus", default="2.4.2",
                   help="DPUs left unused: rank.slice.member or logical index "
                        "(default: the faulty DPU 2.4.2; '' = none)")
    p.add_argument("--pim-split", choices=["rows", "blocks"], default="blocks",
                   help="PIM layout: rows (each DPU holds every block of its rows; the whole query is broadcast) or blocks (DPU groups hold block ranges; each DPU gets only its query slice)")
    p.add_argument("--cpu", action="store_true",
                   help="also time CPU_FFLAS (cpu_fflas) at every prime, after the "
                        "DPU kernels, with the search server's CPU settings")
    p.add_argument("--pim-batches", default="",
                   help="batched Answers of *_batch kernels (dpu_gemv_fermat16_batch), "
                        "B queries per launch (comma list, at most 8)")
    p.add_argument("--cpu-batches", default="",
                   help="with --cpu: also time batched CPU_FFLAS Answers, B queries per "
                        "pass (comma list, e.g. 1,2,4,8,16,32,64; p <= 2^26.5)")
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
            env = {"SHAPE": args.shape, "PRIMES": args.primes, "KERNELS": ",".join(kernels),
                   "QUERIES": str(args.queries), "DPUS": dpus,
                   "CSV": str(rec.path("kernels.csv")),
                   "EMVP_PIM_SKIP_DPUS": args.pim_skip_dpus, "EMVP_PIM_SPLIT": args.pim_split}
            if args.pim_batches:
                env["PIM_BATCHES"] = args.pim_batches
            run([binary], env=env, log=rec.path(f"kernels_dpus{dpus}.log"))
        if args.cpu:
            _drop_page_cache()
            env = {"SHAPE": args.shape, "PRIMES": args.primes, "KERNELS": "cpu_fflas",
                   "QUERIES": str(args.queries), "CSV": str(rec.path("kernels.csv")),
                   "OMP_NUM_THREADS": str(CPU_SERVER_THREADS)}
            if args.cpu_batches:
                env["BATCHES"] = args.cpu_batches
            run(["numactl", "--interleave=all", binary], env=env,
                log=rec.path("kernels_cpu.log"))
