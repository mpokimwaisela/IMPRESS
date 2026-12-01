"""Runs every experiment behind the paper's figures and tables, group by group."""

import datetime as dt
import subprocess
import sys

from . import core
from .search import clear

DEEP = "deep1b-1M,deep1b-10M,deep1b-20M,deep1b-50M"
NETS = "fast,slow"
CPU = "--backend cpu --queries 20"
COMPASS = "--networks fast,slow --he-subsets 32,64,128 --latency-queries 20"
HE = "--networks fast,slow --latency-queries 1"


def impress_steps(with_quality):
    tasklets = "dpu_gemv,dpu_gemv_rns" + "".join(
        f",dpu_gemv_t{t},dpu_gemv_rns_t{t},dpu_gemv_fermat16_t{t},dpu_gemv_p24_t{t}" for t in (1, 2, 4, 8, 12)
    )
    steps = []
    if with_quality:
        steps.append(
            (
                "Plaintext quality curves (Figures 11, 12, summary table)",
                ["run quality --datasets deep1b-10M,ms_marco,tripclick --label paper"],
            )
        )
    steps += [
        ("Figure 2 roofline (CPU only)", ["run roofline --label paper"]),
        (
            "Figure 9b prime trade-off and Figure 10 DPU/tasklet scaling",
            [
                "run pim-kernels --queries 10 --label primes --cpu",
                "run pim-kernels --queries 10 --label dpus --primes 65537 --dpus 128,192,256,384,0",
                "run pim-kernels --queries 10 --label dpus-rows --primes 65537 --dpus 128,192,256,384,0 "
                "--kernels dpu_gemv_fermat16 --pim-split rows",
                f"run pim-kernels --queries 10 --label tasklets --primes 65537 --kernels {tasklets}",
            ],
        ),
        (
            "Figure 9 kernel speedup",
            [
                f"run search --backend pim --datasets {DEEP} --queries 10 "
                "--pim-kernel dpu_gemv,dpu_gemv_fermat16,dpu_gemv_p24 --network fast --label emvp-comp-q10",
                "run search --backend pim --datasets deep1b-1M,deep1b-10M,deep1b-20M --queries 10 "
                "--pim-kernel dpu_gemv_rns --network fast --label emvp-comp-q10-rns",
            ],
        ),
        (
            "Figures 7 and 9 end-to-end, PIM Fermat and CPU_FFLAS, 1M-100M",
            [
                f"run search --backend pim --prime 65537 --pim-kernel dpu_gemv_fermat16 "
                f"--datasets {DEEP},deep1b-100M --queries 10 --network {NETS} --label e2e-p65537-pim",
                f"run search {CPU} --prime 65537 --datasets {DEEP},deep1b-100M --network {NETS} "
                "--label e2e-p65537-cpu",
            ],
        ),
        (
            "Figure 8 CPU thread scaling",
            [
                f"run search {CPU} --server-threads {t} --datasets deep1b-10M,deep1b-50M --network fast "
                f"--label cputhreads-t{t}"
                for t in (1, 4, 16, 64)
            ],
        ),
        (
            "Summary table: IMPreSS on CPU at each dataset's chosen bins",
            [
                f"run search {CPU} --prime 65537 --chunks {c} --datasets {ds} --network {NETS} "
                f"--label cpu-{ds}-p65537-C{c}"
                for ds, c in (("deep1b-10M", 32), ("ms_marco", 74), ("tripclick", 30))
            ],
        ),
    ]
    sweep = []
    for ds in ("deep1b-10M", "ms_marco", "tripclick"):
        for prime, kernel, suffix in (
            (65537, "dpu_gemv_fermat16", ""),
            (7340033, "dpu_gemv_p24", ".p=7340033"),
        ):
            for folder in sorted((core.DATASETS / ds / "ivf").glob(f"K=*.C=*.bal=1.1{suffix}")):
                c = folder.name.split(".C=")[1].split(".")[0]
                sweep.append(
                    f"run search --backend pim --pim-kernel {kernel} --prime {prime} --chunks {c} "
                    f"--datasets {ds} --queries 50 --network {NETS} --label qsweep-{ds}-p{prime}-C{c}"
                )
    steps.append(("Figure 12 quality-latency sweep and summary table", sweep))
    return steps


def baselines_steps():
    return [
        (
            "HE-cluster: DEEP1B-10M and TripClick on all clusters",
            [
                f"run baselines --system he-cluster --datasets deep1b-10M {HE} --he-full --label paper-he-n1-deep1b-full",
                f"run baselines --system he-cluster --datasets tripclick {HE} --he-full "
                "--label paper-he-n1-tripclick-full",
            ],
        ),
        # MS MARCO's encrypted database (802 GiB) does not fit in memory, so its
        # HE-cluster latency is extrapolated from 32, 64 and 128 clusters.
        (
            "HE-cluster: MS MARCO extrapolated from 32/64/128 clusters",
            [
                f"run baselines --system he-cluster --datasets ms_marco {HE} --he-subsets 32,64,128 "
                "--label paper-he-n1-msmarco"
            ],
        ),
        (
            "Compass: MS MARCO ef_search sweep",
            [
                f"run baselines --system compass --datasets ms_marco --compass-ef 12,24,48,96 {COMPASS} "
                "--label paper-compass-ef-msmarco",
                f"run baselines --system compass --datasets ms_marco --compass-ef 30,36 {COMPASS} "
                "--label paper-compass-ef-near90-msmarco",
            ],
        ),
        (
            "Compass: DEEP1B-10M and TripClick at the retuned operating points",
            [
                "run baselines --system compass --datasets deep1b-10M --networks fast,slow "
                "--compass-ef 24,32,40,56,80,128 --label paper-compass-tuned-deep1b",
                "run baselines --system compass --datasets tripclick --networks fast,slow "
                "--compass-ef 8,12,16,24,36,72 --label paper-compass-tuned-tripclick",
            ],
        ),
    ]


def setup_steps():
    return [
        (
            "Setup cost: DEEP1B-10M, MS MARCO, TripClick, then DEEP1B-100M",
            ["run setup --label paper", "run setup --datasets deep1b-100M --label paper-100M"],
        )
    ]


# The paper's indexes: the chosen index per dataset (fewest chunks reaching the
# recall target), plus the fixed-chunk points of the Figure 12 sweep.
TARGETS = {
    "deep1b-1M": 0.91,
    "deep1b-10M": 0.91,
    "deep1b-20M": 0.91,
    "deep1b-50M": 0.91,
    "deep1b-100M": 0.91,
    "ms_marco": 0.92,
    "tripclick": 0.91,
}
SWEEP = {
    ("deep1b-10M", 65537): (8, 11, 16, 24, 48, 64),
    ("deep1b-10M", 7340033): (8, 10, 15, 30, 40, 54, 75),
    ("ms_marco", 65537): (26, 37, 56, 111, 144, 206),
    ("ms_marco", 7340033): (26, 37, 56, 74, 111, 144, 206),
    ("tripclick", 65537): (18, 22, 45, 58),
    ("tripclick", 7340033): (18, 22, 30, 45, 58, 83),
}


def indexes_steps():
    chosen = [f"prepare ivf --datasets {ds} --target-recall {t}" for ds, t in TARGETS.items()]
    chosen.append("prepare ivf --datasets deep1b-10M --prime 7340033 --target-recall 0.91")
    sweep = [
        f"prepare ivf --datasets {ds} --chunks {c}" + (f" --prime {p}" if p != 65537 else "")
        for (ds, p), cs in SWEEP.items()
        for c in cs
    ]
    return [
        ("Chosen IVF indexes", chosen),
        ("Figure 12 sweep indexes", sweep),
        ("Encrypted states and Compass inputs", ["prepare states", "prepare compass"]),
    ]


def add_arguments(p):
    p.add_argument("group", choices=["indexes", "impress", "baselines", "setup", "all"])
    p.add_argument(
        "--with-quality",
        action="store_true",
        help="also rerun the plaintext quality curves (`run quality`, ~7 h)",
    )


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def check_machine():
    if subprocess.run(["sudo", "-n", "tc", "qdisc", "show", "dev", "lo"], capture_output=True).returncode:
        raise SystemExit("needs passwordless sudo (tc netem, drop_caches)")
    if (
        "netem"
        in subprocess.run(
            ["sudo", "-n", "tc", "qdisc", "show", "dev", "lo"], capture_output=True, text=True
        ).stdout
    ):
        raise SystemExit("netem is active on lo: another run is using the machine")


def run_paper(args):
    groups = ["impress", "baselines", "setup"] if args.group == "all" else [args.group]
    plan = []
    for g in groups:
        plan += {
            "indexes": indexes_steps,
            "baselines": baselines_steps,
            "setup": setup_steps,
            "impress": lambda: impress_steps(args.with_quality),
        }[g]()
    if args.group != "indexes":
        check_machine()
    if "impress" in groups:
        core.ensure(["client", "server"])
    driver = core.ROOT / "scripts" / "driver.py"
    failed = []
    try:
        for title, cmds in plan:
            print(f"=== {title} {stamp()}", flush=True)
            for c in cmds:
                if core.run([sys.executable, driver, *c.split()], check=False, env={"PYTHONUNBUFFERED": "1"}):
                    failed.append(c)
                    print(f"=== FAILED: {c} {stamp()}", flush=True)
    finally:
        clear()
    print(f"=== all done {stamp()}; {len(failed)} failed", flush=True)
