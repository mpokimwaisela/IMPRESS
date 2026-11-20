"""CMake build variants.

Each variant has its own build folder so benchmark/experiment options never
reconfigure the production build that client/server use:

  default  build/          client, server, tools (ENABLE_PIM auto-detected)
  bench    build/bench     + Google Benchmark targets and PIM experiments
  fflas    build/fflas     default + fflas-ffpack MatVec baseline
"""
import os
import subprocess

from . import paths
from .proc import run

JOBS = str(os.cpu_count() or 8)

VARIANTS = {
    "default": (paths.BUILD, paths.SRC, ["-DCMAKE_BUILD_TYPE=Release"]),
    "bench": (paths.BUILD / "bench", paths.SRC,
              ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_BENCHMARKS=ON",
               "-DBUILD_EXPERIMENTS=ON", "-DENABLE_FFLAS=ON"]),
    "fflas": (paths.BUILD / "fflas", paths.SRC,
              ["-DCMAKE_BUILD_TYPE=Release", "-DENABLE_FFLAS=ON"]),
}


def ensure(variant, targets=None, *, rebuild=True):
    """Configure `variant` and build `targets` (all when None); returns its dir."""
    build_dir, source, options = VARIANTS[variant]
    # IMPRESS_NO_REBUILD=1: jobs running side by side must not run CMake on the
    # same build directory at once; the binaries are built before they start.
    if os.environ.get("IMPRESS_NO_REBUILD") == "1":
        rebuild = False
    if not rebuild and targets and all(
            any((build_dir / sub / t).exists() for sub in ("", "search", "emvp"))
            for t in targets):
        return build_dir
    run(["cmake", "-S", source, "-B", build_dir, *options], quiet=True)
    cmd = ["cmake", "--build", build_dir, "-j", JOBS]
    for target in targets or []:
        cmd += ["--target", target]
    run(cmd, quiet=True)
    return build_dir


def pim_available(build_dir=paths.BUILD):
    cache = build_dir / "CMakeCache.txt"
    return cache.exists() and "DPU_FOUND:INTERNAL=1" in cache.read_text()


def dpu_binary(build_dir, name="dpu_gemv_fermat16"):
    return build_dir / f"{name}.bin"


def git_head():
    return subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
