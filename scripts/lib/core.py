"""Shared helpers: repository paths, subprocesses, CMake builds, run folders and datasets."""

from contextlib import contextmanager
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
BUILD = ROOT / "build"
DATASETS = Path(os.environ.get("IMPRESS_DATASETS", ROOT / "datasets"))
RESULTS = ROOT / "results"
DATA = RESULTS / "data"
PLOTS = RESULTS / "figures"
ZENODO = "24716537"


class CommandError(RuntimeError):
    pass


def run(cmd, *, log=None, env=None, quiet=False, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    full_env = dict(os.environ, **(env or {}))
    print("$ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr, flush=True)
    log_file = open(log, "w") if log else None
    try:
        proc = subprocess.Popen(
            cmd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        tail = []
        for line in proc.stdout:
            if log_file:
                log_file.write(line)
            if not quiet:
                sys.stdout.write(line)
                sys.stdout.flush()
            tail.append(line)
            del tail[:-40]
        proc.wait(timeout=timeout)
    finally:
        if log_file:
            log_file.close()
    if check and proc.returncode != 0:
        where = f" (log: {log})" if log else ""
        raise CommandError(
            f"command failed with exit code {proc.returncode}{where}:\n"
            + " ".join(cmd)
            + "\n"
            + "".join(tail)
        )
    return proc.returncode


def parse_kv_line(line):
    out = {}
    for token in line.replace(",", " ").split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


JOBS = str(os.cpu_count() or 8)


def ensure(targets=None, *, rebuild=True):
    build_dir = BUILD
    if os.environ.get("IMPRESS_NO_REBUILD") == "1":
        rebuild = False
    if (
        not rebuild
        and targets
        and all(any((build_dir / sub / t).exists() for sub in ("", "search", "emvp")) for t in targets)
    ):
        return build_dir
    run(["cmake", "-S", SRC, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"], quiet=True)
    cmd = ["cmake", "--build", build_dir, "-j", JOBS]
    for target in targets or []:
        cmd += ["--target", target]
    run(cmd, quiet=True)
    return build_dir


def pim_available(build_dir=BUILD):
    cache = build_dir / "CMakeCache.txt"
    return cache.exists() and "DPU_FOUND:INTERNAL=1" in cache.read_text()


def dpu_binary(build_dir, name="dpu_gemv_fermat16"):
    return build_dir / f"{name}.bin"


ENV_PREFIXES = ("OMP_", "EMVP_", "GOMP_", "OPENBLAS_", "MKL_", "PIM_", "IMPRESS_")


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Run:
    def __init__(self, experiment, params, label=None):
        stamp = _now().strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}-{label}" if label else stamp
        self.dir = DATA / experiment / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.experiment = experiment
        self.manifest = {
            "experiment": experiment,
            "run_id": self.run_id,
            "status": "running",
            "started_utc": _now().isoformat(),
            "command": sys.argv,
            "params": params,
            "git": {
                "head": _git("rev-parse", "HEAD"),
                "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            },
            "host": {"name": socket.gethostname(), "cpus": os.cpu_count(), "platform": platform.platform()},
            "env": {k: v for k, v in os.environ.items() if k.startswith(ENV_PREFIXES)},
            "binaries": {},
        }
        self._write()

    def path(self, *parts):
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def record_binary(self, path):
        path = Path(path)
        try:
            key = str(path.relative_to(ROOT))
        except ValueError:
            key = str(path)
        self.manifest["binaries"][key] = sha256(path)
        self._write()

    def note(self, key, value):
        self.manifest[key] = value
        self._write()

    def _write(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n")

    def finish(self, status):
        self.manifest["status"] = status
        self.manifest["finished_utc"] = _now().isoformat()
        self._write()
        if status == "ok":
            latest = self.dir.parent / "latest"
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(self.run_id)


@contextmanager
def start(experiment, params, label=None):
    run = Run(experiment, params, label)
    print(f"[run] {experiment} -> {run.dir.relative_to(ROOT)}", file=sys.stderr)
    try:
        yield run
    except BaseException:
        run.finish("failed" if not isinstance(sys.exc_info()[1], KeyboardInterrupt) else "interrupted")
        raise
    run.finish("ok")
    print(f"[done] {run.dir.relative_to(ROOT)}", file=sys.stderr)


def resolve(experiment, spec="latest"):
    candidate = Path(spec)
    if candidate.is_dir():
        return candidate.resolve()
    folder = DATA / experiment / spec
    if folder.is_dir():
        return folder.resolve()
    raise SystemExit(f"No '{spec}' run for {experiment} under {DATA / experiment}")


def write_csv(path, rows, fields=None, digits=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: (f"{v:.{digits}g}" if digits and isinstance(v, float) else v) for k, v in r.items()}
            )


DEFAULT_SEARCH = [
    "deep1b-1M",
    "deep1b-10M",
    "deep1b-20M",
    "deep1b-50M",
    "deep1b-100M",
    "ms_marco",
    "tripclick",
]

DEEP1B_DEFAULT_QUERIES = 1000


def is_deep1b(name):
    return name.startswith("deep1b-")


def distance(name):
    return "l2" if is_deep1b(name) else "mips"


def default_query_cap(name):
    return DEEP1B_DEFAULT_QUERIES if is_deep1b(name) else 0


def ivf_meta(folder):
    import json

    meta = Path(folder) / "meta.json"
    return json.loads(meta.read_text()) if meta.is_file() else {}


def ivf_prime(folder):
    return int(ivf_meta(folder).get("prime", 65537))


class Dataset:
    def __init__(self, name):
        self.name = name
        self.dir = DATASETS / name
        self.corpus = self.dir / "corpus.fbin"
        self.queries = self.dir / "queries.fbin"
        self.qrels = self.dir / "qrels.ibin"
        self.ivf_dir = self.dir / "ivf"
        self.truth = self.dir / "truth_top10.ibin"
        self.tune_queries = self.dir / "tune_queries.fbin"
        self.tune_truth = self.dir / "tune_truth_top10.ibin"

    def require(self, *files):
        for f in files:
            if not Path(f).is_file():
                raise SystemExit(f"Missing file for {self.name}: {f}")

    def ivf_indexes(self, prime=None, chunks=None):
        found = sorted(p.parent for p in self.ivf_dir.glob("*/index.txt"))
        if prime is not None:
            found = [f for f in found if ivf_prime(f) == prime]
        if chunks is not None:
            found = [f for f in found if ivf_meta(f).get("chunks") == chunks]
        return found

    def single_ivf(self, prime=65537, chunks=None):
        found = self.ivf_indexes(prime, chunks)
        if chunks is None:
            found = [f for f in found if not ivf_meta(f).get("chunks_fixed")]
        if len(found) != 1:
            listing = "\n  ".join(map(str, found)) or "(none)"
            raise SystemExit(
                f"Expected exactly one IVF index for p={prime}"
                f"{f', C={chunks}' if chunks else ''} in {self.ivf_dir}, "
                f"found:\n  {listing}"
            )
        return found[0]

    @staticmethod
    def ivf_state(folder):
        state = Path(folder) / "impress_state.bin"
        return state, Path(str(state) + ".payload.bin")

    def query_count(self):
        if not self.queries.is_file():
            return None
        with open(self.queries, "rb") as f:
            return struct.unpack("<i", f.read(4))[0]


def download_file(url, out_path, force=False):
    from tqdm.auto import tqdm

    if out_path.exists() and not force:
        print(f"Cached: {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    print(f"Downloading {url} -> {out_path}")
    with urllib.request.urlopen(url) as resp, tmp_path.open("wb") as f:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        progress = tqdm(total=total or None, unit="B", unit_scale=True, desc=out_path.name)
        while chunk := resp.read(1 << 24):
            f.write(chunk)
            progress.update(len(chunk))
        progress.close()
    tmp_path.replace(out_path)


def fetch_zenodo(archive):
    if not ZENODO:
        raise SystemExit("the Zenodo record id (core.ZENODO) is not set yet")
    tmp = ROOT / "datasets" / ".zenodo"
    url = f"https://zenodo.org/records/{ZENODO}/files/{{}}?download=1"
    download_file(url.format("SHA256SUMS"), tmp / "SHA256SUMS", force=True)
    sums = dict(line.split()[::-1] for line in (tmp / "SHA256SUMS").read_text().splitlines() if line)
    path = tmp / archive
    if not (path.is_file() and sha256(path) == sums[archive]):
        download_file(url.format(archive), path, force=True)
    if sha256(path) != sums[archive]:
        raise SystemExit(f"checksum mismatch for {archive}")
    with tarfile.open(path) as tar:
        tar.extractall(ROOT, filter="data")
    shutil.rmtree(tmp)
    print(f"extracted {archive}", flush=True)
