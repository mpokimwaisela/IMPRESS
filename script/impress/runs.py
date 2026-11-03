"""Result folders with provenance.

Every experiment run writes to benchmarks/results/<experiment>/<run-id>/ with a
manifest.json (git commit and dirty state, command line, parameters, host,
relevant environment, sha256 of the binaries used, start/finish time and
status). benchmarks/results/<experiment>/latest points at the newest run that
finished successfully; plots read from it by default.
"""
import datetime as dt
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from . import paths

ENV_PREFIXES = ("OMP_", "EMVP_", "GOMP_", "OPENBLAS_", "MKL_", "PIM_", "IMPRESS_")


def _now():
    return dt.datetime.now(dt.timezone.utc)


def _git(*args):
    return subprocess.run(["git", "-C", str(paths.ROOT), *args],
                          capture_output=True, text=True).stdout.strip()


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
        self.dir = paths.RESULTS / experiment / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.experiment = experiment
        self.manifest = {
            "experiment": experiment,
            "run_id": self.run_id,
            "status": "running",
            "started_utc": _now().isoformat(),
            "command": sys.argv,
            "params": params,
            "git": {"head": _git("rev-parse", "HEAD"),
                    "dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))},
            "host": {"name": socket.gethostname(), "cpus": os.cpu_count(),
                     "platform": platform.platform()},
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
            key = str(path.relative_to(paths.ROOT))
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
    print(f"[run] {experiment} -> {run.dir.relative_to(paths.ROOT)}", file=sys.stderr)
    try:
        yield run
    except BaseException:
        run.finish("failed" if not isinstance(sys.exc_info()[1], KeyboardInterrupt)
                   else "interrupted")
        raise
    run.finish("ok")
    print(f"[done] {run.dir.relative_to(paths.ROOT)}", file=sys.stderr)


def resolve(experiment, spec="latest"):
    """A run folder from 'latest', a run id, or an explicit path."""
    candidate = Path(spec)
    if candidate.is_dir():
        return candidate.resolve()
    folder = paths.RESULTS / experiment / spec
    if folder.is_dir():
        return folder.resolve()
    raise SystemExit(f"No '{spec}' run for {experiment} under {paths.RESULTS / experiment}")
