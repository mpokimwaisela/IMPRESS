"""Subprocess helpers: echo the command, tee output to a log, fail loudly."""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


class CommandError(RuntimeError):
    pass


def numa_prefix():
    """`numactl --interleave=all` when available, as the old runners did."""
    if shutil.which("numactl") and subprocess.run(
            ["numactl", "--interleave=all", "true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return ["numactl", "--interleave=all"]
    return []


def run(cmd, *, log=None, env=None, quiet=False, check=True, timeout=None):
    """Run `cmd`, streaming output to the terminal and (optionally) `log`.

    Returns the CompletedProcess-like returncode. Raises CommandError on a
    non-zero exit when `check` is set, showing the log tail.
    """
    cmd = [str(c) for c in cmd]
    full_env = dict(os.environ, **(env or {}))
    print("$ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr, flush=True)
    log_file = open(log, "w") if log else None
    try:
        proc = subprocess.Popen(cmd, env=full_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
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
        raise CommandError(f"command failed with exit code {proc.returncode}{where}:\n"
                           + " ".join(cmd) + "\n" + "".join(tail))
    return proc.returncode


def parse_kv_line(line):
    """Parse `label: a=1 b=2.5 ms c=x` into {'a': 1.0, 'b': 2.5, 'c': 'x'}."""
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


def int_list(text):
    """'1,2,4' or '1 2 4' -> [1, 2, 4]."""
    return [int(v) for v in str(text).replace(",", " ").split()]
