import subprocess
from contextlib import contextmanager

NETEM = {"fast": "delay 0.5ms rate 3gbit", "slow": "delay 40ms rate 400mbit"}
NETWORKS = ("none", *NETEM)


def _tc(*args, check=True):
    return subprocess.run(
        ["sudo", "-n", "tc", *args], check=check, capture_output=True, text=True
    )


def clear():
    _tc("qdisc", "del", "dev", "lo", "root", check=False)


@contextmanager
def network(name, port=None):
    if name == "none":
        yield
        return
    if name not in NETEM:
        raise SystemExit(f"unknown network {name!r}; choose from {', '.join(NETWORKS)}")
    clear()
    try:
        if port is None:
            _tc("qdisc", "add", "dev", "lo", "root", "netem", *NETEM[name].split())
        else:
            _tc(
                "qdisc",
                "add",
                "dev",
                "lo",
                "root",
                "handle",
                "1:",
                "prio",
                "bands",
                "2",
                "priomap",
                *["1"] * 16,
            )
            _tc(
                "qdisc",
                "add",
                "dev",
                "lo",
                "parent",
                "1:1",
                "handle",
                "10:",
                "netem",
                *NETEM[name].split(),
            )
            for field in ("dport", "sport"):
                _tc(
                    "filter",
                    "add",
                    "dev",
                    "lo",
                    "protocol",
                    "ip",
                    "parent",
                    "1:0",
                    "prio",
                    "1",
                    "u32",
                    "match",
                    "ip",
                    field,
                    str(port),
                    "0xffff",
                    "flowid",
                    "1:1",
                )
        yield
    finally:
        clear()
