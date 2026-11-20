"""Compass's (OSDI'25) networks, emulated with tc netem on loopback (needs
passwordless sudo): per direction, fast = 0.5 ms + 3 Gb/s (1 ms RTT) and
slow = 40 ms + 400 Mb/s (80 ms RTT). `none` = no emulation, used only for a
remote server (`run search` against a real network)."""
import subprocess
from contextlib import contextmanager

NETEM = {"fast": "delay 0.5ms rate 3gbit", "slow": "delay 40ms rate 400mbit"}
NETWORKS = ("none", *NETEM)


def _tc(*args, check=True):
    return subprocess.run(["sudo", "-n", "tc", *args], check=check, capture_output=True,
                          text=True)


def clear():
    """Remove any qdisc left on loopback (e.g. by an interrupted run)."""
    _tc("qdisc", "del", "dev", "lo", "root", check=False)


@contextmanager
def network(name, port=None):
    """netem on loopback for the duration. port=None shapes all loopback
    traffic, as Compass does; a port shapes only TCP/IPv4 traffic to or from it
    (both directions, identical shaping for that connection), so other local
    connections such as editor and ssh tunnels keep plain loopback."""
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
            # Band 1:1 (netem) only via the port filters; the priomap sends all
            # other traffic to the plain band 1:2.
            _tc("qdisc", "add", "dev", "lo", "root", "handle", "1:", "prio", "bands", "2",
                "priomap", *["1"] * 16)
            _tc("qdisc", "add", "dev", "lo", "parent", "1:1", "handle", "10:", "netem",
                *NETEM[name].split())
            for field in ("dport", "sport"):
                _tc("filter", "add", "dev", "lo", "protocol", "ip", "parent", "1:0", "prio", "1",
                    "u32", "match", "ip", field, str(port), "0xffff", "flowid", "1:1")
        yield
    finally:
        clear()
