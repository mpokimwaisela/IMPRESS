"""C++ correctness tests: EMVP core, chunked encoding, and RNS on PIM."""
from .. import build, runs
from ..proc import run


def run_tests(args):
    build_dir = build.ensure("default")
    tests = ["emvp/emvp_test", "search/chunked_correctness_test", "search/wire_codec_test"]
    if build.pim_available(build_dir):
        tests.append("emvp/rns_correctness_test")
    with runs.start("test", {"tests": tests}) as rec:
        for t in tests:
            run([build_dir / t], log=rec.path("logs", t.split("/")[-1] + ".log"))
            print(f"[pass] {t}")
