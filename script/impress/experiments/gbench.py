"""Google Benchmark invocation shared by the EMVP benchmark experiments."""
from ..proc import run


def run_gbench(binary, filt, out_json, *, repetitions=1, min_time="0.05s",
               env=None, log=None, prefix=()):
    min_time = min_time if str(min_time)[-1:].isalpha() else f"{min_time}s"
    cmd = [*prefix, binary, f"--benchmark_filter={filt}",
           f"--benchmark_min_time={min_time}",
           f"--benchmark_out={out_json}", "--benchmark_out_format=json"]
    if repetitions > 1:
        cmd += [f"--benchmark_repetitions={repetitions}",
                "--benchmark_report_aggregates_only=true",
                "--benchmark_display_aggregates_only=true"]
    run(cmd, env=env, log=log)
