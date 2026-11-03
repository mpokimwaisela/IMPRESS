#!/usr/bin/env python3
"""Summarize elapsed stage spans for one sampled tasklet per DPU.

Stage percentages include time scheduled alongside other tasklets. They are
not exclusive hardware utilization and must not be summed across tasklets.
"""
import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

STAGES = ("a_mram", "b_mram", "a_prescan", "b_prescan", "dot_four",
          "dot_pair", "dot_single", "output_write")
SHAPE_FIELDS = ("nr_dpus", "rows", "blocks", "block_cols")
TIMING_METADATA_FIELDS = (*SHAPE_FIELDS, "edge_values", "replicated_row")


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def common_metadata(rows, fields, description):
    metadata = {field: int(rows[0][field]) for field in fields}
    for row in rows[1:]:
        current = {field: int(row[field]) for field in fields}
        if current != metadata:
            raise ValueError(f"inconsistent metadata in {description}: {current} != {metadata}")
    return metadata


def require_metadata_match(left, right, fields, description):
    differences = {field: (left[field], right[field]) for field in fields
                   if left[field] != right[field]}
    if differences:
        raise ValueError(f"{description} metadata mismatch: {differences}")


def timing_means(path):
    groups = collections.defaultdict(list)
    for row in read_csv(path):
        if row["verified"] != "1":
            raise ValueError(f"unverified timing in {path}")
        groups[int(row["batch_size"])].append(row)
    if not groups:
        raise ValueError(f"no timing records in {path}")
    result = {}
    for batch, rows in groups.items():
        metadata = common_metadata(rows, TIMING_METADATA_FIELDS,
                                   f"{path}, batch {batch}")
        repetitions = [int(row["repetition"]) for row in rows]
        if len(set(repetitions)) != len(repetitions):
            raise ValueError(f"duplicate timing repetitions in {path}, batch {batch}")
        result[batch] = {
            key: statistics.mean(float(row[key]) for row in rows)
            for key in ("batch_total_ms", "batch_kernel_ms")
        }
        result[batch]["metadata"] = metadata
        result[batch]["repetitions"] = sorted(repetitions)
    return result


def validate_profile_alignment(rows, profiled=None, control=None):
    metadata = common_metadata(rows, SHAPE_FIELDS, "raw profile")
    nr_dpus = metadata["nr_dpus"]
    if nr_dpus <= 0:
        raise ValueError("raw profile has invalid DPU count")
    launches = collections.defaultdict(set)
    for row in rows:
        repetition, logical_dpu = int(row["repetition"]), int(row["logical_dpu"])
        if not 0 <= logical_dpu < nr_dpus:
            raise ValueError("raw profile has out-of-range logical DPU")
        if logical_dpu in launches[repetition]:
            raise ValueError("raw profile repeats a DPU within one launch")
        launches[repetition].add(logical_dpu)
    if any(len(dpus) != nr_dpus for dpus in launches.values()):
        raise ValueError("raw profile is missing DPU records from a launch")
    for label, timing in (("profile/timing", profiled), ("profile/control", control)):
        if timing is not None:
            require_metadata_match(metadata, timing["metadata"], SHAPE_FIELDS, label)
    if profiled is not None and sorted(launches) != profiled["repetitions"]:
        raise ValueError("raw profile and instrumented timing repetitions differ")
    if profiled is not None and control is not None:
        # Control repetitions may differ; only shape and data flags must match.
        require_metadata_match(profiled["metadata"], control["metadata"],
                               TIMING_METADATA_FIELDS, "timing/control")
    return metadata


def percentile(values, fraction):
    values = sorted(values)
    index = fraction * (len(values) - 1)
    left = int(index)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (index - left)


def summarize(rows):
    if any(row["verified"] != "1" for row in rows):
        raise ValueError("profile contains unverified output")
    active = [r for r in rows if int(r["work_calls"])]
    if not active:
        raise ValueError("profile has no active sampled tasklet")
    tasklets = sorted({int(r["tasklet_id"]) for r in rows})
    if len(tasklets) != 1:
        raise ValueError("keep profiles of different tasklets separate")
    clocks = sorted({int(r["clocks_per_sec"]) for r in rows})
    result = {"tasklet": tasklets[0], "clock_rates_hz": clocks,
              "records": len(rows), "active_records": len(active),
              "inactive_records": len(rows) - len(active)}
    for row in active:
        if int(row["work_calls"]) != 1 or int(row["work_cycles"]) <= 0:
            raise ValueError("invalid whole-work counter")
        if sum(int(row[s + "_cycles"]) for s in STAGES) > int(row["work_cycles"]):
            raise ValueError("stage spans exceed whole-work span")
        if int(row["a_mram_calls"]) != int(row["a_prescan_calls"]) or int(row["b_mram_calls"]) != int(row["b_prescan_calls"]):
            raise ValueError("DMA and corresponding prescan call counts disagree")
    total_work = sum(int(r["work_cycles"]) for r in active)
    result["stages"] = {}
    for stage in (*STAGES, "other"):
        def cycles(row):
            if stage == "other":
                return int(row["work_cycles"]) - sum(int(row[s + "_cycles"]) for s in STAGES)
            return int(row[stage + "_cycles"])
        values = [100 * cycles(r) / int(r["work_cycles"]) for r in active]
        calls = sum(int(r[stage + "_calls"]) for r in active) if stage != "other" else None
        total = sum(cycles(r) for r in active)
        result["stages"][stage] = {
            "weighted_percent": 100 * total / total_work,
            "median_percent": statistics.median(values),
            "p10_percent": percentile(values, .1),
            "p90_percent": percentile(values, .9),
            "calls": calls,
            "mean_cycles_per_call": total / calls if calls else None,
        }
    elapsed = [int(r["work_cycles"]) / int(r["clocks_per_sec"]) * 1000 for r in active]
    result["work_ms"] = {"median": statistics.median(elapsed), "min": min(elapsed), "max": max(elapsed)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--timings", type=Path)
    parser.add_argument("--control-timings", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    groups = collections.defaultdict(list)
    for row in read_csv(args.profile):
        groups[int(row["batch_size"])].append(row)
    if not groups:
        raise ValueError("profile has no records")
    profiled = timing_means(args.timings) if args.timings else {}
    control = timing_means(args.control_timings) if args.control_timings else {}
    result = {}
    for batch, rows in sorted(groups.items()):
        if args.timings and batch not in profiled:
            raise ValueError(f"instrumented timings missing profile batch {batch}")
        if args.control_timings and batch not in control:
            raise ValueError(f"control timings missing profile batch {batch}")
        metadata = validate_profile_alignment(rows, profiled.get(batch), control.get(batch))
        data = summarize(rows)
        data["metadata"] = metadata
        if batch in profiled:
            data["instrumented_timings"] = profiled[batch]
        if batch in control:
            data["control_timings"] = control[batch]
        if batch in profiled and batch in control:
            data["kernel_time_increase_percent"] = 100 * (profiled[batch]["batch_kernel_ms"] / control[batch]["batch_kernel_ms"] - 1)
        result[batch] = data
        print(f"batch={batch} tasklet={data['tasklet']} active_records={data['active_records']} inactive_records={data['inactive_records']}")
        for stage, stats in data["stages"].items():
            print(f"  {stage:13s} weighted={stats['weighted_percent']:6.2f}% median={stats['median_percent']:6.2f}% p10/p90={stats['p10_percent']:.2f}/{stats['p90_percent']:.2f}%")
        if "kernel_time_increase_percent" in data:
            print(f"  instrumented kernel time change={data['kernel_time_increase_percent']:+.2f}%")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
