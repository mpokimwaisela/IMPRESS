#!/usr/bin/env python3
"""Validate completed batch sweeps and write a reproducible report and plots.

Only a successful process with every requested verified CSV row contributes data.
A process still running has no final commands.jsonl record and remains pending.
No kernel is rebuilt and no hardware is accessed. Existing raw data is read only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ROOT = ROOT / 'benchmarks/results/diagnostics/pim_batch'
DEFAULT_DIR = ARTIFACT_ROOT / 'qps_sweep128_20260927'
PRIMARY = ('qps4', 'fused8_cap16', 'fused8_cap64')
CAPACITIES = dict(qps4=16, fused8_cap16=16, fused8_cap64=64,
                  row2_query2=16, row2_query2_staggered=16)
BINARIES = dict(qps4='build/dpu_gemv_fermat_batch_qps.bin',
                fused8_cap16='benchmarks/results/diagnostics/pim_batch/qps_eight_20260927/batch_eight_fused.bin',
                fused8_cap64='benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/batch_eight_cap64.bin',
                row2_query2='benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927/batch_2x2.bin',
                row2_query2_staggered='benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927/batch_2x2_staggered.bin')
DISPLAY = dict(qps4='Four queries / capacity 16',
               fused8_cap16='Fused eight / capacity 16',
               fused8_cap64='Fused eight / capacity 64',
               row2_query2='Two rows × two queries / capacity 16',
               row2_query2_staggered='Two rows × two, staggered / capacity 16')
STYLES = dict(qps4=('#2166ac', '-'), fused8_cap16=('#16856b', '--'),
              fused8_cap64=('#16856b', '-'), row2_query2=('#d5791b', '-'),
              row2_query2_staggered=('#8c5bb0', '-'))
ANCHORS = (1, 2, 4, 8, 16, 17, 32, 64, 65, 128)
INT_COLUMNS = ('batch_size', 'repetition', 'nr_dpus', 'verified', 'rows',
               'blocks', 'block_cols', 'cpu_checked', 'edge_values',
               'replicated_row', 'verified_outputs', 'launch_capacity',
               'launch_count')
FLOAT_COLUMNS = ('seq_total_ms', 'batch_total_ms', 'total_speedup',
                 'seq_pack_ms', 'batch_pack_ms', 'seq_h2d_ms', 'batch_h2d_ms',
                 'seq_kernel_ms', 'batch_kernel_ms', 'kernel_speedup',
                 'seq_d2h_ms', 'batch_d2h_ms', 'seq_qps', 'batch_qps',
                 'seq_kernel_qps', 'batch_kernel_qps')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(argv: list[str], option: str, default=None):
    if argv.count(option) > 1:
        raise ValueError('duplicate command argument: ' + option)
    if option not in argv:
        return default
    index = argv.index(option) + 1
    if index >= len(argv):
        raise ValueError('missing value for command argument: ' + option)
    return argv[index]


def input_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError('expected regular, non-symlink file: ' + str(path))
    return path


def output_file(directory: Path, name: str) -> Path:
    path = directory / name
    if path.is_symlink() or (path.exists() and
                            (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError('refusing linked or nonregular output: ' + str(path))
    return path


def near(actual: float, expected: float, label: str):
    if not math.isclose(actual, expected, rel_tol=3e-8, abs_tol=1e-7):
        raise ValueError(f'{label}: {actual} != {expected}')


def stats(values):
    return {'mean': statistics.mean(values),
            'stdev': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values)}


def ranges(numbers):
    """Compact sorted integer sets as inclusive [start, end] ranges."""
    result = []
    for number in sorted(set(numbers)):
        if result and number == result[-1][1] + 1:
            result[-1][1] = number
        else:
            result.append([number, number])
    return result


def check_protected(directory: Path):
    protected = json.loads(input_file(directory / 'protected_before.json').read_text())
    for name, expected in protected.items():
        path = ROOT / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(ROOT):
            raise ValueError('unsafe protected path: ' + name)
        if digest(input_file(path)) != expected:
            raise ValueError('protected file changed: ' + name)
    return protected


def read_run(directory: Path, record: dict, protected: dict):
    name = record['name']
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError('unsafe run name')
    label = record['kernel_label']
    if label not in CAPACITIES:
        raise ValueError('unknown kernel label: ' + str(label))
    capacity = CAPACITIES[label]
    argv = record['argv']
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise ValueError('invalid argv')
    if record['phase'] not in ('performance', 'validation', 'compatibility', 'smoke', 'followup'):
        raise ValueError('unknown phase: ' + str(record['phase']))
    is_perf = record['phase'] == 'performance'
    is_followup = record['phase'] == 'followup'
    is_cpu = '--cpu-check' in argv
    host = directory / 'pim_batch_sweep_bench'
    if str(host) not in argv or digest(input_file(host)) != record['host_sha256']:
        raise ValueError('host executable/hash mismatch')
    binary = Path(value(argv, '--batch-binary', '')).resolve()
    if not binary.is_relative_to(ROOT) or digest(input_file(binary)) != record['binary_sha256']:
        raise ValueError('DPU binary/hash mismatch')
    relative_binary = str(binary.relative_to(ROOT))
    if relative_binary != BINARIES[label]:
        raise ValueError('DPU binary does not match kernel label')
    if relative_binary not in protected or protected[relative_binary] != record['binary_sha256']:
        raise ValueError('DPU binary was not protected before the sweep')
    baseline = ROOT / 'build/dpu_gemv_fermat.bin'
    if Path(value(argv, '--baseline-binary', '')).resolve() != baseline:
        raise ValueError('unexpected single-query baseline')
    if int(value(argv, '--launch-capacity', str(capacity))) != capacity:
        raise ValueError('command launch capacity does not match kernel label')
    csv_path = directory / (name + '.csv')
    if Path(value(argv, '--out', '')).resolve() != csv_path:
        raise ValueError('CSV path differs from run name')
    batch_arg = value(argv, '--batch-sizes')
    if batch_arg is None:
        raise ValueError('explicit batch sizes required for recorded runs')
    expected_batches = (list(range(1, 129)) if batch_arg == 'all' else
                        sorted(int(item) for item in batch_arg.split(',')))
    order = value(argv, '--order', 'ascending')
    if order not in ('ascending', 'descending'):
        raise ValueError('unknown execution order')
    if order == 'descending':
        expected_batches.reverse()
    if len(set(expected_batches)) != len(expected_batches) or not expected_batches:
        raise ValueError('empty or duplicate requested batch sizes')
    if min(expected_batches) < 1 or max(expected_batches) > 128:
        raise ValueError('logical batch outside 1..128')
    repetitions = int(value(argv, '--repetitions', '3'))
    if repetitions < 1:
        raise ValueError('invalid repetitions')
    expected_order = [(batch, rep) for batch in expected_batches
                      for rep in range(1, repetitions + 1)]
    expected_pairs = set(expected_order)
    if is_perf:
        if is_cpu or record['UPMEM_PROFILE'] != 'unset':
            raise ValueError('performance run has CPU checks or restricted rank profile')
        if expected_batches not in (list(range(1, 129)), list(range(128, 0, -1))):
            raise ValueError('performance process is not a complete ordered 1..128 sweep')
        if repetitions != 1:
            raise ValueError('performance sweep must measure once per batch per process')
    if is_followup:
        if is_cpu or record['UPMEM_PROFILE'] != 'unset':
            raise ValueError('follow-up run has CPU checks or restricted rank profile')
        if set(expected_batches) != {1, 2, 4, 8} or repetitions != 10:
            raise ValueError('small-batch follow-up requires batches 1,2,4,8 and ten repetitions')
    requested_dpus = int(value(argv, '--dpus', '0'))
    with input_file(csv_path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if len(set(header)) != len(header):
            raise ValueError('duplicate CSV column')
        for column in INT_COLUMNS + FLOAT_COLUMNS:
            if column not in header:
                raise ValueError('missing CSV column: ' + column)
        if 'config_ms' not in header:
            raise ValueError('missing CSV column: config_ms')
        extra_timing = ('config_ms',)
        raw = list(reader)
    rows, seen, observed_order, layouts = [], set(), [], set()
    for line, item in enumerate(raw, 2):
        row = {column: int(item[column]) for column in INT_COLUMNS}
        row.update({column: float(item[column]) for column in FLOAT_COLUMNS + extra_timing})
        row['run_name'] = name
        row['kernel_label'] = label
        if any(not math.isfinite(row[column]) for column in FLOAT_COLUMNS + extra_timing):
            raise ValueError(f'line {line}: nonfinite measurement')
        pair = row['batch_size'], row['repetition']
        if pair in seen or pair not in expected_pairs:
            raise ValueError(f'line {line}: duplicate or unrequested batch/repetition')
        seen.add(pair)
        observed_order.append(pair)
        if row['verified'] != 1 or row['cpu_checked'] != int(is_cpu):
            raise ValueError(f'line {line}: verification failure or CPU flag mismatch')
        if row['edge_values'] != int('--edge-values' in argv):
            raise ValueError('edge-value flag mismatch')
        if row['replicated_row'] != int(value(argv, '--replicate-row', '-1')):
            raise ValueError('replicated-row flag mismatch')
        if requested_dpus and row['nr_dpus'] != requested_dpus:
            raise ValueError('allocated DPU count mismatch')
        if min(row['nr_dpus'], row['rows'], row['blocks'], row['block_cols']) <= 0:
            raise ValueError('invalid shape/allocation')
        for option, column in (('--rows', 'rows'), ('--blocks', 'blocks'), ('--block-cols', 'block_cols')):
            requested = value(argv, option)
            if requested is not None and row[column] != int(requested):
                raise ValueError('shape does not match command')
        if (is_perf or is_followup) and (row['rows'], row['blocks'], row['block_cols']) != (16384, 54, 385):
            raise ValueError('unexpected performance shape')
        if row['verified_outputs'] != row['batch_size'] * row['rows'] * row['blocks']:
            raise ValueError('verified output count mismatch')
        if row['launch_capacity'] != capacity:
            raise ValueError('CSV capacity differs from kernel label')
        if row['launch_count'] != math.ceil(row['batch_size'] / capacity):
            raise ValueError('incorrect launch count for logical batch')
        layouts.add((row['nr_dpus'], row['rows'], row['blocks'], row['block_cols']))
        for prefix in ('seq', 'batch'):
            total = row[prefix + '_total_ms']
            kernel = row[prefix + '_kernel_ms']
            stages = [row[prefix + '_' + stage + '_ms']
                      for stage in ('pack', 'h2d', 'kernel', 'd2h')]
            if total <= 0 or kernel <= 0 or min(stages) < 0:
                raise ValueError('nonpositive total/kernel or negative stage timing')
            if sum(stages) > total + 1e-5 + abs(total) * 1e-8:
                raise ValueError('stage sum exceeds total beyond printed precision')
            near(row[prefix + '_qps'], 1000.0 * row['batch_size'] / total, prefix + ' QPS')
            near(row[prefix + '_kernel_qps'], 1000.0 * row['batch_size'] / kernel,
                 prefix + ' kernel QPS')
        if any(row[column] < 0 for column in extra_timing):
            raise ValueError('negative configuration or native timing')
        row['native_total_ms'] = row['batch_total_ms'] - row['config_ms']
        batch_stages = sum(row['batch_' + stage + '_ms'] for stage in ('pack', 'h2d', 'kernel', 'd2h'))
        if row['native_total_ms'] <= 0 or batch_stages > row['native_total_ms'] + 1e-5 + abs(row['native_total_ms']) * 1e-8:
            raise ValueError('native total does not contain all measured batch stages')
        near(row['total_speedup'], row['seq_total_ms'] / row['batch_total_ms'], 'total speedup')
        near(row['kernel_speedup'], row['seq_kernel_ms'] / row['batch_kernel_ms'], 'kernel speedup')
        rows.append(row)
    if seen != expected_pairs or observed_order != expected_order or len(layouts) != 1:
        raise ValueError('missing expected rows, changed execution order, or inconsistent shape/allocation')
    for repetition in range(1, repetitions + 1):
        prefix_rows = sorted((row for row in rows if row['repetition'] == repetition),
                             key=lambda row: row['batch_size'])
        for earlier, later in zip(prefix_rows, prefix_rows[1:]):
            if any(later[column] <= earlier[column] for column in ('seq_total_ms', 'seq_kernel_ms')):
                raise ValueError('sequential prefix totals must increase with batch size')
    elapsed = float(record['elapsed_s'])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('invalid elapsed time')
    direction = 'ascending' if expected_batches == list(range(1, 129)) else (
        'descending' if expected_batches == list(range(128, 0, -1)) else 'custom')
    info = dict(name=name, kernel_label=label, phase=record['phase'], capacity=capacity,
                cpu_checked=is_cpu, csv=csv_path.name,
                layout=dict(zip(('nr_dpus', 'rows', 'blocks', 'block_cols'), next(iter(layouts)))),
                measured_cases=len(rows),
                verified_output_instances=sum(row['verified_outputs'] for row in rows),
                batch_sizes=expected_batches, repetitions=repetitions,
                direction=direction, elapsed_s=elapsed,
                binary_sha256=record['binary_sha256'], host_sha256=record['host_sha256'])
    return info, rows


def summarize(rows):
    batch_sizes = {row['batch_size'] for row in rows}
    if len(batch_sizes) != 1:
        raise ValueError('mixed logical batch sizes')
    batch = next(iter(batch_sizes))
    result = dict(batch_size=batch, samples=len(rows), launch_capacity=rows[0]['launch_capacity'],
                  launch_count=rows[0]['launch_count'],
                  run_names=[row['run_name'] for row in rows])
    timings = sorted({key for row in rows for key in row if key.endswith('_ms')})
    for timing in timings:
        result[timing] = stats([row[timing] for row in rows])
    result['qps'] = 1000.0 * batch / result['batch_total_ms']['mean']
    result['kernel_qps'] = 1000.0 * batch / result['batch_kernel_ms']['mean']
    result['seq_qps'] = 1000.0 * batch / result['seq_total_ms']['mean']
    result['total_speedup'] = result['seq_total_ms']['mean'] / result['batch_total_ms']['mean']
    result['kernel_speedup'] = result['seq_kernel_ms']['mean'] / result['batch_kernel_ms']['mean']
    result['amortized_ms_per_query'] = result['batch_total_ms']['mean'] / batch
    for metric in ('batch_qps', 'seq_qps', 'total_speedup'):
        result[metric + '_sample_range'] = [min(row[metric] for row in rows),
                                            max(row[metric] for row in rows)]
    return result


def tidy_csv(performance):
    fields = ('nr_dpus', 'kernel_label', 'batch_size', 'samples', 'launch_capacity',
              'launch_count', 'batch_total_ms', 'batch_total_min_ms', 'batch_total_max_ms',
              'batch_kernel_ms', 'batch_pack_ms', 'batch_h2d_ms', 'batch_d2h_ms',
              'config_ms', 'native_total_ms', 'qps', 'qps_sample_min', 'qps_sample_max', 'seq_total_ms', 'seq_qps',
              'total_speedup', 'kernel_speedup', 'amortized_ms_per_query')
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for dpus, kernels in sorted(performance.items(), key=lambda item: int(item[0])):
        for label, kernel in kernels.items():
            for batch, result in sorted(kernel['batches'].items(), key=lambda item: int(item[0])):
                row = dict(nr_dpus=dpus, kernel_label=label)
                for field in ('batch_size', 'samples', 'launch_capacity', 'launch_count',
                              'qps', 'seq_qps', 'total_speedup', 'kernel_speedup',
                              'amortized_ms_per_query'):
                    row[field] = result[field]
                for field in ('batch_total_ms', 'batch_kernel_ms', 'batch_pack_ms',
                              'batch_h2d_ms', 'batch_d2h_ms', 'seq_total_ms',
                              'config_ms', 'native_total_ms'):
                    row[field] = result[field]['mean']
                row.update(batch_total_min_ms=result['batch_total_ms']['min'],
                           batch_total_max_ms=result['batch_total_ms']['max'],
                           qps_sample_min=result['batch_qps_sample_range'][0],
                           qps_sample_max=result['batch_qps_sample_range'][1])
                writer.writerow(row)
    return handle.getvalue()


def plot(directory, report):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/impress_batch_sweep_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outputs = []
    for dpus, kernels in report['performance'].items():
        if not kernels:
            continue
        plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13,
                             'axes.labelsize': 12, 'legend.fontsize': 10,
                             'pdf.fonttype': 42, 'ps.fonttype': 42})
        fig, axes = plt.subplots(3, 1, figsize=(12, 13), sharex=True,
                                 gridspec_kw={'hspace': 0.16})
        all_baseline_qps = []
        all_baseline_total_ms = []
        seq_completion = collections.defaultdict(list)
        qps_bounds, speedup_bounds = [], [1.0]
        for label in CAPACITIES:
            if label not in kernels:
                continue
            kernel = kernels[label]
            values = [kernel['batches'][str(batch)] for batch in range(1, 129)]
            xs = list(range(1, 129))
            color, linestyle = STYLES[label]
            sample_count = len(kernel['process_names'])
            legend_label = DISPLAY[label]
            if report['status'] != 'COMPLETE':
                legend_label += f' [{sample_count} sweep' + ('s]' if sample_count != 1 else ']')
            lineargs = dict(color=color, linestyle=linestyle, linewidth=1.8,
                            label=legend_label)
            for entry in values:
                qps_bounds.extend([entry['qps'], *entry['batch_qps_sample_range']])
                speedup_bounds.extend([entry['total_speedup'], *entry['total_speedup_sample_range']])
            axes[0].plot(xs, [v['qps'] for v in values], **lineargs)
            axes[0].fill_between(xs, [v['batch_qps_sample_range'][0] for v in values],
                                 [v['batch_qps_sample_range'][1] for v in values],
                                 color=color, alpha=0.10, linewidth=0)
            axes[1].plot(xs, [v['total_speedup'] for v in values], **lineargs)
            axes[1].fill_between(xs, [v['total_speedup_sample_range'][0] for v in values],
                                 [v['total_speedup_sample_range'][1] for v in values],
                                 color=color, alpha=0.10, linewidth=0)
            axes[2].plot(xs, [v['batch_total_ms']['mean'] for v in values], **lineargs)
            axes[2].fill_between(xs, [v['batch_total_ms']['min'] for v in values],
                                 [v['batch_total_ms']['max'] for v in values],
                                 color=color, alpha=0.10, linewidth=0)
            all_baseline_qps.extend(kernel['baseline_process_qps'])
            all_baseline_total_ms.extend(kernel['baseline_process_total_ms'])
            for value in values:
                seq_completion[value['batch_size']].append(value['seq_total_ms']['mean'])
        baseline_qps = 128000.0 / statistics.mean(all_baseline_total_ms)
        axes[0].axhspan(min(all_baseline_qps), max(all_baseline_qps),
                       color='#777777', alpha=0.12)
        axes[0].axhline(baseline_qps, color='#555555', linestyle=':', linewidth=1.6,
                       label=f'Sequential single-query baseline ({baseline_qps:.2f} QPS)')
        axes[1].axhline(1.0, color='#555555', linestyle=':', linewidth=1.6)
        xs = sorted(seq_completion)
        axes[2].plot(xs, [statistics.mean(seq_completion[x]) for x in xs],
                     color='#555555', linestyle=':', linewidth=1.6)
        titles = ('Throughput', 'Speedup over the same number of sequential single queries',
                  'Measured completion time for the entire logical batch')
        ylabels = ('Queries per second', 'Total speedup (×)', 'Milliseconds')
        for axis, title, ylabel in zip(axes, titles, ylabels):
            axis.set_title(title, loc='left', pad=8)
            axis.set_ylabel(ylabel)
            axis.grid(True, alpha=0.20)
            axis.set_xlim(1, 128)
            for boundary in (16, 32, 48, 64, 80, 96, 112):
                axis.axvline(boundary, color='#999999', linewidth=0.65, alpha=0.18)
        qps_bounds.extend([baseline_qps, *all_baseline_qps])
        for axis, bounds in ((axes[0], qps_bounds), (axes[1], speedup_bounds)):
            lower, upper = min(bounds), max(bounds)
            padding = max((upper - lower) * 0.07, upper * 0.01)
            axis.set_ylim(max(0.0, lower - padding), upper + padding)
        axes[2].set_ylim(bottom=0)
        axes[2].set_xticks([1, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128])
        axes[2].set_xlabel('Logical batch size (queries); batches above capacity use multiple launches')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.012),
                   ncol=2, frameon=False)
        fig.suptitle(f'Batch Fermat sweep · {dpus} DPUs · 16,384 rows × 54 blocks × 385 columns',
                     y=0.984, fontsize=15, fontweight='bold')
        expected_labels = set(report['required_kernels']) | set(kernels)
        observed_sweeps = sum(len(kernel['process_names']) for kernel in kernels.values())
        if report['status'] == 'COMPLETE':
            progress = 'Complete · two opposite-order sweeps per kernel'
        else:
            progress = (f'{report["status"]} · {observed_sweeps}/{2 * len(expected_labels)} sweeps completed'
                        f' · {len(kernels)}/{len(expected_labels)} kernels available')
        fig.text(0.5, 0.956, progress, ha='center', fontsize=11, fontweight='bold',
                 color='#a15b00' if report['status'] == 'INCOMPLETE' else '#444444')
        fig.text(0.5, 0.934,
                 'QPS = queries / mean time; shading shows the observed sweep range, not a confidence interval.',
                 ha='center', fontsize=10, color='#444444')
        if report.get('followup'):
            fig.text(0.5, 0.914,
                     'Gray QPS reference uses 128 sequential calls; speedups use each matched batch-size prefix.\n'
                     'Small-batch prefix speedups include first-call baseline outliers; the 10-repeat follow-up is in followup_summary.csv.',
                     ha='center', va='top', fontsize=9, color='#555555', linespacing=1.4)
        legend_rows = math.ceil(len(handles) / 2)
        fig.subplots_adjust(top=0.862 if report.get('followup') else 0.90,
                            bottom=0.08 + 0.018 * legend_rows, left=0.10, right=0.98)
        for suffix in ('png', 'pdf'):
            path = output_file(directory, f'batch_sweep_{dpus}.{suffix}')
            fig.savefig(path, dpi=180, bbox_inches='tight',
                        metadata={'Title': f'Batch Fermat sweep on {dpus} DPUs'})
            outputs.append(path.name)
        plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', type=Path, default=DEFAULT_DIR)
    parser.add_argument('--required-kernels', default=','.join(PRIMARY),
                        help='Comma-separated labels required for a complete report')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    directory = args.artifact_dir.absolute()
    if directory.is_symlink() or directory.resolve() != directory or not directory.is_dir():
        parser.error('artifact directory must exist and contain no symlink path components')
    if not directory.is_relative_to(ARTIFACT_ROOT) or directory == ARTIFACT_ROOT:
        parser.error('artifact directory must be below benchmarks/results/diagnostics/pim_batch')
    required = args.required_kernels.split(',')
    if len(set(required)) != len(required) or any(label not in CAPACITIES for label in required):
        parser.error('invalid required kernel labels')
    protected = check_protected(directory)
    report = dict(
        status='INCOMPLETE', protected_files_verified=len(protected), required_kernels=required,
        analysis_script_sha256=digest(Path(__file__)),
        qps_formula='1000 * logical_batch / mean(batch_total_ms)',
        speedup_formula='mean(seq_total_ms) / mean(batch_total_ms)',
        timing_scope='Sum of physical AnswerPacked timed intervals plus configuration transfers. Includes pack, H2D, launch and D2H; excludes preload, warmups, validation, wrapper allocation/copy overhead and application work.',
        baseline_scope='Prefix sums of separately measured sequential single-query calls in each process; reused across logical batch sizes.',
        latency_note='Batch completion time excludes queue/fill delay. Time divided by batch size is amortized cost, not per-request latency.',
        uncertainty_note='Two independent sweeps in opposite orders; min/max shading is an observed sample range, not a confidence interval.',
        counts_note='Measured output instances include repetitions. Untimed warmups and independent baseline CPU-reference checks are excluded.',
        successful_runs=[], failed_runs=[], pending_artifacts=[], validation={}, performance={}, followup={}, plots=[])
    record_path = directory / 'commands.jsonl'
    lines = input_file(record_path).read_text().splitlines() if record_path.exists() else []
    records, names = [], set()
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
            name = record['name']
            if name in names:
                raise ValueError('duplicate completed run name')
            names.add(name)
            records.append(record)
        except Exception as exc:
            report['failed_runs'].append(dict(line=line_number, reason=str(exc)))
    performance = collections.defaultdict(list)
    process_info = collections.defaultdict(list)
    followup = collections.defaultdict(list)
    followup_info = collections.defaultdict(list)
    categories = collections.defaultdict(list)
    for record in records:
        try:
            if record['returncode'] != 0:
                raise ValueError('process returned ' + str(record['returncode']))
            info, rows = read_run(directory, record, protected)
            report['successful_runs'].append(info)
            category = (info['kernel_label'] + ('_followup' if info['phase'] == 'followup' else '')
                        + ('_cpu_checked' if info['cpu_checked'] else '_baseline_only'))
            categories[category].append(info)
            if info['phase'] == 'performance':
                key = info['layout']['nr_dpus'], info['kernel_label']
                performance[key].extend(rows)
                process_info[key].append(info)
            elif info['phase'] == 'followup':
                key = info['layout']['nr_dpus'], info['kernel_label']
                followup[key].extend(rows)
                followup_info[key].append(info)
        except Exception as exc:
            report['failed_runs'].append(dict(name=record.get('name'), reason=str(exc)))
    for category, runs in categories.items():
        report['validation'][category] = dict(
            runs=len(runs), measured_cases=sum(run['measured_cases'] for run in runs),
            verified_output_instances=sum(run['verified_output_instances'] for run in runs))
    for (dpus, label), rows in sorted(performance.items()):
        info = process_info[dpus, label]
        directions = collections.Counter(run['direction'] for run in info)
        completed = directions == {'ascending': 1, 'descending': 1}
        entry = dict(complete_two_sweeps=completed, process_names=[run['name'] for run in info],
                     sweep_directions=dict(directions), batches={}, baseline_process_qps=[],
                     baseline_process_total_ms=[])
        for batch in range(1, 129):
            entry['batches'][str(batch)] = summarize([row for row in rows if row['batch_size'] == batch])
        entry['baseline_process_qps'] = [row['seq_qps'] for row in rows if row['batch_size'] == 128]
        entry['baseline_process_total_ms'] = [row['seq_total_ms'] for row in rows if row['batch_size'] == 128]
        entry['baseline_qps_128'] = entry['batches']['128']['seq_qps']
        entry['faster_than_sequential_ranges'] = ranges(
            int(batch) for batch, result in entry['batches'].items() if result['total_speedup'] > 1)
        entry['slower_than_sequential_ranges'] = ranges(
            int(batch) for batch, result in entry['batches'].items() if result['total_speedup'] < 1)
        entry['both_sweeps_faster_ranges'] = ranges(
            int(batch) for batch, result in entry['batches'].items()
            if result['total_speedup_sample_range'][0] > 1)
        entry['peak_qps_batch'] = max(range(1, 129), key=lambda batch: entry['batches'][str(batch)]['qps'])
        entry['anchors'] = {str(batch): entry['batches'][str(batch)] for batch in ANCHORS}
        report['performance'].setdefault(str(dpus), {})[label] = entry
    for (dpus, label), rows in sorted(followup.items()):
        entry = dict(process_names=[run['name'] for run in followup_info[dpus, label]],
                     batches={}, purpose='Ten repetitions at batches 1,2,4,8 to check small-batch baseline variability; excluded from the primary sweep aggregates and plots.')
        for batch in sorted({row['batch_size'] for row in rows}):
            selected = [row for row in rows if row['batch_size'] == batch]
            entry['batches'][str(batch)] = summarize(selected)
            entry['batches'][str(batch)]['measurements'] = [
                {column: row[column] for column in
                 ('run_name', 'repetition', 'seq_total_ms', 'batch_total_ms',
                  'config_ms', 'seq_qps', 'batch_qps', 'total_speedup')}
                for row in selected]
        report['followup'].setdefault(str(dpus), {})[label] = entry
    raw_names = {path.stem for ext in ('*.csv', '*.log') for path in directory.glob(ext)
                 if path.name not in ('summary.csv', 'followup_summary.csv')}
    report['pending_artifacts'] = sorted(raw_names - names)
    complete = bool(report['performance']) and all(
        all(label in kernels and kernels[label]['complete_two_sweeps'] for label in required)
        and all(kernel['complete_two_sweeps'] for kernel in kernels.values())
        for kernels in report['performance'].values())
    report['status'] = 'FAILED' if report['failed_runs'] else ('COMPLETE' if complete else 'INCOMPLETE')
    if not args.no_plots and report['performance']:
        report['plots'] = plot(directory, report)
    output_file(directory, 'summary.csv').write_text(tidy_csv(report['performance']))
    if report['followup']:
        output_file(directory, 'followup_summary.csv').write_text(tidy_csv(report['followup']))
    output_file(directory, 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], protected_files_verified=len(protected),
                         successful_runs=len(report['successful_runs']),
                         failed_runs=report['failed_runs'], pending_artifacts=report['pending_artifacts'],
                         validation=report['validation'], plots=report['plots'],
                         followup={dpus: {label: {batch: dict(qps=value['qps'], speedup=value['total_speedup'],
                                      total_ms=value['batch_total_ms']['mean'], samples=value['samples'])
                                      for batch, value in kernel['batches'].items()}
                                     for label, kernel in kernels.items()}
                                   for dpus, kernels in report['followup'].items()},
                         anchors={dpus: {label: {batch: dict(qps=value['qps'],
                                             speedup=value['total_speedup'],
                                             total_ms=value['batch_total_ms']['mean'])
                                             for batch, value in kernel['anchors'].items()}
                                         for label, kernel in kernels.items()}
                                  for dpus, kernels in report['performance'].items()}), indent=2))
    return 1 if report['failed_runs'] else (0 if complete else 2)


if __name__ == '__main__':
    sys.exit(main())
