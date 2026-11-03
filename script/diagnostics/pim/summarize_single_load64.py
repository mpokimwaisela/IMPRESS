#!/usr/bin/env python3
"""Verify saved load64 experiment results and write summary.json/summary.csv.

No benchmark is launched. Only successful completed processes supply timings.
QPS is 1000 / mean(milliseconds); ranges describe independent process means.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'benchmarks/results/diagnostics/pim_single/load64_20260927'
FIELDS = ('pack_ms', 'h2d_ms', 'kernel_ms', 'd2h_ms', 'total_ms')
INPUT_HASHES = {}


def read(path, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    name = str(path.resolve().relative_to(ROOT))
    if name in INPUT_HASHES and INPUT_HASHES[name] != digest:
        raise ValueError(f'input changed while summarizing: {path}')
    INPUT_HASHES[name] = digest
    return data


def option(command, name, default):
    key = '--' + name
    return command[command.index(key) + 1] if key in command else default


def verify_builds(base):
    build = json.loads(read(base / 'kernel/single_load64_build.json'))
    guards = ('candidate_only_changes_fast_loop_operand_loading',
              'mac_assembly_constraints_and_arithmetic_source_unchanged',
              'slow_path_scalar_tails_prescans_dma_layout_tasklets_unchanged',
              'control_loaded_sections_identical_to_working', 'protected_sources_and_binaries_unchanged')
    if not all(build.get(key) is True for key in guards):
        raise ValueError('build is missing exact-control or load-only preservation checks')
    if build['protected_sha256_before'] != build['protected_sha256_after']:
        raise ValueError('build changed a protected working input')
    for path, digest in build['protected_sha256_after'].items():
        read(ROOT / path, digest)
    for label, item in build['builds'].items():
        for suffix, key in (('.bin', 'sha256'), ('.c', 'source_sha256'),
                            ('.s', 'assembly_sha256'), ('.dis', 'disassembly_sha256')):
            read(base / 'kernel' / ('single_' + label + suffix), item[key])
    host = json.loads(read(base / 'host/host_build.json'))
    read(ROOT / host['source'], host['source_sha256'])
    for name, digest in host['generated'].items():
        read(base / 'host' / name, digest)
    for path, digest in host['protected'].items():
        read(Path(path), digest)
    return build, host


def timings(data, run, phase):
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    defaults = {'queries': 8, 'repetitions': 5, 'rows': 16384, 'blocks': 54,
                'block-cols': 385, 'seed': 1, 'dpus': 0}
    options = {key: int(option(run['command'], key, value)) for key, value in defaults.items()}
    if phase == 'performance' and options != defaults | {'dpus': options['dpus']}:
        raise ValueError(f'{run["name"]}: expected full-workload 8-query, 5-repetition performance process')
    expected = {(rep, q) for rep in range(1, options['repetitions'] + 1) for q in range(options['queries'])}
    actual = {(int(row['repetition']), int(row['query'])) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f'{run["name"]}: incomplete/duplicate timed queries')
    allocations, matrices, query_hashes = set(), set(), {}
    for row in rows:
        if int(row['verified']) != 1 or int(row['verified_outputs']) != options['rows'] * options['blocks']:
            raise ValueError(f'{run["name"]}: output verification is incomplete')
        if phase == 'validation' and int(row['cpu_checked']) != 1:
            raise ValueError(f'{run["name"]}: missing independent CPU check')
        for field in ('rows', 'blocks', 'seed'):
            if int(row[field]) != options[field]:
                raise ValueError(f'{run["name"]}: {field} differs from command')
        if int(row['block_cols']) != options['block-cols'] or int(row['edge_values']) != int('--edge-values' in run['command']):
            raise ValueError(f'{run["name"]}: column count or edge-value mode mismatch')
        values = [float(row[field]) for field in FIELDS]
        if any(not math.isfinite(value) or value < 0 for value in values) or values[2] == 0 or values[4] == 0:
            raise ValueError(f'{run["name"]}: invalid timing')
        if not math.isclose(sum(values[:4]), values[4], abs_tol=1e-7, rel_tol=0):
            raise ValueError(f'{run["name"]}: timed stages do not sum to total')
        allocations.add(int(row['nr_dpus']))
        matrices.add(row['matrix_fnv1a64'])
        q = int(row['query'])
        if q in query_hashes and query_hashes[q] != row['query_fnv1a64']:
            raise ValueError(f'{run["name"]}: query fingerprint changed across repetitions')
        query_hashes[q] = row['query_fnv1a64']
    if len(allocations) != 1 or min(allocations) < 1 or (options['dpus'] and allocations != {options['dpus']}) or len(matrices) != 1:
        raise ValueError(f'{run["name"]}: inconsistent allocation or matrix fingerprint')
    signature = {'rows': options['rows'], 'blocks': options['blocks'], 'block_cols': options['block-cols'],
                 'seed': options['seed'], 'edge_values': int('--edge-values' in run['command']),
                 'matrix_fnv1a64': matrices.pop(), 'queries_fnv1a64': query_hashes}
    return rows, signature


def load_phase(base, phase, dpus, build, host):
    stem = 'validation' if phase == 'validation' else f'performance_d{dpus}'
    path = base / 'runs' / (stem + '_manifest.json')
    expected = ({f'val_{i}_e{edge}' for i in range(11) for edge in (0, 1)} |
                {'val_all_e0', 'val_all_e1', 'val_full_d0', 'val_full_d128'}) if phase == 'validation' else {
                    f'perf_d{dpus}_{i}_{label}' for i, label in enumerate(('control', 'load64', 'load64', 'control'))}
    if not path.exists():
        return {'status': 'MISSING', 'complete': False, 'missing_runs': sorted(expected), 'runs': []}, []
    manifest = json.loads(read(path))
    if manifest['phase'] != phase:
        raise ValueError(f'{path}: phase mismatch')
    if manifest['host']['sha256'] != host['generated']['single_load64_bench']:
        raise ValueError(f'{path}: host differs from recorded build')
    read(ROOT / manifest['host']['path'], manifest['host']['sha256'])
    for label, spec in manifest['binaries'].items():
        if spec['sha256'] != build['builds'][label]['sha256']:
            raise ValueError(f'{path}: {label} differs from recorded build')
        read(ROOT / spec['path'], spec['sha256'])
    processes, records, seen = [], [], set()
    for run in manifest['runs']:
        name = run['name']
        if name in seen or name not in expected or not run.get('completed_utc') or 'returncode' not in run:
            raise ValueError(f'{path}: invalid/duplicate/incomplete process record {name}')
        seen.add(name)
        expected_label = 'load64' if phase == 'validation' else name.rsplit('_', 1)[1]
        if run['label'] != expected_label:
            raise ValueError(f'{name}: incorrect candidate/control label')
        if phase == 'performance' and int(option(run['command'], 'dpus', 0)) != dpus:
            raise ValueError(f'{name}: incorrect requested allocation')
        if Path(run['command'][0]).resolve() != (ROOT / manifest['host']['path']).resolve():
            raise ValueError(f'{name}: command host differs from manifest')
        if Path(option(run['command'], 'binary', '')).resolve() != (ROOT / manifest['binaries'][run['label']]['path']).resolve():
            raise ValueError(f'{name}: command kernel differs from manifest')
        artifacts = {}
        for suffix, digest in run.get('artifacts', {}).items():
            if suffix not in ('.csv', '.log'):
                raise ValueError(f'{name}: unexpected artifact suffix')
            artifacts[suffix] = read(base / 'runs' / (name + suffix), digest)
        record = {key: run[key] for key in ('name', 'label', 'returncode', 'completed_utc', 'artifacts')}
        if run['returncode'] == 0:
            if '.csv' not in artifacts or '.log' not in artifacts:
                raise ValueError(f'{name}: successful process lacks artifacts')
            rows, signature = timings(artifacts['.csv'], run, phase)
            record.update(measured_queries=len(rows), verified_outputs=sum(int(row['verified_outputs']) for row in rows),
                          nr_dpus=int(rows[0]['nr_dpus']))
            processes.append({'name': name, 'label': run['label'], 'rows': rows, 'signature': signature,
                              'nr_dpus': record['nr_dpus']})
        else:
            record['failure_log_tail'] = artifacts.get('.log', b'').decode(errors='replace')[-2000:]
        records.append(record)
    if phase == 'performance' and len({item['nr_dpus'] for item in processes}) > 1:
        raise ValueError(f'{path}: actual DPU allocation changed between ABBA processes')
    complete = manifest['status'] == 'COMPLETE' and seen == expected and all(run['returncode'] == 0 for run in records)
    summary = {'status': manifest['status'], 'complete': complete, 'missing_runs': sorted(expected - seen),
               'runs': records, 'measured_queries': sum(run.get('measured_queries', 0) for run in records),
               'verified_output_instances': sum(run.get('verified_outputs', 0) for run in records)}
    return summary, processes


def aggregate(processes):
    signatures = {json.dumps(item['signature'], sort_keys=True) for item in processes}
    if len(signatures) > 1:
        raise ValueError('performance processes used different matrix/query fingerprints or shapes')
    allocations = {}
    for dpus in sorted({item['nr_dpus'] for item in processes}):
        labels = {}
        for label in ('control', 'load64'):
            selected = [item for item in processes if item['nr_dpus'] == dpus and item['label'] == label]
            if not selected:
                continue
            rows = [row for item in selected for row in item['rows']]
            measurements = {}
            for field in FIELDS:
                mean = statistics.mean(float(row[field]) for row in rows)
                process_means = [statistics.mean(float(row[field]) for row in item['rows']) for item in selected]
                measurements[field] = {'mean': mean, 'process_means': process_means,
                                       'process_mean_range': [min(process_means), max(process_means)]}
                if field in ('kernel_ms', 'total_ms'):
                    measurements[field].update(qps=1000 / mean,
                        process_qps_range=[1000 / max(process_means), 1000 / min(process_means)])
            labels[label] = {'processes': len(selected), 'measured_queries': len(rows),
                             'process_names': [item['name'] for item in selected], 'measurements': measurements}
        comparison = {}
        if len(labels) == 2:
            for field in ('kernel_ms', 'total_ms'):
                before = labels['control']['measurements'][field]['mean']
                after = labels['load64']['measurements'][field]['mean']
                comparison[field] = {'speedup': before / after, 'time_change_percent': (after / before - 1) * 100,
                                     'qps_change_percent': (before / after - 1) * 100}
        allocations[str(dpus)] = {'labels': labels, 'comparison': comparison}
    return allocations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=BASE)
    args = parser.parse_args()
    base = args.base_dir.resolve()
    if not base.is_relative_to(ROOT / 'benchmarks/results/diagnostics/pim_single'):
        parser.error('--base-dir must be inside benchmarks/results/diagnostics/pim_single')
    outputs = [base / 'summary.json', base / 'summary.csv']
    for path in outputs:
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            parser.error(f'unsafe derived output: {path}')
    build, host = verify_builds(base)
    validation, validation_processes = load_phase(base, 'validation', None, build, host)
    phases, processes = {'validation': validation}, []
    for dpus in (0, 128):
        phases[f'performance_d{dpus}'], items = load_phase(base, 'performance', dpus, build, host)
        processes.extend(items)
    failed = any(value['status'] == 'FAILED' or any(run['returncode'] for run in value['runs']) for value in phases.values())
    complete = all(value['complete'] for value in phases.values())
    status = 'COMPLETE' if complete else 'FAILED' if failed else 'PARTIAL'
    validation_signatures = {json.dumps(item['signature'], sort_keys=True)
                             for item in validation_processes if item['name'].startswith('val_full_')}
    if validation['complete'] and any(json.dumps(item['signature'], sort_keys=True) not in validation_signatures for item in processes):
        raise ValueError('performance workload does not match full CPU-checked validation input')
    performance = aggregate(processes) if validation['complete'] and not failed else {}
    summary = {'status': status, 'validation': validation,
               'performance_phases': {key: value for key, value in phases.items() if key != 'validation'},
               'cpu_checked_output_instances': validation.get('verified_output_instances', 0),
               'performance_verified_output_instances': sum(value.get('verified_output_instances', 0) for key, value in phases.items() if key != 'validation'),
               'performance': performance,
               'kernel_fast_loops': {label: item['fast_loop_analysis'] for label, item in build['builds'].items()},
               'definitions': {'qps': '1000 / mean query duration in ms; not mean reciprocal duration.',
                   'speedup': 'Mean control duration divided by mean load64 duration for the same matrix and queries.',
                   'ranges': 'Minimum/maximum of independent process means; two ABBA processes and 80 queries per label/allocation when complete. Ranges are not confidence intervals.',
                   'timing': 'total_ms = packing + H2D + launch + D2H. Setup, warmup and validation are excluded. Existing api_total_ms also excludes the returned-vector copy.'},
               'input_sha256': dict(sorted(INPUT_HASHES.items()))}
    outputs[0].write_text(json.dumps(summary, indent=2) + '\n')
    fields = ['status', 'nr_dpus', 'label', 'processes', 'measured_queries', 'kernel_ms', 'kernel_process_min_ms',
              'kernel_process_max_ms', 'kernel_qps', 'total_ms', 'total_process_min_ms', 'total_process_max_ms',
              'total_qps', 'kernel_speedup', 'total_speedup', 'kernel_time_change_percent', 'total_time_change_percent']
    with outputs[1].open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dpus, allocation in performance.items():
            for label, values in allocation['labels'].items():
                row = {'status': status, 'nr_dpus': dpus, 'label': label,
                       'processes': values['processes'], 'measured_queries': values['measured_queries']}
                for stage in ('kernel', 'total'):
                    metric = values['measurements'][stage + '_ms']
                    row.update({stage + '_ms': metric['mean'], stage + '_qps': metric['qps'],
                                stage + '_process_min_ms': metric['process_mean_range'][0],
                                stage + '_process_max_ms': metric['process_mean_range'][1]})
                    if label == 'control':
                        row.update({stage + '_speedup': 1, stage + '_time_change_percent': 0})
                    elif allocation['comparison']:
                        comparison = allocation['comparison'][stage + '_ms']
                        row.update({stage + '_speedup': comparison['speedup'], stage + '_time_change_percent': comparison['time_change_percent']})
                writer.writerow(row)
    print(status, 'CPU-checked outputs:', summary['cpu_checked_output_instances'],
          'performance-verified outputs:', summary['performance_verified_output_instances'])
    for dpus, allocation in performance.items():
        print(dpus, json.dumps(allocation['comparison']))
    print(outputs[0])


if __name__ == '__main__':
    main()
