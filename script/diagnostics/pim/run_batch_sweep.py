#!/usr/bin/env python3
"""Run an isolated logical-batch 1..128 sweep without rebuilding any kernel.

Device jobs run serially. Each logical request is split by the explicitly
selected binary's launch capacity. Completed commands, hashes, CSVs and logs
are kept under the fresh artifact directory. Existing run files are never
replaced. The default scope is the three validated main batch versions.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927'
KERNELS = {
    'qps4': (16, 'build/dpu_gemv_fermat_batch_qps.bin'),
    'fused8_cap16': (16, 'benchmarks/results/diagnostics/pim_batch/qps_eight_20260927/batch_eight_fused.bin'),
    'fused8_cap64': (64, 'benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927/batch_eight_cap64.bin'),
    'row2_query2': (16, 'benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927/batch_2x2.bin'),
    'row2_query2_staggered': (16, 'benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927/batch_2x2_staggered.bin'),
}
BOUNDARIES = '1,2,3,4,7,8,9,15,16,17,31,32,33,63,64,65,66,95,96,97,127,128'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_protected(out):
    before = json.loads((out / 'protected_before.json').read_text())
    after = {name: digest(ROOT / name) for name in before}
    if before != after:
        changed = [name for name in before if before[name] != after[name]]
        raise RuntimeError('Protected files changed: ' + ', '.join(changed))
    (out / 'protected_after.json').write_text(json.dumps(after, indent=2) + '\n')


def validate_csv(path, options, capacity):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    value = lambda flag: options[options.index(flag) + 1]
    sizes = list(range(1, 129)) if value('--batch-sizes') == 'all' else sorted(set(map(int, value('--batch-sizes').split(','))))
    repetitions = int(value('--repetitions'))
    expected = {(batch, rep) for batch in sizes for rep in range(1, repetitions + 1)}
    actual = [(int(row['batch_size']), int(row['repetition'])) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError('Incomplete or duplicate CSV coverage: ' + str(path))
    for row in rows:
        batch = int(row['batch_size'])
        if (row['verified'] != '1' or int(row['launch_capacity']) != capacity or
                int(row['launch_count']) != (batch + capacity - 1) // capacity or
                int(row['cpu_checked']) != int('--cpu-check' in options)):
            raise RuntimeError('Invalid CSV verification/launch metadata: ' + str(path))
    return rows


def run(out, name, label, phase, options, profile=None, resume=False):
    csv_path, log_path = out / (name + '.csv'), out / (name + '.log')
    capacity, relative_binary = KERNELS[label]
    binary = ROOT / relative_binary
    host = out / 'pim_batch_sweep_bench'
    records = out / 'commands.jsonl'
    previous = [json.loads(line) for line in records.read_text().splitlines()] if records.exists() else []
    matches = [record for record in previous if record['name'] == name]
    if csv_path.exists() or log_path.exists() or matches:
        if resume and len(matches) == 1 and matches[0]['returncode'] == 0:
            rows = validate_csv(csv_path, options, capacity)
            if (matches[0]['binary_sha256'] == digest(binary) and
                    matches[0]['host_sha256'] == digest(host) and
                    matches[0]['argv'][matches[0]['argv'].index('--out') + 2:] == options):
                check_protected(out)
                print('SKIP completed ' + name, flush=True)
                return
        raise RuntimeError('Refusing existing/incomplete run: ' + name)
    check_protected(out)
    command = ['timeout', '--kill-after=5s', '900s', str(host),
               '--baseline-binary', str(ROOT / 'build/dpu_gemv_fermat.bin'),
               '--batch-binary', str(binary), '--launch-capacity', str(capacity),
               '--out', str(csv_path), *options]
    environment = dict(os.environ)
    environment.pop('UPMEM_PROFILE', None)
    if profile:
        environment['UPMEM_PROFILE'] = profile
    record = {'name': name, 'kernel_label': label, 'phase': phase,
              'argv': command, 'UPMEM_PROFILE': profile or 'unset',
              'binary_sha256': digest(binary), 'host_sha256': digest(host)}
    print('START ' + name, flush=True)
    start = time.monotonic()
    with log_path.open('x') as handle:
        result = subprocess.run(command, cwd=ROOT, env=environment,
                                stdout=handle, stderr=subprocess.STDOUT)
    record.update(returncode=result.returncode, elapsed_s=time.monotonic() - start)
    with records.open('a') as handle:
        handle.write(json.dumps(record) + '\n')
    check_protected(out)
    if result.returncode:
        print(log_path.read_text()[-12000:], flush=True)
        raise RuntimeError(f'{name}: process returned {result.returncode}')
    rows = validate_csv(csv_path, options, capacity)
    print(f'PASS {name}: {len(rows)} measured cases; '
          f'{sum(int(row["verified_outputs"]) for row in rows):,} output instances; '
          f'{record["elapsed_s"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('validation', 'performance', 'followup'))
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--include-diagnostics', action='store_true')
    parser.add_argument('--kernels', help='Optional comma-separated subset of configured kernel labels')
    parser.add_argument('--resume', action='store_true', help='Skip recorded successful runs; never replace outputs')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.output_dir.is_symlink() or (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve() not in out.parents:
        parser.error('output-dir must be an unlinked subdirectory of benchmarks/results/diagnostics/pim_batch')
    if not (out / 'protected_before.json').is_file():
        parser.error('output-dir needs its pre-experiment protected-file snapshot')
    labels = list(KERNELS) if args.include_diagnostics else list(KERNELS)[:3]
    if args.kernels:
        labels = args.kernels.split(',')
        if len(set(labels)) != len(labels) or any(label not in KERNELS for label in labels):
            parser.error('unknown or repeated kernel label')
    if args.phase == 'validation':
        for label in labels:
            for edges in (False, True):
                run(out, f'cpu_rank2_{label}_{"edges" if edges else "random"}', label, 'validation',
                    ['--dpus', '64', '--rows', '2115', '--blocks', '3', '--block-cols', '65',
                     '--batch-sizes', 'all', '--repetitions', '1', '--cpu-check', '--memory-check',
                     '--order', 'descending' if edges else 'ascending'] + (['--edge-values'] if edges else []),
                    profile='rankPath=/dev/dpu_rank2', resume=args.resume)
            run(out, f'cpu_all_{label}', label, 'validation',
                ['--dpus', '0', '--rows', '16797', '--blocks', '1', '--block-cols', '385',
                 '--batch-sizes', BOUNDARIES, '--repetitions', '1', '--cpu-check', '--memory-check',
                 '--edge-values'], resume=args.resume)
            run(out, f'cpu_idle_{label}', label, 'validation',
                ['--dpus', '64', '--rows', '5', '--blocks', '3', '--block-cols', '9',
                 '--batch-sizes', BOUNDARIES, '--repetitions', '1', '--cpu-check', '--memory-check',
                 '--edge-values'], profile='rankPath=/dev/dpu_rank2', resume=args.resume)
    elif args.phase == 'followup':
        for label in labels:
            run(out, f'followup_small_{label}', label, 'followup',
                ['--dpus', '0', '--batch-sizes', '1,2,4,8', '--order', 'ascending', '--repetitions', '10'],
                resume=args.resume)
    else:
        for index, order in enumerate(('ascending', 'descending')):
            for label in labels if index == 0 else reversed(labels):
                run(out, f'perf_{index}_{label}', label, 'performance',
                    ['--dpus', '0', '--batch-sizes', 'all', '--order', order, '--repetitions', '1'],
                    resume=args.resume)
    check_protected(out)


if __name__ == '__main__':
    main()
