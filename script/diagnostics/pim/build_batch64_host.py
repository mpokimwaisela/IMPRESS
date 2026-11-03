#!/usr/bin/env python3
"""Build a separate batch benchmark supporting 1..64 queries per launch.

The working benchmark and build are read only. Generated source changes only
batch limits, help/defaults, and requiring an explicit --batch-binary. Timed
operations and validation are otherwise identical to the working benchmark.
Generated targets must be fresh: existing files and output-directory symbolic
links are refused. This builder never allocates or launches DPUs.
"""
import argparse
import difflib
import hashlib
import json
import pathlib
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
from build_profile_host import build_flags, replace_once

ROOT = pathlib.Path(__file__).resolve().parents[3]


def fingerprint(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file()}


def extend_batch(source):
    source = replace_once(source, 'constexpr uint32_t kMaxBatchSize = 16;',
                          'constexpr uint32_t kMaxBatchSize = 64;')
    source = replace_once(source,
                          'std::vector<uint32_t> batch_sizes{1, 2, 4, 8, 16};',
                          'std::vector<uint32_t> batch_sizes{8, 16, 32, 64};')
    source = replace_once(source, 'batch sizes must be between 1 and 16',
                          'batch sizes must be between 1 and 64')
    source = replace_once(source, '--batch-sizes 1,2,4,8,16',
                          '--batch-sizes 1..64    Default: 8,16,32,64 (comma-separated)')
    source = replace_once(source, '--kernel original|qps Default: original',
                          '--kernel original|qps Accepted for compatibility; explicit binary required')
    source = replace_once(source,
                          '--batch-binary PATH   Overrides --kernel regardless of option order',
                          '--batch-binary PATH   Required: use an isolated MAX_BATCH_SIZE=64 kernel')
    source = replace_once(source, r'''  if (options.batch_binary.empty()) {
    options.batch_binary = std::string(DPU_BINARY_DIR) +
        (options.kernel == "qps" ? "/dpu_gemv_fermat_batch_qps.bin"
                                 : "/dpu_gemv_fermat_batch.bin");
  }''', r'''  if (options.batch_binary.empty()) {
    throw std::invalid_argument(
        "--batch-binary is required; select an isolated MAX_BATCH_SIZE=64 kernel");
  }''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927')
    parser.add_argument('--build-dir', type=pathlib.Path, default=ROOT / 'build')
    args = parser.parse_args()
    if args.output_dir.is_symlink():
        parser.error("--output-dir must not be a symbolic link")
    output_dir = args.output_dir.resolve()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
    if artifact_root not in output_dir.parents:
        parser.error('output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
    build_dir = args.build_dir.resolve()
    source = ROOT / 'src/emvp/apps/pim_batch_benchmark.cpp'
    build_target = build_dir / 'emvp/CMakeFiles/pim_batch_bench.dir'
    flags_path = build_target / 'flags.make'
    link_path = build_target / 'link.txt'
    copied_source = output_dir / 'pim_batch64_benchmark.cpp'
    object_path = output_dir / 'pim_batch64_benchmark.o'
    executable = output_dir / 'pim_batch64_bench'
    manifest_path = output_dir / 'batch64_host_build.json'
    patch_path = output_dir / 'batch64_host_source.patch'
    protected = [source, flags_path, link_path,
                 build_dir / 'emvp/libemvp_core.a', build_dir / 'emvp/pim_batch_bench']
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.c'))
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.h'))
    protected.extend(build_dir.glob('dpu*.bin'))
    generated = [copied_source, object_path, executable, manifest_path, patch_path]
    for path in generated:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite generated target: {path}')
    output_dir.mkdir(parents=True, exist_ok=True)
    before = fingerprint(protected)
    original_source = source.read_text()
    modified_source = extend_batch(original_source)
    source_patch = ''.join(difflib.unified_diff(
        original_source.splitlines(keepends=True),
        modified_source.splitlines(keepends=True),
        fromfile=str(source), tofile=str(copied_source)))
    commands = []
    try:
        copied_source.write_text(modified_source)
        patch_path.write_text(source_patch)
        link_command = shlex.split(link_path.read_text())
        compile_command = [link_command[0], *build_flags(flags_path),
                           '-c', str(copied_source), '-o', str(object_path)]
        commands.append(compile_command)
        subprocess.run(compile_command, check=True)
        old_object = 'CMakeFiles/pim_batch_bench.dir/apps/pim_batch_benchmark.cpp.o'
        if link_command.count(old_object) != 1 or link_command.count('-o') != 1:
            raise RuntimeError('unexpected benchmark link command')
        link_command[link_command.index(old_object)] = str(object_path)
        link_command[link_command.index('-o') + 1] = str(executable)
        commands.append(link_command)
        subprocess.run(link_command, cwd=build_dir / 'emvp', check=True)
        manifest = {
            'original_source': str(source), 'source_sha256': before[str(source)],
            'max_batch_size': 64,
            'requires_explicit_batch_binary': True,
            'source_patch': source_patch,
            'commands': commands,
            'link_working_directory': str(build_dir / 'emvp'),
            'preserved_inputs': before,
            'generated_sha256': fingerprint([copied_source, executable, patch_path]),
            'layout_audit': [
                'Query and result allocation/strides use kMaxBatchSize.',
                'Runtime query count uses uint32 aux_data_0; 64 leaves diagnostic bit 31 clear.',
                'The existing 62 MiB maximum-layout guard bounds MRAM offsets/transfers below uint32.',
                'No timed operations or result-validation code were changed.',
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    finally:
        after = fingerprint(protected)
        if before != after:
            changed = sorted(path for path in before.keys() | after.keys()
                             if before.get(path) != after.get(path))
            raise RuntimeError(f'working inputs changed during build: {changed}')
    print(f'Built isolated host: {executable}')
    print(f'Preserved {len(before)} working source/build files (SHA-256 verified).')


if __name__ == '__main__':
    main()
