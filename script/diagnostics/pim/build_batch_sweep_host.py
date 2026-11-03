#!/usr/bin/env python3
"""Build an isolated logical-batch (1..128) sweep host without changing kernels.

The selected unchanged kernel accepts --launch-capacity 16 or 64 physical
queries. Larger logical batches are split into consecutive launches. This
builder only reads the normal build; it never allocates DPUs. Fresh builds
create the protected-file snapshot consumed by run_batch_sweep.py.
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


def sweep_source(source):
    source = replace_once(source, 'constexpr uint32_t kMaxBatchSize = 16;',
                          'constexpr uint32_t kMaxBatchSize = 128;')
    source = replace_once(source, 'struct Options {', '''std::vector<uint32_t> AllBatchSizes() {
  std::vector<uint32_t> sizes(kMaxBatchSize);
  std::iota(sizes.begin(), sizes.end(), 1u);
  return sizes;
}

struct Options {''')
    source = replace_once(source, 'std::vector<uint32_t> batch_sizes{1, 2, 4, 8, 16};',
                          '''std::vector<uint32_t> batch_sizes = AllBatchSizes();
  uint32_t launch_capacity = 0;
  std::string order = "ascending";''')
    source = replace_once(source,
                          'std::vector<uint32_t> ParseBatchSizes(const std::string& value) {',
                          '''std::vector<uint32_t> ParseBatchSizes(const std::string& value) {
  if (value == "all") return AllBatchSizes();''')
    source = replace_once(source, 'batch sizes must be between 1 and 16',
                          'logical batch sizes must be between 1 and 128')
    source = replace_once(source, r'      << "  --batch-sizes 1,2,4,8,16\n"',
                          r'''      << "  --batch-sizes all|1,2,...,128   Default: all; logical query counts\n"
      << "  --launch-capacity 16|64       Required: match the selected kernel\n"
      << "  --order ascending|descending Default: ascending\n"''')
    source = replace_once(source, '--kernel original|qps Default: original',
                          '--kernel original|qps Accepted for compatibility; explicit binary required')
    source = replace_once(source, '--batch-binary PATH   Overrides --kernel regardless of option order',
                          '--batch-binary PATH   Required: choose a validated batch kernel')
    source = replace_once(source, '''    } else if (arg == "--repetitions") {''',
                          '''    } else if (arg == "--launch-capacity") {
      options.launch_capacity = ParseU32(require_value());
    } else if (arg == "--order") {
      options.order = require_value();
    } else if (arg == "--repetitions") {''')
    source = replace_once(source, '''  if (options.batch_binary.empty()) {
    options.batch_binary = std::string(DPU_BINARY_DIR) +
        (options.kernel == "qps" ? "/dpu_gemv_fermat_batch_qps.bin"
                                 : "/dpu_gemv_fermat_batch.bin");
  }
  return options;''', '''  if (options.batch_binary.empty()) {
    throw std::invalid_argument("--batch-binary is required");
  }
  if (options.launch_capacity != 16 && options.launch_capacity != 64) {
    throw std::invalid_argument("--launch-capacity must be explicitly set to 16 or 64");
  }
  if (options.order != "ascending" && options.order != "descending") {
    throw std::invalid_argument("--order must be ascending or descending");
  }
  if (options.order == "descending")
    std::reverse(options.batch_sizes.begin(), options.batch_sizes.end());
  return options;''')

    # Only physical launch capacity governs MRAM, buffer allocation, and stride.
    begin = source.index('class FermatBatchContext {')
    end = source.index('\nstruct SequentialRun {', begin)
    context = source[begin:end].replace('kMaxBatchSize', 'launch_capacity_')
    context = replace_once(context,
                          'FermatBatchContext(uint32_t requested_dpus, const std::string& binary) {',
                          '''FermatBatchContext(uint32_t requested_dpus, const std::string& binary,
                     uint32_t launch_capacity)
      : launch_capacity_(launch_capacity) {
    if (launch_capacity_ != 16 && launch_capacity_ != 64)
      throw std::invalid_argument("invalid physical launch capacity");''')
    context = replace_once(context, '  void ConfigureBatchSize(uint32_t batch_size) {',
                          '  double ConfigureBatchSize(uint32_t batch_size) {')
    context = replace_once(context,
                          '    std::vector<dpu_arguments_t> arguments(nr_dpus_);',
                          '''    if (batch_size == batch_size_) return 0.0;
    const auto configure_start = Clock::now();
    std::vector<dpu_arguments_t> arguments(nr_dpus_);''')
    context = replace_once(context, '''    batch_size_ = batch_size;
  }

  const std::vector<uint32_t>& AnswerPacked(''', '''    batch_size_ = batch_size;
    return ElapsedMs(configure_start);
  }

  void ResetConfiguration() { batch_size_ = 0; }

  const std::vector<uint32_t>& AnswerPacked(''')
    context = replace_once(context, '''      const std::vector<std::vector<uint32_t>>& queries) {
    if (batch_size_ == 0u || queries.size() != batch_size_) {''',
                          '''      const std::vector<std::vector<uint32_t>>& queries,
      uint32_t query_offset, uint32_t query_count) {
    if (batch_size_ == 0u || query_count != batch_size_ ||
        size_t(query_offset) + query_count > queries.size()) {''')
    context = replace_once(context, '''    for (const auto& query : queries) {
      if (query.size() != n_cols_) {''', '''    for (uint32_t q = 0; q < query_count; ++q) {
      if (queries[query_offset + q].size() != n_cols_) {''')
    context = context.replace('queries[q].data()', 'queries[query_offset + q].data()')
    context = replace_once(context, '''      const std::vector<std::vector<uint32_t>>& sequential,
      size_t* mismatch_index = nullptr''', '''      const std::vector<std::vector<uint32_t>>& sequential,
      uint32_t query_offset, uint32_t query_count,
      size_t* mismatch_index = nullptr''')
    context = replace_once(context, '''    if (sequential.size() != batch_size_) {''',
                          '''    if (query_count != batch_size_ ||
        size_t(query_offset) + query_count > sequential.size()) {''')
    context = context.replace('sequential[q].data()', 'sequential[query_offset + q].data()')
    context = replace_once(context,
                          '(static_cast<size_t>(q) * nr_dpus_ + d) * elems_C_ + i;',
                          '(static_cast<size_t>(query_offset + q) * nr_dpus_ + d) * elems_C_ + i;')
    context = replace_once(context, '''      const std::vector<std::vector<uint32_t>>& sequential) {
    // Called only''', '''      const std::vector<std::vector<uint32_t>>& sequential,
      uint32_t query_offset) {
    // Called only''')
    context = context.replace('<< " query=" << q',
                              '<< " query=" << query_offset + q << " local_query=" << q')
    context = replace_once(context, '''    ConfigureBatchSize(1);
    if (failed)''', '''    ResetConfiguration();  // Diagnostic mode changed aux_data_0 directly.
    ConfigureBatchSize(1);
    if (failed)''')
    context = replace_once(context, '  uint32_t batch_size_ = 0;',
                          '  const uint32_t launch_capacity_;\n  uint32_t batch_size_ = 0;')
    source = source[:begin] + context + source[end:]
    source = replace_once(source, 'const uint32_t maximum_batch = options.batch_sizes.back();',
                          '''const uint32_t maximum_batch =
        *std::max_element(options.batch_sizes.begin(), options.batch_sizes.end());''')

    start = source.index('      for (uint32_t batch_size : options.batch_sizes) {')
    end = source.index('\n    std::cerr << "Loading experimental batch kernel:', start)
    source = source[:start] + '''      // Measure each single-query prefix once per repetition. Prefix B is
      // exactly B serial calls, with result checking excluded from timing.
      for (int repetition = 1; repetition <= options.repetitions; ++repetition) {
        Timing aggregate;
        for (uint32_t q = 0; q < maximum_batch; ++q) {
          const auto& check = baseline.AnswerPacked(queries[q].data());
          aggregate = aggregate + FromPimTiming(baseline.LastAnswerTiming());
          const uint32_t rows_per_dpu = CeilDiv(parameters.m, actual_dpus);
          const uint32_t padded = RoundUp(rows_per_dpu, 2);
          for (uint32_t row = 0; row < parameters.m; ++row) {
            for (uint32_t block = 0; block < parameters.s; ++block) {
              const size_t i = (size_t(row / rows_per_dpu) * parameters.s + block) * padded +
                               row % rows_per_dpu;
              if (check[i] != expected[q][i])
                throw std::runtime_error("sequential baseline is not repeatable at DPU " +
                    std::to_string(row / rows_per_dpu));
            }
          }
          sequential_runs.push_back(SequentialRun{q + 1, repetition, aggregate});
        }
      }
    }
''' + source[end:]
    source = replace_once(source,
                          'FermatBatchContext batched(options.nr_dpus, options.batch_binary);',
                          '''FermatBatchContext batched(options.nr_dpus, options.batch_binary,
                               options.launch_capacity);''')
    source = replace_once(source, 'seq_qps,batch_qps,seq_kernel_qps,batch_kernel_qps\\n',
                          'seq_qps,batch_qps,seq_kernel_qps,batch_kernel_qps,launch_capacity,launch_count,config_ms\\n')

    # Retain rich input/IRAM diagnostics and adjust only global/local query mapping.
    loop_start = source.index('    for (uint32_t batch_size : options.batch_sizes) {')
    timing_start = source.index('        const Timing sequential_timing =', loop_start)
    diagnose_start = source.index('        if (!verified) {', loop_start)
    diagnose = source[diagnose_start:timing_start]
    diagnose = diagnose.replace('batched.ReportMismatches(result, active_expected);',
                                'batched.ReportMismatches(result, expected, query_offset);')
    diagnose = diagnose.replace('batched.DiagnoseRow(mismatch_dpu, mismatch_query, mismatch_block,',
                                'batched.DiagnoseRow(mismatch_dpu, mismatch_query - query_offset, mismatch_block,')
    diagnose = diagnose.replace('std::to_string(batch_size)', 'std::to_string(logical_batch)')
    diagnose = diagnose.replace('std::to_string(mismatch_query) + ", block=" +',
                                'std::to_string(mismatch_query) + ", local_query=" +\n              std::to_string(mismatch_query - query_offset) + ", block=" +')
    source = source[:loop_start] + '''    const auto verify_result = [&](const std::vector<uint32_t>& result,
                                   uint32_t query_offset, uint32_t query_count,
                                   uint32_t logical_batch) {
        size_t mismatch_index = 0;
        uint32_t got_value = 0;
        uint32_t expected_value = 0;
        const bool verified = batched.MatchesSequential(
            result, expected, query_offset, query_count, &mismatch_index,
            &got_value, &expected_value);
''' + diagnose + '''    };

    // One physical-launch warmup, checked outside measured stages. Forget its
    // configuration so the first measured logical batch includes setup cost.
    const uint32_t warmup_count = std::min(maximum_batch, options.launch_capacity);
    batched.ConfigureBatchSize(warmup_count);
    verify_result(batched.AnswerPacked(queries, 0, warmup_count),
                  0, warmup_count, warmup_count);
    batched.ResetConfiguration();

    for (uint32_t batch_size : options.batch_sizes) {
      for (int repetition = 1; repetition <= options.repetitions; ++repetition) {
        Timing batch_timing;
        double config_ms = 0.0;
        uint32_t launch_count = 0;
        for (uint32_t offset = 0; offset < batch_size;) {
          const uint32_t count = std::min(options.launch_capacity, batch_size - offset);
          config_ms += batched.ConfigureBatchSize(count);
          const auto& result = batched.AnswerPacked(queries, offset, count);
          batch_timing = batch_timing + batched.LastTiming();
          verify_result(result, offset, count, batch_size);
          ++launch_count;
          offset += count;
        }
        batch_timing.total_ms += config_ms;
        const bool verified = true;  // Every physical launch was checked.

''' + source[timing_start:]
    source = replace_once(source, '''                << ',' << seq_kernel_qps << ',' << batch_kernel_qps
                << '\\n';''', '''                << ',' << seq_kernel_qps << ',' << batch_kernel_qps
                << ',' << options.launch_capacity << ',' << launch_count
                << ',' << config_ms << '\\n';''')
    source = replace_once(source, '''                  << " batch_qps=" << batch_qps
                  << " verified=yes\\n";''', '''                  << " batch_qps=" << batch_qps
                  << " launches=" << launch_count << " config_ms=" << config_ms
                  << " verified=yes\\n";''')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_sweep128_20260927')
    parser.add_argument('--build-dir', type=pathlib.Path, default=ROOT / 'build')
    args = parser.parse_args()
    if args.output_dir.is_symlink():
        parser.error('--output-dir must not be a symbolic link')
    output_dir = args.output_dir.resolve()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
    if artifact_root not in output_dir.parents:
        parser.error('output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
    build_dir = args.build_dir.resolve()
    source = ROOT / 'src/emvp/apps/pim_batch_benchmark.cpp'
    build_target = build_dir / 'emvp/CMakeFiles/pim_batch_bench.dir'
    flags_path = build_target / 'flags.make'
    link_path = build_target / 'link.txt'
    copied_source = output_dir / 'pim_batch_sweep_benchmark.cpp'
    object_path = output_dir / 'pim_batch_sweep_benchmark.o'
    executable = output_dir / 'pim_batch_sweep_bench'
    manifest_path = output_dir / 'batch_sweep_host_build.json'
    patch_path = output_dir / 'batch_sweep_host_source.patch'
    protected = [source, flags_path, link_path,
                 build_dir / 'emvp/libemvp_core.a', build_dir / 'emvp/pim_batch_bench']
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.c'))
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.h'))
    protected.extend(build_dir.glob('dpu*.bin'))
    protected.extend((ROOT / 'benchmarks/results/diagnostics/pim_batch').rglob('*.bin'))
    protected.extend((ROOT / 'src/emvp/pim').glob('BATCH*.md'))
    protected.extend((ROOT / 'script/diagnostics/pim').glob('*.py'))
    protected.extend((ROOT / 'script').glob('*batch*.sh'))
    protected.extend((ROOT / 'src/emvp').glob('CMakeLists.txt'))
    generated = [copied_source, object_path, executable, manifest_path, patch_path]
    for path in generated:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite generated target: {path}')
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_dir / 'protected_before.json'
    if snapshot_path.is_symlink():
        parser.error('protected_before.json must not be a symbolic link')
    if snapshot_path.exists():
        if not snapshot_path.is_file() or snapshot_path.stat().st_nlink != 1:
            parser.error('protected_before.json must be a regular, unlinked file')
        try:
            snapshot = json.loads(snapshot_path.read_text())
        except (OSError, ValueError) as error:
            parser.error(f'invalid protected_before.json: {error}')
        if not isinstance(snapshot, dict) or not snapshot or any(
                not isinstance(path, str) or not isinstance(digest, str) or
                len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                for path, digest in snapshot.items()):
            parser.error('protected_before.json must map file paths to SHA-256 hashes')
        for name, expected in snapshot.items():
            path = ROOT / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                parser.error(f'protected input differs from supplied snapshot: {name}')
            protected.append(path)
        snapshot_created = False
    else:
        snapshot = {}
        for path, digest in fingerprint(protected).items():
            try:
                name = str(pathlib.Path(path).relative_to(ROOT))
            except ValueError:
                name = path
            snapshot[name] = digest
        # Exclusive creation refuses a file appearing after the initial check.
        with snapshot_path.open('x') as stream:
            stream.write(json.dumps(dict(sorted(snapshot.items())), indent=2) + '\n')
        snapshot_created = True
    snapshot_hash = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    before = fingerprint(protected)
    original_source = source.read_text()
    modified_source = sweep_source(original_source)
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
        checks = []
        for arguments, expected_status in [
            (['--help'], 0),
            (['--batch-sizes', '129', '--launch-capacity', '64', '--batch-binary', 'unused'], 1),
            (['--batch-sizes', '0', '--launch-capacity', '64', '--batch-binary', 'unused'], 1),
            (['--launch-capacity', '128', '--batch-binary', 'unused'], 1),
            (['--batch-binary', 'unused'], 1),
            (['--launch-capacity', '64'], 1),
            (['--order', 'random', '--launch-capacity', '64', '--batch-binary', 'unused'], 1),
        ]:
            check = subprocess.run([str(executable), *arguments], capture_output=True, text=True)
            checks.append({'arguments': arguments, 'returncode': check.returncode,
                           'stdout': check.stdout, 'stderr': check.stderr})
            if check.returncode != expected_status:
                raise RuntimeError(f'CLI check failed: {checks[-1]}')
            if expected_status != 0 and 'Generating matrix' in check.stderr:
                raise RuntimeError('invalid CLI options reached matrix generation')
        manifest = {
            'original_source': str(source), 'source_sha256': before[str(source)],
            'logical_batch_limit': 128, 'physical_launch_capacities': [16, 64],
            'requires_explicit_batch_binary': True,
            'source_patch': source_patch, 'commands': commands,
            'link_working_directory': str(build_dir / 'emvp'),
            'preserved_inputs': before,
            'protected_snapshot': {
                'filename': snapshot_path.name, 'file_count': len(snapshot),
                'created': snapshot_created, 'sha256': snapshot_hash,
            },
            'generated_sha256': fingerprint([copied_source, executable, patch_path]),
            'cli_checks': checks,
            'timing_contract': [
                'For each repetition, single-query prefixes are measured once from query 0 to maximum logical size.',
                'Logical batch stages sum actual physical launches with no temporary query or result subset copies.',
                'Necessary physical-size configuration is cached, timed, and included in logical total_ms.',
                'One validated physical-launch warmup precedes measurement; cached size is then reset.',
                'Per-launch validation and failure diagnostics use global query offsets and local MRAM query indices.',
                'Physical capacity alone controls MRAM bounds, query/result buffers, and per-DPU result stride.',
                'Matrix loading, validation, and caller result copies are outside reported timed stages.',
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    finally:
        if (snapshot_path.is_symlink() or not snapshot_path.is_file() or
                snapshot_path.stat().st_nlink != 1 or
                hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != snapshot_hash):
            raise RuntimeError('protected_before.json changed during the build')
        after = fingerprint(protected)
        if before != after:
            changed = sorted(path for path in before.keys() | after.keys()
                             if before.get(path) != after.get(path))
            raise RuntimeError(f'working inputs changed during build: {changed}')
    print(f'Built isolated host: {executable}')
    print(f'Preserved {len(before)} working source/build files (SHA-256 verified).')
    print(f'Passed {len(checks)} help/invalid-option checks; no DPUs were allocated.')


if __name__ == '__main__':
    main()
