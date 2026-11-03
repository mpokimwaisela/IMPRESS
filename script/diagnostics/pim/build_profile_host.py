#!/usr/bin/env python3
"""Build a separate batch benchmark host with validated profiling CSV output.

Copies and instruments the existing benchmark source without editing it. The
working build is read only: compiler flags and libraries are reused directly,
without invoking CMake or Make. Build the profiling kernel/header first using
build_batch_profile.py. This script never allocates or launches DPUs.
"""

import argparse
import hashlib
import json
import pathlib
import shlex
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
STAGES = (
    'a_mram', 'b_mram', 'a_prescan', 'b_prescan', 'dot_four', 'dot_pair',
    'dot_single', 'output_write', 'work',
)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'expected exactly one source anchor: {old!r}')
    return source.replace(old, new, 1)


def instrument(source):
    source = replace_once(source, '#include "dpu/common.h"',
                          '#include "dpu/common.h"\n#include "batch_profile.h"')
    source = replace_once(source, '  std::string output;\n',
                          '  std::string output;\n  std::string profile_output;\n')
    source = replace_once(source, '      << "  --out PATH\\n";',
                          '      << "  --out PATH\\n"\n'
                          '      << "  --profile-out PATH   Validated diagnostic stage cycles\\n";')
    source = replace_once(source, '    } else if (arg == "--out") {',
                          '    } else if (arg == "--profile-out") {\n'
                          '      options.profile_output = require_value();\n'
                          '      if (options.profile_output.empty())\n'
                          '        throw std::invalid_argument("profile-out must not be empty");\n'
                          '    } else if (arg == "--out") {')
    source = replace_once(source, '  uint32_t NumDpus() const { return nr_dpus_; }',
                          r'''  void DumpProfile(std::ostream& output, int repetition) {
    // This method is called only after strict result validation, outside every
    // measured interval, and never for warmup launches.
    static_assert(sizeof(batch_profile_t) == 88, "unexpected profiling ABI");
    static_assert(BATCH_PROFILE_STAGE_COUNT == 9, "unexpected profiling stages");
    struct dpu_symbol_t symbol{};
    DPU_ASSERT(dpu_get_symbol(program_, "BATCH_PROFILE", &symbol));
    if (symbol.size != sizeof(batch_profile_t))
      throw std::runtime_error("BATCH_PROFILE symbol has incompatible size");
    std::vector<batch_profile_t> records(nr_dpus_);
    uint32_t index = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, index) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, &records[index]));
    }
    DPU_ASSERT(dpu_push_xfer(dpu_set_, DPU_XFER_FROM_DPU, "BATCH_PROFILE", 0,
                             sizeof(batch_profile_t), DPU_XFER_DEFAULT));
    // Check all metadata before writing any record for this launch.
    for (const auto& record : records) {
      if (record.abi_version != BATCH_PROFILE_ABI_VERSION ||
          record.mode > BATCH_PROFILE_MODE_COARSE || record.tasklet_id >= 24 ||
          record.clocks_per_sec == 0)
        throw std::runtime_error("invalid BATCH_PROFILE metadata");
      // Stage accumulators are uint32 physical cycles. Host launch time is a
      // conservative upper bound on any selected tasklet's measured interval.
      const double cycle_wrap_ms =
          (double(uint64_t{1} << 32) * 1000.0) / record.clocks_per_sec;
      if (timing_.kernel_ms >= cycle_wrap_ms)
        throw std::runtime_error(
            "profiling launch exceeds the uint32 cycle accumulator window; "
            "use a smaller shape or more DPUs");
    }
    DPU_FOREACH(dpu_set_, dpu, index) {
      const auto& record = records[index];
      auto* unit = dpu_from_set(dpu);
      output << batch_size_ << ',' << repetition << ',' << nr_dpus_ << ','
             << index << ',' << dpu_get_rank_id(dpu_get_rank(unit)) << ','
             << unsigned(dpu_get_slice_id(unit)) << ','
             << unsigned(dpu_get_member_id(unit)) << ','
             << record.abi_version << ',' << record.mode << ','
             << record.tasklet_id << ',' << record.clocks_per_sec << ','
             << m_rows_ << ',' << blocks_ << ',' << block_cols_ << ',' << 1;
      for (uint32_t stage = 0; stage < BATCH_PROFILE_STAGE_COUNT; ++stage)
        output << ',' << record.cycles[stage] << ',' << record.calls[stage];
      output << '\n';
    }
    output.flush();
    if (!output) throw std::runtime_error("cannot write profiling CSV");
  }

  uint32_t NumDpus() const { return nr_dpus_; }''')
    columns = [
        'batch_size', 'repetition', 'nr_dpus', 'logical_dpu', 'physical_rank',
        'physical_slice', 'physical_member', 'abi_version', 'mode', 'tasklet_id',
        'clocks_per_sec', 'rows', 'blocks', 'block_cols', 'verified',
    ]
    for stage in STAGES:
        columns.extend((f'{stage}_cycles', f'{stage}_calls'))
    profile_setup = '''    std::ofstream profile_file;
    if (!options.profile_output.empty()) {
      if (!options.output.empty() &&
          std::filesystem::absolute(options.profile_output).lexically_normal() ==
          std::filesystem::absolute(options.output).lexically_normal())
        throw std::invalid_argument("--profile-out and --out must use different paths");
      profile_file.open(options.profile_output);
      if (!profile_file)
        throw std::runtime_error("cannot open profile output: " + options.profile_output);
      profile_file << "''' + ','.join(columns) + '''\\n";
    }

'''
    source = replace_once(source, '    std::ofstream output_file;\n',
                          profile_setup + '    std::ofstream output_file;\n')
    source = replace_once(source, '        const Timing sequential_timing =\n',
                          '        if (profile_file.is_open())\n'
                          '          batched.DumpProfile(profile_file, repetition);\n\n'
                          '        const Timing sequential_timing =\n')
    return source


def fingerprint(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.is_file()}


def build_flags(path):
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith(('CXX_DEFINES =', 'CXX_INCLUDES =', 'CXX_FLAGS =')):
            name, value = line.split('=', 1)
            result[name.strip()] = shlex.split(value)
    if set(result) != {'CXX_DEFINES', 'CXX_INCLUDES', 'CXX_FLAGS'}:
        raise RuntimeError(f'missing compiler flags in {path}')
    return result['CXX_DEFINES'] + result['CXX_INCLUDES'] + result['CXX_FLAGS']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_profile_20260927')
    parser.add_argument('--build-dir', type=pathlib.Path, default=ROOT / 'build')
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    build_dir = args.build_dir.resolve()
    source = ROOT / 'src/emvp/apps/pim_batch_benchmark.cpp'
    build_target = build_dir / 'emvp/CMakeFiles/pim_batch_bench.dir'
    flags_path = build_target / 'flags.make'
    link_path = build_target / 'link.txt'
    for forbidden in (ROOT / 'src', ROOT / 'script', build_dir):
        if output_dir == forbidden or forbidden in output_dir.parents:
            parser.error(f'output-dir must be isolated from {forbidden}')
    output_dir.mkdir(parents=True, exist_ok=True)
    header = output_dir / 'batch_profile.h'
    if not header.is_file():
        parser.error(f'profiling kernel header must exist first: {header}')
    copied_source = output_dir / 'pim_batch_profile_benchmark.cpp'
    object_path = output_dir / 'pim_batch_profile_benchmark.o'
    executable = output_dir / 'pim_batch_profile_bench'
    protected = [source, flags_path, link_path, build_dir / 'emvp/libemvp_core.a',
                 build_dir / 'emvp/pim_batch_bench']
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.c'))
    protected.extend((ROOT / 'src/emvp/pim/dpu').glob('*.h'))
    protected.extend(build_dir.glob('dpu*.bin'))
    before = fingerprint(protected)
    generated = [copied_source, object_path, executable,
                 output_dir / 'profile_host_build.json']
    protected_resolved = {path.resolve() for path in protected}
    for path in generated:
        if (path.is_symlink() or path.resolve() in protected_resolved or
                (path.exists() and
                 (not path.is_file() or path.stat().st_nlink > 1))):
            parser.error(f'refusing unsafe generated path: {path}')
    commands = []
    try:
        copied_source.write_text(instrument(source.read_text()))
        link_command = shlex.split(link_path.read_text())
        compile_command = [link_command[0], *build_flags(flags_path), '-I',
                           str(output_dir), '-c', str(copied_source), '-o',
                           str(object_path)]
        commands.append(compile_command)
        subprocess.run(compile_command, check=True)
        old_object = 'CMakeFiles/pim_batch_bench.dir/apps/pim_batch_benchmark.cpp.o'
        if link_command.count(old_object) != 1 or link_command.count('-o') != 1:
            raise RuntimeError('unexpected benchmark link command')
        link_command[link_command.index(old_object)] = str(object_path)
        link_command[link_command.index('-o') + 1] = str(executable)
        commands.append(link_command)
        # Only the destination object/executable differ from the working link.
        subprocess.run(link_command, cwd=build_dir / 'emvp', check=True)
        manifest = {
            'original_source': str(source), 'source_sha256': before[str(source)],
            'commands': commands, 'preserved_inputs': before,
            'generated_sha256': fingerprint([header, copied_source, executable]),
        }
        (output_dir / 'profile_host_build.json').write_text(
            json.dumps(manifest, indent=2) + '\n')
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
