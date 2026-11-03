#!/usr/bin/env python3
"""Build isolated fused-eight kernels with batch capacities of 16 and 64.

The arithmetic tile stays eight queries. Only the accepted runtime batch bound
changes. Generated files must be in a fresh subdirectory of benchmarks/results/diagnostics/pim_batch;
existing generated targets, working kernels, and validated experiments are never
overwritten. This command compiles and audits kernels without loading any DPU.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from build_batch_profile import ROOT, SOURCE, helper_assembly, loaded_sections, sha256
from build_batch_eight import CANDIDATE_FLAGS, candidate
from build_batch_2x2 import helper_stats, stack_metadata_bytes

VALIDATED_DIR = ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_eight_20260927'
VALIDATED_SOURCE_SHA256 = '20cbdbd28ad5ef6af16ffce91c05d281038d3277d022d3a67ab28d7f2605c955'
VALIDATED_BINARY_SHA256 = 'ff850ebfaec4b6a9c95247d8d106ed621086df365d294694f4d31727520e1a0f'
HELPERS = ('dot_eight_fast', 'dot_four_fast', 'dot_pair_fast', 'dot_single')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_batch64_20260927')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
    if args.output_dir.is_symlink():
        parser.error('--output-dir must not be a symbolic link')
    output = args.output_dir.resolve()
    if output == artifact_root or not output.is_relative_to(artifact_root):
        parser.error('--output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
    targets = [output / 'batch64_kernel_build.json']
    targets += [output / f'batch_eight_cap{cap}.{suffix}'
                for cap in (16, 64) for suffix in ('c', 's', 'bin', 'dis')]
    for path in targets:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite existing generated path: {path}')
    validated_source = VALIDATED_DIR / 'batch_eight_fused.c'
    validated_binary = VALIDATED_DIR / 'batch_eight_fused.bin'
    protected = (SOURCE, validated_source, validated_binary)
    before = {str(path): sha256(path) for path in protected}
    if before[str(validated_source)] != VALIDATED_SOURCE_SHA256:
        raise RuntimeError('validated fused-eight source hash changed')
    if before[str(validated_binary)] != VALIDATED_BINARY_SHA256:
        raise RuntimeError('validated fused-eight binary hash changed')
    generated_source = candidate(SOURCE.read_text(), True)
    if generated_source != validated_source.read_text():
        raise RuntimeError('regenerated fused-eight source differs from validated source')
    # MAX_BATCH_SIZE is used only for its fallback definition and runtime guard.
    if generated_source.count('MAX_BATCH_SIZE') != 3:
        raise RuntimeError('MAX_BATCH_SIZE usage changed; audit required')
    if 'batch_size > MAX_BATCH_SIZE' not in generated_source:
        raise RuntimeError('expected runtime capacity guard missing')
    output.mkdir(parents=True, exist_ok=True)
    records = {
        'description': 'fused-eight arithmetic with runtime batch capacities 16 and 64',
        'source': str(SOURCE.relative_to(ROOT)),
        'validated_source': str(validated_source.relative_to(ROOT)),
        'validated_binary': str(validated_binary.relative_to(ROOT)),
        'protected_sha256_before': before,
        'query_tile': 8,
        'max_batch_size_only_changes_runtime_guard': True,
        'builds': {},
    }
    built = {}
    for capacity in (16, 64):
        stem = f'batch_eight_cap{capacity}'
        source_path, asm_path, bin_path, dis_path = [output / f'{stem}.{suffix}'
                                                   for suffix in ('c', 's', 'bin', 'dis')]
        source_path.write_text(generated_source)
        flags = [f'-DMAX_BATCH_SIZE={capacity}' if flag.startswith('-DMAX_BATCH_SIZE=')
                 else flag for flag in CANDIDATE_FLAGS]
        command = [args.compiler, *flags, '-I', str(SOURCE.parent)]
        asm_command = [*command, '-S', str(source_path), '-o', str(asm_path)]
        bin_command = [*command, str(source_path), '-o', str(bin_path)]
        subprocess.run(asm_command, check=True)
        subprocess.run(bin_command, check=True)
        with dis_path.open('w') as handle:
            subprocess.run([args.objdump, '-d', str(bin_path)], stdout=handle, check=True)
        assembly = asm_path.read_text()
        sections = loaded_sections(bin_path)
        multiply_lines = [line.strip() for line in assembly.splitlines()
                          if re.search(r'\bmul_(?:ul|uh)_(?:ul|uh)\b', line)]
        if any(re.search(r'\br4\b', line) for line in multiply_lines):
            raise RuntimeError(f'capacity {capacity}: multiply uses excluded r4')
        wram_sections = {name: {'address': value[0][2], 'bytes': value[1]}
                         for name, value in sections.items() if name.startswith('.data')}
        wram_end = max(value['address'] + value['bytes'] for value in wram_sections.values())
        if wram_end > 65536:
            raise RuntimeError('WRAM capacity exceeded')
        analysis = {name: helper_stats(assembly, name) for name in HELPERS}
        main_stack = stack_metadata_bytes(assembly, 'main')
        max_helper_stack = max(value['stack_bytes'] for value in analysis.values())
        records['builds'][str(capacity)] = {
            'binary': bin_path.name, 'sha256': sha256(bin_path),
            'generated_source_sha256': sha256(source_path), 'flags': flags,
            'assembly_command': asm_command, 'binary_command': bin_command,
            'text_bytes': len(sections['.text'][2]),
            'multiply_instructions': len(multiply_lines), 'multiply_r4_excluded': True,
            'loaded_section_bytes': {name: value[1] for name, value in sections.items()},
            'wram_sections': wram_sections, 'wram_end_bytes': wram_end,
            'wram_spare_bytes': 65536 - wram_end, 'scratch_bytes': 39936,
            'main_stack_bytes': main_stack,
            'max_dot_helper_stack_bytes': max_helper_stack,
            'main_plus_max_dot_helper_stack_bytes': main_stack + max_helper_stack,
            'helper_analysis': analysis,
        }
        built[capacity] = (assembly, sections)
        print(f'capacity {capacity}: {bin_path}; WRAM {wram_end}/65536 bytes', flush=True)
    control_asm, control_sections = built[16]
    large_asm, large_sections = built[64]
    if control_sections != loaded_sections(validated_binary):
        raise RuntimeError('capacity-16 loaded ELF sections differ from validated binary')
    if set(control_sections) != set(large_sections):
        raise RuntimeError('capacity-64 loaded ELF section names differ')
    for name in control_sections:
        if name != '.text' and control_sections[name] != large_sections[name]:
            raise RuntimeError(f'capacity-64 changed non-text loaded section: {name}')
    identical_helpers = {name: helper_assembly(control_asm, name) ==
                         helper_assembly(large_asm, name) for name in HELPERS}
    if not all(identical_helpers.values()):
        raise RuntimeError('capacity-64 changed arithmetic helper assembly')
    control_main = helper_assembly(control_asm, 'main').splitlines()
    large_main = helper_assembly(large_asm, 'main').splitlines()
    if len(control_main) != len(large_main):
        raise RuntimeError('capacity-64 changed main instruction count')
    assembly_diff = [{'line': index, 'cap16': old, 'cap64': new}
                     for index, (old, new) in enumerate(zip(control_main, large_main))
                     if old != new]
    if len(assembly_diff) != 1 or not re.fullmatch(
            r'jgtu r[0-9]+, 15, \.LBBN_[0-9]+', assembly_diff[0]['cap16']):
        raise RuntimeError(f'unexpected main assembly changes: {assembly_diff}')
    if assembly_diff[0]['cap16'].replace(', 15,', ', 63,') != assembly_diff[0]['cap64']:
        raise RuntimeError('main change is not solely the capacity guard')
    text16, text64 = control_sections['.text'][2], large_sections['.text'][2]
    if len(text16) != len(text64):
        raise RuntimeError('text section sizes differ')
    changed_words = [offset for offset in range(0, len(text16), 8)
                     if text16[offset:offset + 8] != text64[offset:offset + 8]]
    if len(changed_words) != 1:
        raise RuntimeError(f'expected one instruction word difference: {changed_words}')
    after = {str(path): sha256(path) for path in protected}
    if before != after:
        raise RuntimeError('protected source or binary changed during build')
    records.update({
        'cap16_loaded_sections_identical_to_validated': True,
        'cap64_nontext_loaded_sections_identical': True,
        'cap64_hot_helper_assembly_identical': identical_helpers,
        'main_assembly_diff': assembly_diff,
        'text_instruction_word_differences': len(changed_words),
        'text_changed_word_offsets': changed_words,
        'text_changed_bytes': sum(a != b for a, b in zip(text16, text64)),
        'protected_sha256_after': after,
        'protected_sources_and_binaries_unchanged': True,
        'mram_contract': 'Host must bound A + capacity * (B + C) by the existing '
                         '62 MiB soft limit; uint32 offsets then remain within MRAM. '
                         'The runtime batch size determines B/C placement, and fixed '
                         'eight-query WRAM scratch is reused across all query tiles.',
    })
    manifest = output / 'batch64_kernel_build.json'
    manifest.write_text(json.dumps(records, indent=2) + '\n')
    print(f'validated control identical; capacity-64 changes one instruction; {manifest}')


if __name__ == '__main__':
    main()
