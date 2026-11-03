#!/usr/bin/env python3
"""Build isolated eight-query Fermat experiments and an exact working QPS control.

Only generated files in a subdirectory of benchmarks/results/diagnostics/pim_batch are written.
No DPU is loaded and no working source, binary, or build rule is changed.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from build_batch_profile import FLAGS, ROOT, SOURCE, loaded_sections, replace_once, sha256
from build_batch_2x2 import function_body, helper_stats, stack_metadata_bytes

CANDIDATE_FLAGS = ['-DNR_TASKLETS=12', '-DBL=8', '-DMAX_BATCH_SIZE=16',
                   '-DBATCH_PACKETS_PER_TILE=16', '-O2']

GROUP_DISPATCH = r'''                    uint32_t q = 0;
                    while (q < query_count) {
                        uint32_t *out = acc32 + q * rows_per_tile_max + r;
                        if (q + 3u < query_count &&
                            !(a_high | b_high[q] | b_high[q + 1u] |
                              b_high[q + 2u] | b_high[q + 3u])) {
                            uint32_t sums[4];
                            dot_four_fast(cache_A, cache_B + q * elems_per_cache,
                                          chunk_elems, sums);
                            for (uint32_t j = 0; j < 4u; ++j) {
                                uint32_t *group_out = acc32 +
                                    (q + j) * rows_per_tile_max + r;
                                *group_out = fermat_add(*group_out, sums[j]);
                            }
                            q += 4u;
                        } else if (q + 1u < query_count &&
                                   !(a_high | b_high[q] | b_high[q + 1u])) {
                            const uint64_t sums = dot_pair_fast(cache_A,
                                cache_B + q * elems_per_cache, chunk_elems);
                            *out = fermat_add(*out, (uint32_t)sums);
                            out += rows_per_tile_max;
                            *out = fermat_add(*out, (uint32_t)(sums >> 32));
                            q += 2u;
                        } else {
                            const uint32_t value = dot_single(cache_A,
                                cache_B + q * elems_per_cache, chunk_elems,
                                a_high | b_high[q]);
                            *out = fermat_add(*out, value);
                            ++q;
                        }
                    }'''
FUSED_DISPATCH = r'''                    if (query_count == 8u &&
                        !(a_high | b_high[0] | b_high[1] | b_high[2] | b_high[3] |
                          b_high[4] | b_high[5] | b_high[6] | b_high[7])) {
                        uint32_t sums[8];
                        dot_eight_fast(cache_A, cache_B, chunk_elems, sums);
                        for (uint32_t q = 0; q < 8u; ++q) {
                            uint32_t *out = acc32 + q * rows_per_tile_max + r;
                            *out = fermat_add(*out, sums[q]);
                        }
                    } else {
GROUP_DISPATCH
                    }'''


def eight_helper(source):
    start = source.index('static __attribute__((noinline)) void dot_four_fast(')
    end = source.index('/* Fuse the two-query remainder as well;', start)
    helper = source[start:end]
    helper = replace_once(helper, 'dot_four_fast(', 'dot_eight_fast(')
    helper = replace_once(helper, 'uint32_t result[4]', 'uint32_t result[8]')
    helper = replace_once(helper, '    int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;',
                          '    int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;\n'
                          '    int32_t l4 = 0, l5 = 0, l6 = 0, l7 = 0;')
    helper = replace_once(helper, '    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;',
                          '    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;\n'
                          '    uint32_t m4 = 0, m5 = 0, m6 = 0, m7 = 0;')
    anchor = '    MAC_FAST(l3, m3, av, b[3 * CACHE_ELEMS + (i)]);                      \\\n'
    extra = ''.join(f'    MAC_FAST(l{q}, m{q}, av, b[{q} * CACHE_ELEMS + (i)]);                      \\\n'
                    for q in range(4, 8))
    helper = replace_once(helper, anchor, anchor + extra)
    anchor = '    result[3] = fermat_reduce_signed(l3, m3);\n'
    helper = replace_once(helper, anchor, anchor + ''.join(
        f'    result[{q}] = fermat_reduce_signed(l{q}, m{q});\n' for q in range(4, 8)))
    return helper


def candidate(source, fused):
    if fused:
        source = replace_once(source, 'static __attribute__((noinline)) void dot_four_fast(',
                              eight_helper(source) +
                              'static __attribute__((noinline)) void dot_four_fast(')
    source = replace_once(source, '#define BATCH_QUERY_TILE 4u', '#define BATCH_QUERY_TILE 8u')
    source = replace_once(source, '#define BL 9', '#define BL 8')
    source = replace_once(source, '#define BATCH_PACKETS_PER_TILE 32u', '#define BATCH_PACKETS_PER_TILE 16u')
    source = replace_once(source, '''/* Default scratch: A=512 + B=2048 + C=1024 bytes per tasklet, or 42 KiB
 * for 12 tasklets. The linker enforces WRAM capacity for other tuning values. */''',
                          '''/* Experimental scratch: A=256 + B=2048 + C=1024 bytes per tasklet,
 * or 39 KiB for 12 tasklets. Output tiles hold up to 32 rows. */''')
    start_anchor = '                    if (query_count == 4u &&'
    end_anchor = '\n                }\n            }\n\n            for (uint32_t q = 0u; q < query_count; ++q)'
    if source.count(start_anchor) != 1 or source.count(end_anchor) != 1:
        raise ValueError('canonical dispatch boundaries changed')
    start, end = source.index(start_anchor), source.index(end_anchor)
    dispatch = GROUP_DISPATCH
    if fused:
        dispatch = FUSED_DISPATCH.replace('GROUP_DISPATCH', '\n'.join(
            '    ' + line for line in GROUP_DISPATCH.splitlines()))
    source = replace_once(source, source[start:end], dispatch)
    mode = 'fused eight-query arithmetic' if fused else 'two four-query arithmetic groups'
    return f'/* GENERATED EXPERIMENT: eight-query cache, {mode}. */\n' + source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_eight_20260927')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    parser.add_argument('--reference-binary', type=pathlib.Path,
                        default=ROOT / 'build/dpu_gemv_fermat_batch_qps.bin')
    args = parser.parse_args()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
    if args.output_dir.is_symlink():
        parser.error('--output-dir must not be a symbolic link')
    output = args.output_dir.resolve()
    if output == artifact_root or not output.is_relative_to(artifact_root):
        parser.error('--output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
    generated = [output / 'batch_eight_build.json']
    generated += [output / f'batch_eight_{mode}.{suffix}'
                  for mode in ('none', 'fused', 'grouped') for suffix in ('c', 's', 'bin', 'dis')]
    protected = {SOURCE.resolve(), args.reference_binary.resolve()}
    for path in generated:
        if (path.is_symlink() or path.resolve() in protected or
                (path.exists() and (not path.is_file() or path.stat().st_nlink > 1))):
            parser.error(f'refusing unsafe generated path: {path}')
    output.mkdir(parents=True, exist_ok=True)
    source_hash, reference_hash = sha256(SOURCE), sha256(args.reference_binary)
    original = SOURCE.read_text()
    records = {'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': source_hash,
               'reference_sha256': reference_hash,
               'description': 'eight-query cache with actual-count scalar tails and exact guarded fallback',
               'builds': {}}
    for mode, source in [('none', original), ('fused', candidate(original, True)),
                         ('grouped', candidate(original, False))]:
        stem = f'batch_eight_{mode}'
        source_path, asm_path, bin_path, dis_path = [output / f'{stem}.{suffix}'
                                                   for suffix in ('c', 's', 'bin', 'dis')]
        flags = FLAGS if mode == 'none' else CANDIDATE_FLAGS
        source_path.write_text(source)
        command = [args.compiler, *flags, '-I', str(SOURCE.parent)]
        subprocess.run([*command, '-S', str(source_path), '-o', str(asm_path)], check=True)
        subprocess.run([*command, str(source_path), '-o', str(bin_path)], check=True)
        assembly = asm_path.read_text()
        multiply_lines = [line.strip() for line in assembly.splitlines()
                          if re.search(r'\bmul_(?:ul|uh)_(?:ul|uh)\b', line)]
        if any(re.search(r'\br4\b', line) for line in multiply_lines):
            raise RuntimeError(f'{mode}: multiply uses excluded r4')
        sections = loaded_sections(bin_path)
        if mode == 'none' and sections != loaded_sections(args.reference_binary):
            raise RuntimeError('NONE control loaded ELF sections differ from working binary')
        with dis_path.open('w') as handle:
            subprocess.run([args.objdump, '-d', str(bin_path)], stdout=handle, check=True)
        helpers = ['dot_four_fast', 'dot_pair_fast', 'dot_single']
        if mode == 'fused':
            helpers.insert(0, 'dot_eight_fast')
        helper_analysis = {name: helper_stats(assembly, name) for name in helpers}
        wram_sections = {name: {'address': value[0][2], 'bytes': value[1]}
                         for name, value in sections.items() if name.startswith('.data')}
        wram_end = max(value['address'] + value['bytes'] for value in wram_sections.values())
        if wram_end > 65536:
            raise RuntimeError(f'{mode}: WRAM extends beyond 64 KiB')
        main_stack = stack_metadata_bytes(assembly, 'main')
        max_helper_stack = max(value['stack_bytes'] for value in helper_analysis.values())
        records['builds'][mode] = {'binary': bin_path.name, 'sha256': sha256(bin_path),
            'generated_source_sha256': sha256(source_path), 'flags': flags,
            'text_bytes': len(sections['.text'][2]), 'multiply_instructions': len(multiply_lines),
            'multiply_r4_excluded': True,
            'loaded_section_bytes': {name: value[1] for name, value in sections.items()},
            'wram_sections': wram_sections, 'wram_end_bytes': wram_end,
            'wram_spare_bytes': 65536 - wram_end,
            'scratch_bytes': 43008 if mode == 'none' else 39936,
            'main_stack_bytes': main_stack, 'max_dot_helper_stack_bytes': max_helper_stack,
            'main_plus_max_dot_helper_stack_bytes': main_stack + max_helper_stack,
            'helper_analysis': helper_analysis}
        hot = helper_analysis['dot_eight_fast' if mode == 'fused' else 'dot_four_fast']
        print(f'{mode}: {bin_path}; hot loop {hot["main_loop"]["instructions"]} instructions, '
              f'{len(hot["main_loop"]["stack_accesses"])} stack accesses; '
              f'WRAM {wram_end}/65536 bytes', flush=True)
    if sha256(SOURCE) != source_hash or sha256(args.reference_binary) != reference_hash:
        raise RuntimeError('working source or binary changed during build')
    records['none_loaded_sections_identical'] = True
    records['working_source_and_binary_unchanged'] = True
    (output / 'batch_eight_build.json').write_text(json.dumps(records, indent=2) + '\n')
    print(output / 'batch_eight_build.json')


if __name__ == '__main__':
    main()
