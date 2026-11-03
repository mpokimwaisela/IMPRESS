#!/usr/bin/env python3
"""Build an isolated two-row/two-query Fermat kernel and exact QPS control.

Only generated artifacts below benchmarks/results/diagnostics/pim_batch are written. No DPU is
loaded; the canonical source, normal binaries and build rules remain untouched.
"""
import argparse
import ast
import json
import pathlib
import re
import subprocess
from collections import Counter

from build_batch_profile import FLAGS, ROOT, SOURCE, loaded_sections, replace_once, sha256

HELPER = r"""
/* Experimental tile: results are [row0/query0, row0/query1,
 * row1/query0, row1/query1]. Each column needs four WRAM operand loads.
 * The second matrix row and second query are one CACHE_ELEMS stride away. */
static __attribute__((noinline)) void dot_two_rows_two_queries_fast(
    const T *a, const T *b, uint32_t count, uint32_t result[4])
{
    int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
#define TWO_ROW_STEP(i) do {                                             \
    const uint32_t a0 = a[i], a1 = a[CACHE_ELEMS + (i)];                  \
    const uint32_t b0 = b[i], b1 = b[CACHE_ELEMS + (i)];                  \
    MAC_FAST(l0, m0, a0, b0);                                           \
    MAC_FAST(l1, m1, a0, b1);                                           \
    MAC_FAST(l2, m2, a1, b0);                                           \
    MAC_FAST(l3, m3, a1, b1);                                           \
} while (0)
    for (uint32_t groups = count >> 3; groups; --groups) {
        TWO_ROW_STEP(0); TWO_ROW_STEP(1); TWO_ROW_STEP(2); TWO_ROW_STEP(3);
        TWO_ROW_STEP(4); TWO_ROW_STEP(5); TWO_ROW_STEP(6); TWO_ROW_STEP(7);
        a += 8;
        b += 8;
    }
    for (uint32_t i = 0; i < (count & 7u); ++i) { TWO_ROW_STEP(i); }
#undef TWO_ROW_STEP
    result[0] = fermat_reduce_signed(l0, m0);
    result[1] = fermat_reduce_signed(l1, m1);
    result[2] = fermat_reduce_signed(l2, m2);
    result[3] = fermat_reduce_signed(l3, m3);
}

"""

PAIRED_ROWS = r"""                for (uint32_t r = 0u; r < valid_tile_rows; r += 2u)
                {
                    mram_read((__mram_ptr void const *)cur_row_addr, cache_A,
                              read_bytes);
                    cur_row_addr += row_stride;
                    const uint32_t a_high = pad_and_high(cache_A, chunk_elems, scan_elems);
                    if (r + 1u < valid_tile_rows) {
                        T *cache_A1 = cache_A + elems_per_cache;
                        mram_read((__mram_ptr void const *)cur_row_addr, cache_A1,
                                  read_bytes);
                        cur_row_addr += row_stride;
                        const uint32_t a1_high = pad_and_high(cache_A1, chunk_elems, scan_elems);
                        uint32_t q = 0;
                        while (q < query_count) {
                            if (q + 1u < query_count &&
                                !(a_high | a1_high | b_high[q] | b_high[q + 1u])) {
                                uint32_t sums[4];
                                dot_two_rows_two_queries_fast(cache_A,
                                    cache_B + q * elems_per_cache, chunk_elems, sums);
                                uint32_t *out0 = acc32 + q * rows_per_tile_max + r;
                                uint32_t *out1 = out0 + rows_per_tile_max;
                                out0[0] = fermat_add(out0[0], sums[0]);
                                out1[0] = fermat_add(out1[0], sums[1]);
                                out0[1] = fermat_add(out0[1], sums[2]);
                                out1[1] = fermat_add(out1[1], sums[3]);
                                q += 2u;
                            } else {
                                /* Preserve exact handling of canonical 65536;
                                 * each row retains the original pair fast path. */
                                const uint32_t pair = q + 1u < query_count;
                                for (uint32_t row = 0; row < 2u; ++row) {
                                    const T *a = cache_A + row * elems_per_cache;
                                    const uint32_t high = row ? a1_high : a_high;
                                    uint32_t *out = acc32 + q * rows_per_tile_max + r + row;
                                    if (pair && !(high | b_high[q] | b_high[q + 1u])) {
                                        const uint64_t sums = dot_pair_fast(a,
                                            cache_B + q * elems_per_cache, chunk_elems);
                                        *out = fermat_add(*out, (uint32_t)sums);
                                        out += rows_per_tile_max;
                                        *out = fermat_add(*out, (uint32_t)(sums >> 32));
                                    } else {
                                        const uint32_t value = dot_single(a,
                                            cache_B + q * elems_per_cache, chunk_elems,
                                            high | b_high[q]);
                                        *out = fermat_add(*out, value);
                                        if (pair) {
                                            const uint32_t value1 = dot_single(a,
                                                cache_B + (q + 1u) * elems_per_cache,
                                                chunk_elems, high | b_high[q + 1u]);
                                            out += rows_per_tile_max;
                                            *out = fermat_add(*out, value1);
                                        }
                                    }
                                }
                                q += pair ? 2u : 1u;
                            }
                        }
                    } else {
ODD_ROW_BODY
                    }
                }
"""


def candidate(source):
    source = replace_once(source, '/* Fuse the two-query remainder as well;',
                          HELPER + '/* Fuse the two-query remainder as well;')
    source = replace_once(source, '''/* Default scratch: A=512 + B=2048 + C=1024 bytes per tasklet, or 42 KiB
 * for 12 tasklets. The linker enforces WRAM capacity for other tuning values. */
static __dma_aligned T scratch_A[NR_TASKLETS][CACHE_ELEMS];''', '''/* Experimental scratch: A=1024 + B=2048 + C=1024 bytes per tasklet,
 * or 48 KiB for 12 tasklets. Two matrix rows are contiguous per tasklet. */
static __dma_aligned T scratch_A[NR_TASKLETS][2 * CACHE_ELEMS];''')
    source = replace_once(source,
        'check_scratch(scratch_A[tasklet_id], BLOCK_SIZE / sizeof(T), tasklet_id);',
        'check_scratch(scratch_A[tasklet_id], 2 * BLOCK_SIZE / sizeof(T), tasklet_id);')
    start_anchor = '                for (uint32_t r = 0u; r < valid_tile_rows; ++r)\n'
    end_anchor = '\n            }\n\n            for (uint32_t q = 0u; q < query_count; ++q)'
    if source.count(start_anchor) != 1 or source.count(end_anchor) != 1:
        raise ValueError('canonical row-loop boundaries changed')
    start = source.index(start_anchor)
    end = source.index(end_anchor, start)
    old = source[start:end]
    odd_start = old.index('                    if (query_count == 4u &&')
    odd_end = old.rfind('\n                }')
    odd_body = old[odd_start:odd_end]
    # Keep the original four-query fast path and guarded logic for the odd row.
    odd_body = '\n'.join('    ' + line for line in odd_body.splitlines())
    source = replace_once(source, old, PAIRED_ROWS.replace('ODD_ROW_BODY', odd_body).rstrip('\n'))
    return '/* GENERATED EXPERIMENT: 2 rows x 2 queries; canonical QPS file is unchanged. */\n' + source


def function_body(assembly, name):
    match = re.search(r'^' + re.escape(name) + r':.*?^\s*\.size\s+' +
                      re.escape(name) + r'\b[^\n]*', assembly, re.M | re.S)
    if not match:
        raise ValueError(f'missing function {name}')
    return match[0]


def instruction_lines(text):
    return [line.split('//', 1)[0].strip() for line in text.splitlines()
            if re.match(r'^\s+[a-z][a-z0-9_]*\s', line)]


def stack_metadata_bytes(assembly, name):
    match = re.search(r'\.section\s+\.stack_sizes,[^\n]*,\.text\.' +
                      re.escape(name) + r'\n\s*\.long[^\n]*\n\s*\.(byte|ascii)\s+([^\n]+)',
                      assembly)
    if not match:
        raise ValueError(f'missing stack metadata for {name}')
    if match[1] == 'byte':
        return int(match[2].strip())
    data = ast.literal_eval(match[2].strip()).encode('latin1')
    value, shift = 0, 0
    for byte in data:
        value |= (byte & 127) << shift
        if not byte & 128:
            return value
        shift += 7
    raise ValueError(f'unterminated stack-size ULEB128 for {name}')


def helper_stats(assembly, name):
    body = function_body(assembly, name)
    loops = []
    for match in re.finditer(r'^(\.LBB\d+_\d+):[^\n]*', body, re.M):
        label = match[1]
        branch = re.search(r'^\s+[a-z][^\n]*' + re.escape(label) + r'\b[^\n]*',
                           body[match.end():], re.M)
        if branch:
            loop = body[match.end():match.end() + branch.end()]
            instructions = instruction_lines(loop)
            ops = Counter(line.split()[0] for line in instructions)
            loops.append({'label': label, 'instructions': len(instructions),
                          'opcodes': dict(ops),
                          'stack_accesses': [line for line in instructions
                                             if re.search(r'\br22\b', line)]})
    hottest = max(loops, key=lambda value: value['opcodes'].get('mul_ul_ul', 0))
    stack = re.search(r'add r22, r22, (\d+)', body)
    return {'main_loop': hottest, 'stack_bytes': stack_metadata_bytes(assembly, name),
            'stack_pointer_adjustment_bytes': int(stack[1]) if stack else 0,
            'spill_reload_comments': [line.strip() for line in body.splitlines()
                                      if re.search(r'\b(?:Spill|Reload)\b', line)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    parser.add_argument('--reference-binary', type=pathlib.Path,
                        default=ROOT / 'build/dpu_gemv_fermat_batch_qps.bin')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
    if output == artifact_root or not output.is_relative_to(artifact_root):
        parser.error('--output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
    generated = [output / 'batch_2x2_build.json']
    generated += [output / f'{stem}.{suffix}'
                  for stem in ('batch_2x2_none', 'batch_2x2') for suffix in ('c', 's', 'bin', 'dis')]
    protected = {SOURCE.resolve(), args.reference_binary.resolve()}
    for path in generated:
        if (path.is_symlink() or path.resolve() in protected or
                (path.exists() and (not path.is_file() or path.stat().st_nlink > 1))):
            parser.error(f'refusing unsafe generated path: {path}')
    output.mkdir(parents=True, exist_ok=True)
    source_hash, reference_hash = sha256(SOURCE), sha256(args.reference_binary)
    original = SOURCE.read_text()
    records = {'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': source_hash,
               'reference_sha256': reference_hash, 'flags': FLAGS,
               'description': '2-row/2-query MAC with 4-query outer tile; original guarded and odd-row helpers',
               'builds': {}}
    for mode, source in [('none', original), ('candidate', candidate(original))]:
        stem = 'batch_2x2_none' if mode == 'none' else 'batch_2x2'
        source_path, asm_path, bin_path, dis_path = [output / f'{stem}.{suffix}'
                                                   for suffix in ('c', 's', 'bin', 'dis')]
        source_path.write_text(source)
        command = [args.compiler, *FLAGS, '-I', str(SOURCE.parent)]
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
        main_stack = re.search(r'add r22, r22, (\d+)', function_body(assembly, 'main'))
        helper = 'dot_four_fast' if mode == 'none' else 'dot_two_rows_two_queries_fast'
        records['builds'][mode] = {'binary': bin_path.name, 'sha256': sha256(bin_path),
            'generated_source_sha256': sha256(source_path), 'text_bytes': len(sections['.text'][2]),
            'multiply_instructions': len(multiply_lines), 'multiply_r4_excluded': True,
            'loaded_section_bytes': {name: value[1] for name, value in sections.items()},
            'main_stack_bytes': int(main_stack[1]) if main_stack else 0,
            'hot_helper': helper, 'hot_helper_analysis': helper_stats(assembly, helper)}
        print(f'{mode}: {bin_path}', flush=True)
    if sha256(SOURCE) != source_hash or sha256(args.reference_binary) != reference_hash:
        raise RuntimeError('working source or binary changed during build')
    records['none_loaded_sections_identical'] = True
    records['working_source_and_binary_unchanged'] = True
    (output / 'batch_2x2_build.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
