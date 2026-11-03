#!/usr/bin/env python3
"""Build a seven-register-substitution refinement of the banked load64 loop.

Only the first two fast-path products change temporary register placement.
No instruction is added, removed or reordered. All 24 registers must agree at
loop exit, and all 32 multiplies and 32 accumulator additions read opposite
register banks. No DPU is loaded and no previous artifact is overwritten.
"""
import argparse
import hashlib
import json
import pathlib
import random
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from build_single_load64_banked import (FLAGS, ROOT, bank_stats, decode_loop, execute,
                                        fast_loop_analysis, loaded_sections,
                                        stack_metadata_bytes, symbols)

PREVIOUS = ROOT / 'benchmarks/results/diagnostics/pim_single/load64_banked_20260927/kernel'
ASSEMBLY = PREVIOUS / 'single_load64_banked.s'
BINARY = PREVIOUS / 'single_load64_banked.bin'
MANIFEST = PREVIOUS / 'single_load64_banked_build.json'
SOURCE = PREVIOUS / 'single_load64_input.c'
PRODUCTION = ROOT / 'build/dpu_gemv_fermat.bin'
MASK = (1 << 32) - 1
EDITS = [
    ('mul_uh_uh r17, r7, r10', 'mul_uh_uh r14, r7, r10'),
    ('add r9, r17, r13', 'add r14, r14, r13'),
    ('mul_ul_ul r13, r6, r11', 'mul_ul_ul r18, r6, r11'),
    ('mul_uh_ul r18, r6, r11', 'mul_uh_ul r13, r6, r11'),
    ('add r6, r15, r13', 'add r6, r15, r18'),
    ('add r0, r0, r18', 'add r0, r0, r13'),
    ('add r7, r21, r9', 'add r7, r21, r14'),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate(assembly):
    label = fast_loop_analysis(assembly)['label']
    begin = re.search(r'^' + re.escape(label) + r':[^\n]*\n', assembly, re.M).end()
    backedge = re.search(r'^\s*add r5, r5, -1, nz, ' + re.escape(label) + r'[^\n]*\n',
                         assembly[begin:], re.M)
    if backedge is None:
        raise RuntimeError('expected fast-loop backedge missing')
    end = begin + backedge.end()
    original = assembly[begin:end]
    modified = original
    for old, new in EDITS:
        old, new = '\t' + old + '\n', '\t' + new + '\n'
        if modified.count(old) != 1:
            raise RuntimeError(f'expected unique hot-loop anchor: {old!r}')
        modified = modified.replace(old, new, 1)
    inverse = modified
    for old, new in reversed(EDITS):
        old, new = '\t' + old + '\n', '\t' + new + '\n'
        if inverse.count(new) != 1:
            raise RuntimeError(f'inverse edit is not unique: {new!r}')
        inverse = inverse.replace(new, old, 1)
    if inverse != original:
        raise RuntimeError('inverse register substitutions did not restore original loop')
    result = assembly[:begin] + modified + assembly[end:]
    if result[:begin] != assembly[:begin] or result[begin + len(modified):] != assembly[end:]:
        raise RuntimeError('assembly outside hot loop changed')
    return result


def simulate(before, after):
    old, new = decode_loop(before), decode_loop(after)
    rng = random.Random(20260928)
    cases = groups = full_dot_checks = 0

    def check(a, b, zero_accumulators):
        nonlocal cases, groups, full_dot_checks
        iterations = len(a) // 8
        initial = [rng.getrandbits(32) for _ in range(24)]
        initial[20], initial[19], initial[5] = 8192, 16384, iterations
        if zero_accumulators:
            initial[15] = initial[0] = initial[13] = 0
        memory = {8192 + i * 4: value for i, value in enumerate(a)}
        memory.update({16384 + i * 4: value for i, value in enumerate(b)})
        old_reg, new_reg = initial.copy(), initial.copy()
        low, mid, high = initial[15], initial[0], initial[13]
        for group in range(iterations):
            old_reg = execute(old, old_reg, memory)
            new_reg = execute(new, new_reg, memory)
            if old_reg != new_reg:
                differing = [i for i in range(24) if old_reg[i] != new_reg[i]]
                raise RuntimeError(f'all-register mismatch in case {cases}, group {group}: {differing}')
            if new_reg[2] != initial[2] or new_reg[4] != initial[4]:
                raise RuntimeError('preserved r2/r4 changed')
            if (new_reg[20], new_reg[19], new_reg[5]) != (8192 + (group + 1) * 32,
                    16384 + (group + 1) * 32, iterations - group - 1):
                raise RuntimeError('pointer/count contract changed')
            for x, y in zip(a[group * 8:(group + 1) * 8], b[group * 8:(group + 1) * 8]):
                low += (x & 255) * (y & 255)
                mid += (x & 255) * (y >> 8) + (x >> 8) * (y & 255)
                high += (x >> 8) * (y >> 8)
            if (new_reg[15], new_reg[0], new_reg[13]) != (low & MASK, mid & MASK, high & MASK):
                raise RuntimeError('independent byte-product sum mismatch')
            groups += 1
        if zero_accumulators:
            folded = new_reg[15] + ((new_reg[0] & 255) << 8) - new_reg[13] - (new_reg[0] >> 8)
            if folded % 65537 != sum(x * y for x, y in zip(a, b)) % 65537:
                raise RuntimeError('independent modular dot-product mismatch')
            full_dot_checks += 1
        cases += 1

    for _ in range(5000):
        check([rng.randrange(65536) for _ in range(8)],
              [rng.randrange(65536) for _ in range(8)], False)
    for _ in range(256):
        count = rng.randrange(1, 33) * 8
        check([rng.randrange(65536) for _ in range(count)],
              [rng.randrange(65536) for _ in range(count)], True)
    edges = [0, 1, 255, 256, 32767, 32768, 65280, 65535]
    for count in (8, 16, 128, 256):
        for a in edges:
            for b in edges:
                check([a] * count, [b] * count, True)
    return {'seed': 20260928, 'cases': cases, 'eight_product_iterations': groups,
            'independent_modular_dot_checks': full_dot_checks,
            'all_registers_match': True, 'registers_compared_at_every_loop_exit': list(range(24)),
            'preserved_r2_r4_pointers_and_loop_count_match': True,
            'independent_byte_partial_sums_with_uint32_wrap_match': True,
            'independent_modular_dot_products_match': True,
            'inputs': 'Fast-path 0..65535; random uint32 accumulator state and zero-state full chunks through256 elements.',
            'scope': 'Instruction semantics and arithmetic validation; no hardware timing or silicon-fault emulation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_single/load64_refined_20260927/kernel')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_single').resolve()
    output = args.output_dir.resolve()
    if args.output_dir.is_symlink() or output == artifact_root or not output.is_relative_to(artifact_root):
        parser.error('--output-dir must be a real subdirectory of benchmarks/results/diagnostics/pim_single')
    targets = [output / 'single_load64_refined_build.json']
    targets += [output / f'single_load64_{name}.{suffix}' for name in ('control', 'refined')
                for suffix in ('s', 'bin', 'dis')]
    for path in targets:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite existing generated file: {path}')
    paths = (ASSEMBLY, BINARY, MANIFEST, SOURCE, PRODUCTION,
             ROOT / 'src/emvp/pim/dpu/dpu_gemv_fermat.c', ROOT / 'src/emvp/pim/dpu/common.h')
    protected = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    previous = json.loads(MANIFEST.read_text())['builds']['banked']
    if sha256(ASSEMBLY) != previous['assembly_sha256'] or sha256(BINARY) != previous['sha256']:
        raise RuntimeError('previous banked artifacts do not match their manifest')
    original = ASSEMBLY.read_text()
    modified = candidate(original)
    old_loop, new_loop = fast_loop_analysis(original), fast_loop_analysis(modified)
    old_banks, new_banks = bank_stats(old_loop['instructions']), bank_stats(new_loop['instructions'])
    for loop in (old_loop, new_loop):
        if (loop['instruction_count'], loop['paired_load_instructions'], loop['scalar_load_instructions'],
                loop['multiply_instructions'], loop['stack_accesses']) != (79, 8, 0, 32, []):
            raise RuntimeError('instruction/load/spill contract changed')
    if (new_banks['multiply_opposite_parity_sources'], new_banks['multiply_same_parity_sources'],
            new_banks['add_opposite_parity_sources'], new_banks['add_same_parity_distinct_sources'],
            new_banks['swapd_instructions']) != (32, 0, 32, 0, 4):
        raise RuntimeError('refined arithmetic did not achieve opposite-bank operands')
    if old_banks['add_same_parity_distinct_sources'] != 4:
        raise RuntimeError('unexpected previous bank placement')
    if any(re.search(r'\br4\b|\bd4\b', line) for line in new_loop['instructions']):
        raise RuntimeError('refined hot loop uses r4')
    simulation = simulate(old_loop['instructions'], new_loop['instructions'])
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'description': 'Seven first-pair temporary-register substitutions; no instruction reordering/count change.',
        'assembly_input': str(ASSEMBLY.relative_to(ROOT)), 'source': str(SOURCE.relative_to(ROOT)),
        'reference_binary': str(BINARY.relative_to(ROOT)), 'production_reference_binary': str(PRODUCTION.relative_to(ROOT)),
        'flags': FLAGS, 'protected_sha256_before': protected,
        'candidate_is_assembly_derived': True, 'outside_hot_loop_assembly_unchanged': True,
        'inverse_permitted_edits_restore_exact_original_assembly': True,
        'only_edits': [{'before': old, 'after': new} for old, new in EDITS],
        'instruction_order_and_count_unchanged': True, 'all_24_loop_exit_registers_preserved': True,
        'simulation': simulation,
        'temporary_lifetime_note': 'r14 carries the first-pair high accumulator, then the second B-pair ld overwrites it. All24 register values agree at the backedge, including r14.',
        'builds': {}}
    control_sections = None
    for name, content, loop, banks in (('control', original, old_loop, old_banks),
                                       ('refined', modified, new_loop, new_banks)):
        asm, binary, dis = [output / f'single_load64_{name}.{suffix}' for suffix in ('s', 'bin', 'dis')]
        asm.write_text(content)
        command = [args.compiler, *FLAGS, '-Wno-unused-command-line-argument', str(asm), '-o', str(binary)]
        subprocess.run(command, check=True)
        with dis.open('w') as handle:
            subprocess.run([args.objdump, '-d', str(binary)], stdout=handle, check=True)
        sections = loaded_sections(binary)
        if name == 'control':
            if sections != loaded_sections(BINARY):
                raise RuntimeError('assembly control differs from previous banked loaded ELF sections')
            control_sections = sections
        else:
            if {k: v for k, v in sections.items() if k != '.text'} != {k: v for k, v in control_sections.items() if k != '.text'}:
                raise RuntimeError('candidate changed non-text loaded ELF sections')
            old_text, new_text = control_sections['.text'][2], sections['.text'][2]
            if len(old_text) != len(new_text):
                raise RuntimeError('candidate text size changed')
            changed = [i // 8 for i in range(0, len(old_text), 8) if old_text[i:i+8] != new_text[i:i+8]]
            if len(changed) != 7:
                raise RuntimeError(f'expected seven changed native instructions, found{len(changed)}')
            manifest['changed_text_instruction_indices'] = changed
        syms = symbols(binary)
        manifest['builds'][name] = {'binary': binary.name, 'sha256': sha256(binary),
            'assembly': asm.name, 'assembly_sha256': sha256(asm), 'disassembly_sha256': sha256(dis),
            'binary_command': command, 'fast_loop_analysis': loop, 'bank_analysis': banks,
            'text_bytes': len(sections['.text'][2]),
            'loaded_section_bytes': {key: value[1] for key, value in sections.items()},
            'runtime_heap_start': syms['__sys_heap_pointer_reset'], 'runtime_heap_limit': syms['__sys_heap_pointer_end'],
            'query_scratch_bytes': 36864, 'query_heap_end': syms['__sys_heap_pointer_reset'] + 36864,
            'main_stack_frame_bytes': stack_metadata_bytes(content, 'main')}
        print(f'{name}: {binary};{loop["instruction_count"]} instructions; '
              f'{banks["add_same_parity_distinct_sources"]} same-bank accumulator adds', flush=True)
    after = {path: sha256(ROOT / path) for path in protected}
    if after != protected:
        raise RuntimeError('protected input changed during build')
    manifest.update(protected_sha256_after=after, protected_sources_and_binaries_unchanged=True,
                    control_loaded_sections_identical_to_previous_banked=True,
                    candidate_nontext_loaded_sections_identical_to_control=True,
                    candidate_text_growth_bytes=0, changed_native_instructions=7)
    path = output / 'single_load64_refined_build.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{simulation["cases"]} all-register simulation cases passed; {path}', flush=True)


if __name__ == '__main__':
    main()
