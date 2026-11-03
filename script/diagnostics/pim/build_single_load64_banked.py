#!/usr/bin/env python3
"""Build a controlled paired-load register-bank experiment without using DPUs.

Starting from the preserved load64 assembly, insert one native swapd per B pair
and exchange only that pair's B multiply-source register names. This leaves the
loop contract and all arithmetic operations intact. Four extra instructions
change all 32 byte multiplies from same-parity to opposite-parity sources.
The unedited assembly control must match the prior load64 loaded ELF sections.
Outputs are new files only; production and previous experiment files are read-only.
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
from build_batch_profile import loaded_sections
from build_single_load64 import FLAGS, ROOT, fast_loop_analysis, symbols
from build_batch_2x2 import stack_metadata_bytes

PREVIOUS = ROOT / 'benchmarks/results/diagnostics/pim_single/load64_20260927/kernel'
SOURCE = PREVIOUS / 'single_load64.c'
ASSEMBLY = PREVIOUS / 'single_load64.s'
BINARY = PREVIOUS / 'single_load64.bin'
MANIFEST = PREVIOUS / 'single_load64_build.json'
PRODUCTION = ROOT / 'build/dpu_gemv_fermat.bin'
ISA = pathlib.Path('/usr/local/lib/python3.10/dist-packages/dpu/isa.py')
MASK = (1 << 32) - 1


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate(assembly):
    original_loop = fast_loop_analysis(assembly)
    label = original_loop['label']
    begin = re.search(r'^' + re.escape(label) + r':[^\n]*\n', assembly, re.M).end()
    backedge = re.search(r'^\s*add r5, r5, -1, nz, ' + re.escape(label) + r'[^\n]*\n',
                         assembly[begin:], re.M)
    if backedge is None:
        raise RuntimeError('expected loop backedge not found')
    end = begin + backedge.end()
    hot = assembly[begin:end]
    expected_loads = [('d10', 0), ('d14', 8), ('d14', 16), ('d14', 24)]
    records = []
    for pair, (register, offset) in enumerate(expected_loads):
        anchor = f'\tld {register}, r19, {offset}\n'
        if hot.count(anchor) != 1:
            raise RuntimeError(f'expected unique B load: {anchor!r}')
        block_begin = hot.index(anchor)
        next_load = re.search(r'^\tld d\d+, r20, ', hot[block_begin + len(anchor):], re.M)
        block_end = (block_begin + len(anchor) + next_load.start()) if next_load else len(hot)
        block = hot[block_begin:block_end]
        number = int(register[1:])
        pattern = re.compile(r'^(\tmul_(?:ul|uh)_(?:ul|uh) r\d+, r\d+, )r(\d+)$', re.M)
        observed = pattern.findall(block)
        if len(observed) != 8 or {int(item[1]) for item in observed} != {number, number + 1}:
            raise RuntimeError('pair multiply source registers changed; audit required')
        patched = pattern.sub(lambda match: match[1] + 'r' + str(int(match[2]) ^ 1), block)
        patched = patched.replace(anchor, anchor + f'\tswapd {register}, {register}\n', 1)
        hot = hot[:block_begin] + patched + hot[block_end:]
        records.append({'pair': pair, 'b_byte_offset': offset, 'swapd_register': register,
                        'multiply_b_sources_exchanged': [f'r{number}', f'r{number + 1}'],
                        'multiply_instructions_modified': 8})
    modified = assembly[:begin] + hot + assembly[end:]
    # Inverse every permitted edit and require exact restoration of the input.
    inverse = hot
    for register, offset in expected_loads:
        anchor = f'\tld {register}, r19, {offset}\n'
        inverse = inverse.replace(anchor + f'\tswapd {register}, {register}\n', anchor, 1)
        b = inverse.index(anchor)
        nxt = re.search(r'^\tld d\d+, r20, ', inverse[b + len(anchor):], re.M)
        e = b + len(anchor) + nxt.start() if nxt else len(inverse)
        block = inverse[b:e]
        block = re.sub(r'^(\tmul_(?:ul|uh)_(?:ul|uh) r\d+, r\d+, )r(\d+)$',
                       lambda m: m[1] + 'r' + str(int(m[2]) ^ 1), block, flags=re.M)
        inverse = inverse[:b] + block + inverse[e:]
    if assembly[:begin] + inverse + assembly[end:] != assembly:
        raise RuntimeError('candidate includes an unapproved assembly edit')
    return modified, records


def bank_stats(loop):
    result = {'multiply_same_parity_sources': 0, 'multiply_opposite_parity_sources': 0,
              'add_same_parity_distinct_sources': 0, 'add_opposite_parity_sources': 0,
              'swapd_instructions': 0}
    for instruction in loop:
        if instruction.startswith('swapd '):
            result['swapd_instructions'] += 1
        match = re.fullmatch(r'(mul_(?:ul|uh)_(?:ul|uh)|add) r\d+, r(\d+), r(\d+)', instruction)
        if not match:
            continue
        op, first, second = match[1], int(match[2]), int(match[3])
        if op.startswith('mul_'):
            result['multiply_same_parity_sources' if first % 2 == second % 2
                   else 'multiply_opposite_parity_sources'] += 1
        elif first % 2 != second % 2:
            result['add_opposite_parity_sources'] += 1
        elif first != second:
            result['add_same_parity_distinct_sources'] += 1
    return result


def parse_main(assembly):
    begin = assembly.index('main:')
    end = re.search(r'^\s*\.size\s+main\b', assembly[begin:], re.M)
    instructions, labels = [], {}
    for line in assembly[begin:begin + end.start()].splitlines():
        line = line.split('//', 1)[0].strip()
        if re.match(r'^\.LBB\d+_\d+:', line):
            labels[line.split(':', 1)[0]] = len(instructions)
        elif re.match(r'^[a-z][a-z_\.]*\s', line) and ':' not in line:
            instructions.append(line)
    return instructions, labels


def r14_dead_after_loop(assembly, loop):
    """Follow both outcomes of every branch until r14 is defined; reject reads.

    Instructions are from compiler assembly, so no binary-layout guessing is
    needed. The first definition on each explored path is included in the audit.
    """
    instructions, labels = parse_main(assembly)
    start = labels[loop['label']] + loop['instruction_count']
    pending, visited, kills = [start], set(), set()
    while pending:
        index = pending.pop()
        if index in visited:
            continue
        if index >= len(instructions):
            raise RuntimeError('unclassified function exit while checking r14')
        visited.add(index)
        instruction = instructions[index]
        opcode, rest = instruction.split(None, 1)
        operands = [item.strip() for item in rest.split(',')]
        first = operands[0]
        defines = set()
        if not opcode.startswith(('j', 'sw', 'sd', 'call')):
            if re.fullmatch(r'r\d+', first):
                defines.add(first)
            elif re.fullmatch(r'd\d+', first):
                number = int(first[1:])
                defines.update((f'r{number}', f'r{number + 1}'))
        reads = set()
        for operand in operands[1:] if defines else operands:
            for reg in re.findall(r'\b[rd]\d+\b', operand):
                if reg.startswith('d'):
                    number = int(reg[1:])
                    reads.update((f'r{number}', f'r{number + 1}'))
                else:
                    reads.add(reg)
        if 'r14' in reads:
            raise RuntimeError(f'r14 is live after loop: {instruction}')
        if 'r14' in defines:
            kills.add(instruction)
            continue
        if opcode.startswith('call') or opcode == 'ret':
            raise RuntimeError(f'unclassified call/return while checking r14: {instruction}')
        targets = re.findall(r'\.LBB\d+_\d+', instruction)
        pending.extend(labels[target] for target in targets)
        unconditional = opcode == 'jump' or ', true,' in instruction
        if not unconditional:
            pending.append(index + 1)
    return {'register': 'r14', 'dead_at_fast_loop_exit': True,
            'cfg_instructions_visited': len(visited),
            'first_overwrites_on_exit_paths': sorted(kills)}


def decode_loop(instructions):
    result = []
    for instruction in instructions:
        opcode, operands = instruction.split(None, 1)
        operands = [part.strip() for part in operands.split(',')]
        if opcode == 'ld':
            result.append(('ld', int(operands[0][1:]), int(operands[1][1:]), int(operands[2])))
        elif opcode == 'swapd':
            result.append(('swapd', int(operands[0][1:]), int(operands[1][1:])))
        elif opcode.startswith('mul_'):
            fields = opcode.split('_')[1:]
            result.append(('mul', int(operands[0][1:]), int(operands[1][1:]), int(operands[2][1:]),
                           0 if fields[0] == 'ul' else 8, 0 if fields[1] == 'ul' else 8))
        elif opcode == 'add':
            result.append(('add', int(operands[0][1:]), int(operands[1][1:]),
                           int(operands[2][1:]) if operands[2].startswith('r') else int(operands[2]),
                           operands[2].startswith('r')))
        else:
            raise RuntimeError(f'unsupported simulated instruction: {instruction}')
    return result


def execute(decoded, registers, memory):
    reg = registers.copy()
    for instruction in decoded:
        op = instruction[0]
        if op == 'ld':
            _, destination, address_reg, offset = instruction
            address = reg[address_reg] + offset
            # DPU dN = (rN high32, rN+1 low32), with little-endian memory.
            reg[destination + 1] = memory[address]
            reg[destination] = memory[address + 4]
        elif op == 'swapd':
            _, destination, source = instruction
            high, low = reg[source], reg[source + 1]
            reg[destination], reg[destination + 1] = low, high
        elif op == 'mul':
            _, destination, first, second, first_shift, second_shift = instruction
            reg[destination] = ((reg[first] >> first_shift) & 255) * ((reg[second] >> second_shift) & 255)
        elif op == 'add':
            _, destination, first, second, is_register = instruction
            reg[destination] = (reg[first] + (reg[second] if is_register else second)) & MASK
    return reg


def simulate(before, after):
    old, new = decode_loop(before), decode_loop(after)
    rng = random.Random(20260927)
    cases, groups, full_dot_checks = 0, 0, 0
    same_registers = [index for index in range(24) if index != 14]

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
        for group in range(iterations):
            old_reg, new_reg = execute(old, old_reg, memory), execute(new, new_reg, memory)
            if any(old_reg[index] != new_reg[index] for index in same_registers):
                raise RuntimeError(f'loop register mismatch in case {cases}, group {group}')
            if old_reg[2] != initial[2] or old_reg[4] != initial[4]:
                raise RuntimeError('preserved r2/r4 changed')
            if (old_reg[20], old_reg[19], old_reg[5]) != (8192 + (group + 1) * 32,
                    16384 + (group + 1) * 32, iterations - group - 1):
                raise RuntimeError('loop pointer/count contract changed')
            end = (group + 1) * 8
            low = initial[15] + sum((x & 255) * (y & 255) for x, y in zip(a[:end], b[:end]))
            mid = initial[0] + sum((x & 255) * (y >> 8) + (x >> 8) * (y & 255)
                                   for x, y in zip(a[:end], b[:end]))
            high = initial[13] + sum((x >> 8) * (y >> 8) for x, y in zip(a[:end], b[:end]))
            if (old_reg[15], old_reg[0], old_reg[13]) != (low & MASK, mid & MASK, high & MASK):
                raise RuntimeError('independent byte-product sum mismatch')
            groups += 1
        if zero_accumulators:
            folded = old_reg[15] + ((old_reg[0] & 255) << 8) - old_reg[13] - (old_reg[0] >> 8)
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
    edge_values = [0, 1, 255, 256, 32767, 32768, 65280, 65535]
    for count in (8, 16, 128, 256):
        for a_value in edge_values:
            for b_value in edge_values:
                check([a_value] * count, [b_value] * count, True)
    return {'seed': 20260927, 'cases': cases, 'eight_product_iterations': groups,
            'independent_modular_dot_checks': full_dot_checks,
            'all_live_registers_pointers_counts_and_preserved_r2_r4_match': True,
            'independent_byte_partial_sums_with_uint32_wrap_match': True,
            'only_permitted_dead_register_difference': 'r14',
            'inputs': 'fast-path operands 0..65535; random uint32 accumulator state plus zero-state full chunks through256 elements',
            'scope': 'Instruction semantics and mathematical validation, not hardware timing or silicon fault emulation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_single/load64_banked_20260927/kernel')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    root = (ROOT / 'benchmarks/results/diagnostics/pim_single').resolve()
    output = args.output_dir.resolve()
    if args.output_dir.is_symlink() or output == root or not output.is_relative_to(root):
        parser.error('--output-dir must be a real subdirectory of benchmarks/results/diagnostics/pim_single')
    targets = [output / 'single_load64_banked_build.json', output / 'single_load64_input.c']
    targets += [output / f'single_load64_{name}.{suffix}' for name in ('control', 'banked')
                for suffix in ('s', 'bin', 'dis')]
    for path in targets:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite existing generated file: {path}')
    protected_paths = (SOURCE, ASSEMBLY, BINARY, MANIFEST, PRODUCTION,
                       ROOT / 'src/emvp/pim/dpu/dpu_gemv_fermat.c',
                       ROOT / 'src/emvp/pim/dpu/common.h')
    protected = {str(path.relative_to(ROOT)): sha256(path) for path in protected_paths}
    previous = json.loads(MANIFEST.read_text())['builds']['load64']
    for path, key in ((SOURCE, 'source_sha256'), (ASSEMBLY, 'assembly_sha256'), (BINARY, 'sha256')):
        if sha256(path) != previous[key]:
            raise RuntimeError(f'previous load64 artifact hash changed: {path}')
    assembly = ASSEMBLY.read_text()
    modified, edits = candidate(assembly)
    old_loop, new_loop = fast_loop_analysis(assembly), fast_loop_analysis(modified)
    old_banks, new_banks = bank_stats(old_loop['instructions']), bank_stats(new_loop['instructions'])
    if (old_loop['instruction_count'], new_loop['instruction_count']) != (75, 79):
        raise RuntimeError('unexpected fast-loop instruction counts')
    if new_loop['paired_load_instructions'] != 8 or new_loop['scalar_load_instructions'] or new_loop['stack_accesses']:
        raise RuntimeError('load width or hot-loop spill contract changed')
    if old_banks['multiply_same_parity_sources'] != 32 or new_banks['multiply_opposite_parity_sources'] != 32:
        raise RuntimeError('multiply source parity contract failed')
    if old_banks['add_same_parity_distinct_sources'] != new_banks['add_same_parity_distinct_sources']:
        raise RuntimeError('add source parity changed unexpectedly')
    liveness = r14_dead_after_loop(assembly, old_loop)
    simulation = simulate(old_loop['instructions'], new_loop['instructions'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'single_load64_input.c').write_text(SOURCE.read_text())
    manifest = {
        'description': 'native B-pair half swaps and B multiply-source register exchange only',
        'source': str(SOURCE.relative_to(ROOT)), 'assembly_input': str(ASSEMBLY.relative_to(ROOT)),
        'reference_binary': str(BINARY.relative_to(ROOT)), 'production_reference_binary': str(PRODUCTION.relative_to(ROOT)),
        'flags': FLAGS, 'protected_sha256_before': protected,
        'candidate_is_assembly_derived': True,
        'copied_c_source_note': 'single_load64_input.c records the common unmodified input; bank swaps are explicit assembly edits',
        'outside_hot_loop_assembly_unchanged': True, 'inverse_permitted_edits_restore_exact_original_assembly': True,
        'only_edits': edits, 'liveness_audit': liveness, 'simulation': simulation,
        'native_swapd_semantics': 'Capture high/low32 halves then write them in reverse order; in-place use is valid; no ZF/CF update',
        'native_swapd_semantics_source': str(ISA), 'native_swapd_semantics_source_sha256': sha256(ISA),
        'expected_instruction_changes': '4 added swapd;32 multiply B-source register renames; all other instructions unchanged',
        'builds': {},
    }
    loaded_control = None
    for name, content, loop, banks in (('control', assembly, old_loop, old_banks),
                                       ('banked', modified, new_loop, new_banks)):
        asm, binary, dis = [output / f'single_load64_{name}.{suffix}' for suffix in ('s', 'bin', 'dis')]
        asm.write_text(content)
        command = [args.compiler, *FLAGS, '-Wno-unused-command-line-argument', str(asm), '-o', str(binary)]
        subprocess.run(command, check=True)
        with dis.open('w') as handle:
            subprocess.run([args.objdump, '-d', str(binary)], stdout=handle, check=True)
        sections = loaded_sections(binary)
        if name == 'control':
            if sections != loaded_sections(BINARY):
                raise RuntimeError('unedited assembly control differs from previous load64 loaded ELF sections')
            loaded_control = sections
        else:
            if len(sections['.text'][2]) != len(loaded_control['.text'][2]) + 32:
                raise RuntimeError('text growth differs from four native instructions')
            if {k: v for k, v in sections.items() if k != '.text'} != {k: v for k, v in loaded_control.items() if k != '.text'}:
                raise RuntimeError('candidate changed a non-text loaded ELF section')
        syms = symbols(binary)
        manifest['builds'][name] = {
            'binary': binary.name, 'sha256': sha256(binary), 'assembly': asm.name,
            'assembly_sha256': sha256(asm), 'disassembly_sha256': sha256(dis),
            'binary_command': command, 'fast_loop_analysis': loop, 'bank_analysis': banks,
            'text_bytes': len(sections['.text'][2]),
            'loaded_section_bytes': {key: value[1] for key, value in sections.items()},
            'runtime_heap_start': syms['__sys_heap_pointer_reset'],
            'runtime_heap_limit': syms['__sys_heap_pointer_end'],
            'query_scratch_bytes': 36864,
            'query_heap_end': syms['__sys_heap_pointer_reset'] + 36864,
            'main_stack_frame_bytes': stack_metadata_bytes(content, 'main'),
        }
        print(f'{name}: {binary}; loop {loop["instruction_count"]} instructions, '
              f'{banks["multiply_opposite_parity_sources"]}/32 opposite-parity multiplies', flush=True)
    after = {path: sha256(ROOT / path) for path in protected}
    if after != protected:
        raise RuntimeError('protected input changed during build')
    manifest.update({'protected_sha256_after': after, 'protected_sources_and_binaries_unchanged': True,
                     'control_loaded_sections_identical_to_previous_load64': True,
                     'candidate_nontext_loaded_sections_identical_to_control': True,
                     'candidate_text_growth_bytes': 32})
    path = output / 'single_load64_banked_build.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{simulation["cases"]} simulation cases passed; {path}', flush=True)


if __name__ == '__main__':
    main()
