#!/usr/bin/env python3
"""Build an isolated single-query Fermat experiment with paired WRAM loads.

The candidate changes only operand loading in the eight-product fast loop. Four
aligned pairs of A and B are loaded as uint64_t values and passed to the existing
MAC macro as low/high uint32_t halves. Volatile on these local WRAM reads retains
the requested load width; there is no added barrier or change to arithmetic.
The guarded slow path, scalar tails, scans, DMA, tasklets and layout are intact.
No DPU is loaded, and no working kernel or existing generated file is changed.
"""
import argparse
import hashlib
import json
import pathlib
import re
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
from build_batch_profile import loaded_sections, replace_once
from build_batch_2x2 import stack_metadata_bytes

ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'src/emvp/pim/dpu/dpu_gemv_fermat.c'
REFERENCE = ROOT / 'build/dpu_gemv_fermat.bin'
FLAGS = ['-DNR_TASKLETS=12', '-DBL=10', '-O2']
PAIR_MACRO = r'''/* WRAM caches are DMA-aligned; pair offsets are multiples of eight bytes.
 * Little-endian uint64 loads expose consecutive uint32 values as low/high halves.
 * Volatile preserves the 64-bit read width instead of scalarizing the load. */
#define ACCUM_FERMAT_PAIR_FAST(sum_lo, sum_mid, sum_hi, aptr, bptr) \
    do                                                                \
    {                                                                 \
        const uint64_t a_pair_ = *(const volatile uint64_t *)(aptr);   \
        const uint64_t b_pair_ = *(const volatile uint64_t *)(bptr);   \
        ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi,             \
                                 (uint32_t)a_pair_, (uint32_t)b_pair_); \
        ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi,             \
                                 (uint32_t)(a_pair_ >> 32),           \
                                 (uint32_t)(b_pair_ >> 32));          \
    } while (0)

'''


def candidate(original):
    old = ''.join('                            ACCUM_FERMAT_PRODUCT_FAST(sum_lo, sum_mid, sum_hi, '
                  f'ap[{index}], bp[{index}]);\n' for index in range(8))
    new = ''.join('                            ACCUM_FERMAT_PAIR_FAST(sum_lo, sum_mid, sum_hi, '
                  f'ap + {index}, bp + {index});\n' for index in range(0, 8, 2))
    modified = replace_once(original, '#define PRESCAN_OR8', PAIR_MACRO + '#define PRESCAN_OR8')
    modified = replace_once(modified, old, new)
    if modified.replace(PAIR_MACRO, '', 1).replace(new, old, 1) != original:
        raise RuntimeError('candidate changed more than fast-loop pair loading')
    return modified


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(path):
    data = path.read_bytes()
    offset = struct.unpack_from('<I', data, 32)[0]
    size, count, _ = struct.unpack_from('<HHH', data, 46)
    sections = [struct.unpack_from('<10I', data, offset + i * size) for i in range(count)]
    result = {}
    for section in sections:
        if section[1] != 2:
            continue
        strings = sections[section[6]]
        names = data[strings[4]:strings[4] + strings[5]]
        for location in range(section[4], section[4] + section[5], section[9]):
            name, value, _, _, _, _ = struct.unpack_from('<IIIBBH', data, location)
            result[names[name:].split(b'\0', 1)[0].decode()] = value
    return result


def fast_loop_analysis(assembly):
    """Find the straight-line 8-product fast loop, stopping at its back edge."""
    begin = assembly.index('main:')
    end = re.search(r'^\s*\.size\s+main\b', assembly[begin:], re.M)
    if end is None:
        raise RuntimeError('could not locate main assembly')
    body = assembly[begin:begin + end.start()]
    blocks = re.split(r'(?m)^(\.LBB\d+_\d+):[^\n]*', body)
    candidates = []
    for i in range(1, len(blocks), 2):
        label, block = blocks[i:i + 2]
        instructions = [line.split('//', 1)[0].strip() for line in block.splitlines()]
        instructions = [line for line in instructions if re.match(r'^[a-z]', line) and ':' not in line]
        if sum(line.startswith('mul_') for line in instructions) != 32:
            continue
        backedge = next((index for index, line in enumerate(instructions)
                         if re.search(r'(?:^|[, ])' + re.escape(label) + r'$', line)), None)
        if backedge is None:
            continue
        loop = instructions[:backedge + 1]
        candidates.append({
            'label': label, 'products_per_iteration': 8,
            'instruction_count': len(loop),
            'scalar_load_instructions': sum(line.startswith('lw ') for line in loop),
            'paired_load_instructions': sum(line.startswith('ld ') for line in loop),
            'multiply_instructions': sum(line.startswith('mul_') for line in loop),
            'stack_accesses': [line for line in loop if re.search(r'\br22\b', line)],
            'instructions': loop,
        })
    if len(candidates) != 1:
        raise RuntimeError(f'expected one fast eight-product loop, got {len(candidates)}')
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_single/load64_20260927/kernel')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_single').resolve()
    output = args.output_dir.resolve()
    if args.output_dir.is_symlink() or output == artifact_root or not output.is_relative_to(artifact_root):
        parser.error('--output-dir must be a real subdirectory of benchmarks/results/diagnostics/pim_single')
    targets = [output / 'single_load64_build.json']
    targets += [output / f'single_{name}.{suffix}' for name in ('control', 'load64')
                for suffix in ('c', 's', 'bin', 'dis')]
    for path in targets:
        if path.exists() or path.is_symlink():
            parser.error(f'refusing to overwrite existing generated file: {path}')
    protected = {str(path.relative_to(ROOT)): sha256(path) for path in
                 (SOURCE, SOURCE.parent / 'common.h', REFERENCE)}
    original = SOURCE.read_text()
    modified = candidate(original)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        'description': 'single-query Fermat fast-loop operand loading with eight paired 64-bit WRAM loads',
        'source': str(SOURCE.relative_to(ROOT)), 'reference_binary': str(REFERENCE.relative_to(ROOT)),
        'flags': FLAGS, 'protected_sha256_before': protected,
        'candidate_only_changes_fast_loop_operand_loading': True,
        'mac_assembly_constraints_and_arithmetic_source_unchanged': True,
        'slow_path_scalar_tails_prescans_dma_layout_tasklets_unchanged': True,
        'alignment_contract': 'mem_alloc DMA-aligned A/B caches; eight-element groups and pair offsets preserve 8-byte alignment; no paired scalar-tail reads',
        'endianness': 'DPU ELF is little-endian; uint64 low/high halves are first/second uint32',
        'volatile_read_reason': 'Preserve paired read width for local WRAM operands; no new memory barrier',
        'builds': {},
    }
    for name, content in (('control', original), ('load64', modified)):
        source, assembly, binary, disassembly = [output / f'single_{name}.{suffix}'
                                                for suffix in ('c', 's', 'bin', 'dis')]
        source.write_text(content)
        command = [args.compiler, *FLAGS, '-I', str(SOURCE.parent)]
        asm_command = [*command, '-S', str(source), '-o', str(assembly)]
        bin_command = [*command, str(source), '-o', str(binary)]
        subprocess.run(asm_command, check=True)
        subprocess.run(bin_command, check=True)
        with disassembly.open('w') as handle:
            subprocess.run([args.objdump, '-d', str(binary)], stdout=handle, check=True)
        loaded = loaded_sections(binary)
        syms = symbols(binary)
        if name == 'control' and loaded != loaded_sections(REFERENCE):
            raise RuntimeError('exact-source control differs from working loaded ELF sections')
        scratch = 12 * (1024 + 1024 + 1024)
        heap_start = syms['__sys_heap_pointer_reset']
        heap_end = syms['__sys_heap_pointer_end']
        if heap_start + scratch > heap_end:
            raise RuntimeError(f'{name} exceeds runtime WRAM heap limit')
        asm_text = assembly.read_text()
        fast = fast_loop_analysis(asm_text)
        stack = stack_metadata_bytes(asm_text, 'main')
        if stack + 256 > 1024:
            raise RuntimeError('main leaves insufficient runtime helper stack reserve')
        if name == 'load64' and (fast['paired_load_instructions'] != 8 or fast['scalar_load_instructions'] != 0):
            raise RuntimeError('candidate did not emit exactly eight paired loads in the fast loop')
        manifest['builds'][name] = {
            'binary': binary.name, 'sha256': sha256(binary),
            'source_sha256': sha256(source), 'assembly_sha256': sha256(assembly),
            'disassembly_sha256': sha256(disassembly),
            'assembly_command': asm_command, 'binary_command': bin_command,
            'loaded_section_bytes': {key: value[1] for key, value in loaded.items()},
            'text_bytes': len(loaded['.text'][2]),
            'runtime_heap_start': heap_start, 'runtime_heap_limit': heap_end,
            'query_scratch_bytes': scratch, 'query_heap_end': heap_start + scratch,
            'query_wram_spare_bytes': heap_end - heap_start - scratch,
            'main_stack_frame_bytes': stack, 'fast_loop_analysis': fast,
        }
        print(f'{name}: {binary}; fast loop {fast["instruction_count"]} instructions, '
              f'{fast["scalar_load_instructions"]} lw, {fast["paired_load_instructions"]} ld, '
              f'{len(fast["stack_accesses"])} stack accesses', flush=True)
    after = {path: sha256(ROOT / path) for path in protected}
    if after != protected:
        raise RuntimeError('a protected working input changed during build')
    manifest['control_loaded_sections_identical_to_working'] = True
    manifest['protected_sha256_after'] = after
    manifest['protected_sources_and_binaries_unchanged'] = True
    manifest_path = output / 'single_load64_build.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(manifest_path, flush=True)


if __name__ == '__main__':
    main()
