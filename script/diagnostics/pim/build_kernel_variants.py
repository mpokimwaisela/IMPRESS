#!/usr/bin/env python3
"""Build arithmetic-equivalent batch-kernel tail variants without loading a DPU.

Requires the UPMEM SDK compiler and llvm-objdump on PATH. This captures the
12-tasklet, 1 KiB DMA build used by the September 2026 investigation. Assertions
fail if compiler output changes enough to invalidate the targeted edits.
"""
import argparse
import hashlib
import pathlib
import re
import struct
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
FLAGS = ['-DNR_TASKLETS=12', '-DBL=10', '-DMAX_BATCH_SIZE=16', '-O2']


def allocated_sections(path):
    """Return loaded section addresses, sizes, and bytes from a DPU ELF32."""
    data = pathlib.Path(path).read_bytes()
    if data[:6] != b'\x7fELF\x01\x01':
        raise ValueError(f'{path}: expected little-endian ELF32')
    offset = struct.unpack_from('<I', data, 32)[0]
    entry_size, count, strings_index = struct.unpack_from('<HHH', data, 46)
    sections = [struct.unpack_from('<10I', data, offset + i * entry_size)
                for i in range(count)]
    string_section = sections[strings_index]
    names = data[string_section[4]:string_section[4] + string_section[5]]
    result = {}
    for section in sections:
        if section[2] & 2:  # SHF_ALLOC
            name = names[section[0]:].split(b'\0', 1)[0].decode()
            contents = (data[section[4]:section[4] + section[5]]
                        if section[1] != 8 else b'')  # SHT_NOBITS
            result[name] = (section[1:4], section[5], contents)
    return result


def make_variants(tail):
    pattern = re.compile(r'mul_(ul|uh)_(ul|uh) (r1[2-5]), r4, r11')
    assert len(pattern.findall(tail)) == 8, 'unexpected pair-tail multiplies'
    assert tail.count('lw r4, r0, 0') == 1, 'unexpected pair-tail A load'

    def swapped(match):
        return f'mul_{match[2]}_{match[1]} {match[3]}, r11, r4'

    variants = {'control': tail, 'swap_all': pattern.sub(swapped, tail)}
    for first in ('ul', 'uh'):
        for second in ('ul', 'uh'):
            def replace(match):
                return (swapped(match) if (match[1], match[2]) == (first, second)
                        else match[0])
            variants[f'swap_{first}_{second}'] = pattern.sub(replace, tail)

    # r16/r17 are dead throughout the tail and already saved/restored as d16.
    # Retargeting the load and multiplies preserves every instruction address.
    for register in ('r16', 'r17'):
        variants[f'a_{register}_load'] = pattern.sub(
            lambda match: match[0].replace(', r4, r11', f', {register}, r11'),
            tail.replace('lw r4, r0, 0', f'lw {register}, r0, 0'))

    # Preserve the original load, then copy to r16 for all tail multiplies.
    variants['a_r16_move'] = pattern.sub(
        lambda match: match[0].replace(', r4, r11', ', r16, r11'),
        tail.replace('lw r4, r0, 0', 'lw r4, r0, 0\n\tmove r16, r4'))
    # Load into r16 first, then use r4 exactly as the original multiplies do.
    variants['a_r16_load_moveback'] = tail.replace(
        'lw r4, r0, 0', 'lw r16, r0, 0\n\tmove r4, r16')
    # Add a scheduling gap while retaining all original register assignments.
    variants['tail_nop'] = tail.replace('lw r4, r0, 0', 'lw r4, r0, 0\n\tnop')
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=pathlib.Path,
                        default=ROOT / 'benchmarks/results/diagnostics/pim_batch/investigation_20260927')
    parser.add_argument('--reference-binary', type=pathlib.Path,
                        default=ROOT / 'build/dpu_gemv_fermat_batch.bin',
                        help='existing original binary; never overwritten')
    parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'src/emvp/pim/dpu/dpu_gemv_fermat_batch.c'
    assembly = args.output_dir / 'kernel_variants_original.s'
    reference_path = args.reference_binary.resolve()
    generated_paths = [assembly.resolve()]
    names = ['control', 'swap_all', 'swap_ul_ul', 'swap_ul_uh', 'swap_uh_ul',
             'swap_uh_uh', 'a_r16_load', 'a_r17_load', 'a_r16_move',
             'a_r16_load_moveback', 'tail_nop']
    generated_paths.extend((args.output_dir / f'kernel_variant_{name}.{suffix}').resolve()
                           for name in names for suffix in ('s', 'bin', 'dis'))
    if reference_path in generated_paths:
        parser.error('reference binary cannot be one of the generated files')
    subprocess.run([args.compiler, *FLAGS, '-I', str(source.parent), '-S',
                    str(source), '-o', str(assembly)], check=True)
    original = assembly.read_text()
    start = original.index('.LBB2_3:')
    end = original.index('.LBB2_4:', start)
    variants = make_variants(original[start:end])
    assert set(names) == set(variants)
    reference = allocated_sections(reference_path)
    reference_code = reference['.text'][2]
    records = []
    for name, replacement in variants.items():
        asm_path = args.output_dir / f'kernel_variant_{name}.s'
        bin_path = args.output_dir / f'kernel_variant_{name}.bin'
        asm_path.write_text(original[:start] + replacement + original[end:])
        # The driver also consumes NR_TASKLETS when linking the runtime.
        subprocess.run([args.compiler, *FLAGS, '-Wno-unused-command-line-argument', str(asm_path), '-o', str(bin_path)], check=True)
        sections = allocated_sections(bin_path)
        code = sections['.text'][2]
        if name == 'control':
            assert sections == reference, 'control loaded sections differ from original'
        elif name not in ('a_r16_move', 'a_r16_load_moveback', 'tail_nop'):
            assert len(code) == len(reference_code)
            differences = [i for i in range(0, len(code), 8)
                           if code[i:i+8] != reference_code[i:i+8]]
            assert all(0x1870 <= i < 0x1928 for i in differences), differences
            expected = 9 if name.startswith('a_r') else 8 if name == 'swap_all' else 2
            assert len(differences) == expected, differences
        else:
            assert len(code) == len(reference_code) + 8
        with (args.output_dir / f'kernel_variant_{name}.dis').open('w') as handle:
            subprocess.run([args.objdump, '-d', str(bin_path)], stdout=handle, check=True)
        digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        records.append(f'{digest}  {bin_path.name}')
        print(f'{name}: SHA256={digest} text_bytes={len(code)}')
    (args.output_dir / 'kernel_variant_checksums.txt').write_text('\n'.join(records) + '\n')


if __name__ == '__main__':
    main()
