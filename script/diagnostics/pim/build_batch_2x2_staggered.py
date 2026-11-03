#!/usr/bin/env python3
"""Build a separate zero-opcode load-scheduling control from the 2x2 candidate.

First run build_batch_2x2.py with the same --output-dir. This tool reads that
candidate's generated .c/.s/.bin and creates batch_2x2_staggered.* beside it.
It never rebuilds or modifies its inputs, working kernels, or normal binaries.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
sys.dont_write_bytecode = True
from build_batch_2x2 import FLAGS, ROOT, SOURCE, helper_stats, stack_metadata_bytes
from build_batch_profile import helper_assembly, loaded_sections, replace_once, sha256

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path,
                    default=ROOT / 'benchmarks/results/diagnostics/pim_batch/qps_2x2_20260927')
parser.add_argument('--compiler', default='dpu-upmem-dpurte-clang')
parser.add_argument('--objdump', default='llvm-objdump')
args = parser.parse_args()
OUTPUT = args.output_dir.resolve()
artifact_root = (ROOT / 'benchmarks/results/diagnostics/pim_batch').resolve()
if OUTPUT == artifact_root or not OUTPUT.is_relative_to(artifact_root):
    parser.error('--output-dir must be a subdirectory of benchmarks/results/diagnostics/pim_batch')
INPUT = OUTPUT / 'batch_2x2.c'
INPUT_BINARY = OUTPUT / 'batch_2x2.bin'
for input_path in (INPUT, INPUT_BINARY, OUTPUT / 'batch_2x2.s'):
    if not input_path.is_file():
        parser.error(f'missing {input_path}; run build_batch_2x2.py with the same --output-dir first')
STEM = 'batch_2x2_staggered'
paths = [OUTPUT / (STEM + suffix) for suffix in ('.c', '.s', '.bin', '.dis', '_build.json')]
for path in paths:
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
        raise RuntimeError(f'unsafe destination: {path}')
old = r'''    const uint32_t a0 = a[i], a1 = a[CACHE_ELEMS + (i)];                  \
    const uint32_t b0 = b[i], b1 = b[CACHE_ELEMS + (i)];                  \
    MAC_FAST(l0, m0, a0, b0);                                           \
    MAC_FAST(l1, m1, a0, b1);                                           \
    MAC_FAST(l2, m2, a1, b0);                                           \
    MAC_FAST(l3, m3, a1, b1);                                           \
'''
new = r'''    const uint32_t a0 = a[i], b0 = b[i];                                \
    MAC_FAST(l0, m0, a0, b0);                                           \
    __asm__ volatile("" : : : "memory");                                \
    const uint32_t b1 = b[CACHE_ELEMS + (i)];                            \
    MAC_FAST(l1, m1, a0, b1);                                           \
    __asm__ volatile("" : : : "memory");                                \
    const uint32_t a1 = a[CACHE_ELEMS + (i)];                            \
    MAC_FAST(l2, m2, a1, b0);                                           \
    MAC_FAST(l3, m3, a1, b1);                                           \
'''
source_hash, binary_hash = sha256(INPUT), sha256(INPUT_BINARY)
source = replace_once(INPUT.read_text(), old, new)
source_path, asm_path, bin_path, dis_path, manifest_path = paths
source_path.write_text(source)
command = [args.compiler, *FLAGS, '-I', str(SOURCE.parent)]
subprocess.run([*command, '-S', str(source_path), '-o', str(asm_path)], check=True)
subprocess.run([*command, str(source_path), '-o', str(bin_path)], check=True)
with dis_path.open('w') as handle:
    subprocess.run([args.objdump, '-d', str(bin_path)], stdout=handle, check=True)
assembly = asm_path.read_text()
previous = (OUTPUT/'batch_2x2.s').read_text()
muls = [line for line in assembly.splitlines() if re.search(r'\bmul_(?:ul|uh)_(?:ul|uh)\b', line)]
assert not any(re.search(r'\br4\b',line) for line in muls)
unchanged = {name: helper_assembly(assembly,name)==helper_assembly(previous,name)
             for name in ('main','dot_four_fast','dot_pair_fast','dot_single','check_scratch')}
assert all(unchanged.values()), unchanged
assert (source_hash,binary_hash)==(sha256(INPUT),sha256(INPUT_BINARY))
sections=loaded_sections(bin_path)
manifest = {
    'input_source_sha256':source_hash, 'input_binary_sha256':binary_hash,
    'binary':bin_path.name,'sha256':sha256(bin_path),
    'generated_source_sha256':sha256(source_path),'flags':FLAGS,
    'description':'Same 2x2 kernel with operand loads staggered between MACs using zero-opcode compiler memory barriers',
    'hot_helper_analysis':helper_stats(assembly,'dot_two_rows_two_queries_fast'),
    'main_stack_bytes':stack_metadata_bytes(assembly,'main'),
    'multiply_instructions':len(muls),'multiply_r4_excluded':True,
    'unchanged_other_functions':unchanged,
    'loaded_section_bytes':{name:value[1] for name,value in sections.items()},
    'input_source_and_binary_unchanged':True,
}
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
