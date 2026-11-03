#!/usr/bin/env python3
"""Build a single-query load experiment against the unchanged host library."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
ROOT=Path(__file__).resolve().parents[3]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'benchmarks/results/diagnostics/pim_single/load64_20260927/host')
    a=p.parse_args();out=a.output_dir.absolute()
    if not out.resolve().is_relative_to(ROOT/'benchmarks/results/diagnostics/pim_single') or any(x.is_symlink() for x in [out,*out.parents]):
        p.error('output must be an unlinked subdirectory of benchmarks/results/diagnostics/pim_single')
    source=ROOT/'script/diagnostics/pim/single_load64_benchmark.cpp'
    target=ROOT/'build/emvp/CMakeFiles/pim_batch_bench.dir'
    names=['single_load64_benchmark.cpp','single_load64_benchmark.o','single_load64_bench','host_build.json']
    for n in names:
        if (out/n).exists() or (out/n).is_symlink():p.error(f'output already exists: {out/n}')
    protected=[ROOT/'build/emvp/libemvp_core.a',ROOT/'build/emvp/pim_batch_bench',target/'flags.make',target/'link.txt']
    protected+=list((ROOT/'build').glob('dpu*.bin'))
    before={str(x):digest(x) for x in protected}
    out.mkdir(parents=True,exist_ok=True)
    (out/names[0]).write_text(source.read_text())
    flags=[]
    for line in (target/'flags.make').read_text().splitlines():
        if line.startswith(('CXX_DEFINES =','CXX_INCLUDES =','CXX_FLAGS =')):flags+=shlex.split(line.split('=',1)[1])
    link=shlex.split((target/'link.txt').read_text())
    compile_cmd=[link[0],*flags,'-c',str(out/names[0]),'-o',str(out/names[1])]
    subprocess.run(compile_cmd,check=True)
    old='CMakeFiles/pim_batch_bench.dir/apps/pim_batch_benchmark.cpp.o'
    assert link.count(old)==1 and link.count('-o')==1
    link[link.index(old)]=str(out/names[1]);link[link.index('-o')+1]=str(out/names[2])
    subprocess.run(link,cwd=ROOT/'build/emvp',check=True)
    assert before=={str(x):digest(x) for x in protected},'protected input changed'
    (out/names[3]).write_text(json.dumps({'source':str(source.relative_to(ROOT)), 'source_sha256':digest(source),
        'commands':[compile_cmd,link],'protected':before,'generated':{n:digest(out/n) for n in names[:3]}},indent=2)+'\n')
    print(out/names[2])
if __name__=='__main__':main()
