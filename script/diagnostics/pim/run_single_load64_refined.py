#!/usr/bin/env python3
"""Validate and compare the scalar, banked and fully cross-bank fast loops serially."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'benchmarks/results/diagnostics/pim_single/load64_refined_20260927'
BANKED=ROOT/'benchmarks/results/diagnostics/pim_single/load64_banked_20260927'
OLD=ROOT/'benchmarks/results/diagnostics/pim_single/load64_20260927'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['validation','performance'],required=True)
    p.add_argument('--dpus',type=int,default=0,help='performance allocation; 0 means all')
    p.add_argument('--output-dir',type=Path,default=BASE/'runs')
    a=p.parse_args();out=a.output_dir.absolute()
    if a.dpus<0 or not out.resolve().is_relative_to(ROOT/'benchmarks/results/diagnostics/pim_single') or any(x.is_symlink() for x in [out,*out.parents]):p.error('invalid allocation/output directory')
    out.mkdir(parents=True,exist_ok=True)
    host=OLD/'host/single_load64_bench'
    binaries={'control':OLD/'kernel/single_control.bin','banked':BANKED/'kernel/single_load64_banked.bin','refined':BASE/'kernel/single_load64_refined.bin'}
    jobs=[]
    if a.phase=='validation':
        for i,(r,b,c) in enumerate([(1,1,1),(13,3,7),(13,3,8),(73,3,255),(73,3,256),(73,3,257),(73,3,385),(73,3,512),(73,3,513),(2057,2,1024),(13,2,65536)]):
            for edge in [0,1]:jobs.append((f'val_{i}_e{edge}','refined',['--dpus','4','--rows',str(r),'--blocks',str(b),'--block-cols',str(c),'--queries','4','--repetitions','2','--cpu-check']+(['--edge-values'] if edge else [])))
        for edge in [0,1]:jobs.append((f'val_all_e{edge}','refined',['--dpus','0','--rows','2041','--blocks','3','--block-cols','385','--queries','8','--repetitions','2','--cpu-check']+(['--edge-values'] if edge else [])))
        for d in [0,128]:jobs.append((f'val_full_d{d}','refined',['--dpus',str(d),'--queries','8','--repetitions','1','--cpu-check']))
    else:
        for i,label in enumerate(['control','banked','refined','refined','banked','control']):
            jobs.append((f'perf_d{a.dpus}_{i}_{label}',label,['--dpus',str(a.dpus),'--queries','8','--repetitions','5']))
    manifest=out/(f'{a.phase}'+(f'_d{a.dpus}' if a.phase=='performance' else '')+'_manifest.json')
    for path in [manifest,*[out/(n+e) for n,_,_ in jobs for e in ['.log','.csv']]]:
        if path.exists() or path.is_symlink():p.error(f'output already exists: {path}')
    data={'phase':a.phase,'status':'RUNNING','started_utc':now(),'host':{'path':str(host.relative_to(ROOT)),'sha256':sha(host)},'binaries':{k:{'path':str(v.relative_to(ROOT)),'sha256':sha(v)} for k,v in binaries.items()},'runs':[]}
    manifest.write_text(json.dumps(data,indent=2)+'\n')
    for name,label,extra in jobs:
        cmd=[str(host),'--binary',str(binaries[label]),'--out',str(out/(name+'.csv')),*extra]
        row={'name':name,'label':label,'command':cmd,'started_utc':now()};start=time.monotonic()
        print('START',name,flush=True)
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(['timeout','--kill-after=5s','180s',*cmd],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row.update(returncode=result.returncode,elapsed_seconds=time.monotonic()-start,completed_utc=now(),artifacts={e:sha(out/(name+e)) for e in ['.log','.csv'] if (out/(name+e)).exists()})
        data['runs'].append(row)
        if result.returncode:
            data.update(status='FAILED',completed_utc=now());manifest.write_text(json.dumps(data,indent=2)+'\n')
            print((out/(name+'.log')).read_text()[-4000:],flush=True)
            raise SystemExit(f'FAILED {name}')
        manifest.write_text(json.dumps(data,indent=2)+'\n');print(f'PASS {name} {row["elapsed_seconds"]:.1f}s',flush=True)
    data.update(status='COMPLETE',completed_utc=now());manifest.write_text(json.dumps(data,indent=2)+'\n')
    print('COMPLETE',len(jobs),'processes',flush=True)
if __name__=='__main__':main()
