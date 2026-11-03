#!/usr/bin/env python3
"""Verify and summarize the isolated scalar/banked/refined comparison."""
import argparse,csv,json,statistics,sys
from pathlib import Path
sys.dont_write_bytecode=True
import summarize_single_load64 as old
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'benchmarks/results/diagnostics/pim_single/load64_refined_20260927'
BANKED=ROOT/'benchmarks/results/diagnostics/pim_single/load64_banked_20260927'
OLD=ROOT/'benchmarks/results/diagnostics/pim_single/load64_20260927'
LABELS=('control','banked','refined')
ORDER=('control','banked','refined','refined','banked','control')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir',type=Path,default=BASE)
    args=parser.parse_args();base=args.base_dir.resolve()
    if not base.is_relative_to(ROOT/'benchmarks/results/diagnostics/pim_single'):parser.error('invalid base directory')
    old_build,host_build=old.verify_builds(OLD)
    build_path=base/'kernel/single_load64_refined_build.json'
    build=json.loads(old.read(build_path))
    guards=('candidate_is_assembly_derived','outside_hot_loop_assembly_unchanged',
            'inverse_permitted_edits_restore_exact_original_assembly',
            'protected_sources_and_binaries_unchanged',
            'control_loaded_sections_identical_to_previous_banked',
            'candidate_nontext_loaded_sections_identical_to_control',
            'instruction_order_and_count_unchanged','all_24_loop_exit_registers_preserved')
    if not all(build.get(key) is True for key in guards):raise ValueError('missing bank-placement build guards')
    if build['protected_sha256_before']!=build['protected_sha256_after']:raise ValueError('protected build inputs changed')
    for path,digest in build['protected_sha256_after'].items():old.read(ROOT/path,digest)
    for label,item in build['builds'].items():
        old.read(base/'kernel'/item['binary'],item['sha256'])
        old.read(base/'kernel'/item['assembly'],item['assembly_sha256'])
        old.read(base/'kernel'/Path(item['binary']).with_suffix('.dis'),item['disassembly_sha256'])
    candidate=build['builds']['refined'];loop=candidate['fast_loop_analysis'];banks=candidate['bank_analysis']
    if (loop['instruction_count'],loop['paired_load_instructions'],loop['multiply_instructions'],loop['stack_accesses'])!=(79,8,32,[]):raise ValueError('unexpected candidate loop')
    if (banks['swapd_instructions'],banks['multiply_same_parity_sources'],banks['multiply_opposite_parity_sources'])!=(4,0,32):raise ValueError('unexpected register placement')
    if (banks['add_same_parity_distinct_sources'],banks['add_opposite_parity_sources'])!=(0,32):raise ValueError('unexpected accumulator add placement')
    if (build['changed_native_instructions'],build['candidate_text_growth_bytes'])!=(7,0):raise ValueError('unexpected machine-code changes')
    for key in ('all_registers_match','independent_byte_partial_sums_with_uint32_wrap_match'):
        if build['simulation'][key] is not True:raise ValueError('missing instruction simulation check')
    # Every manifest-selected binary is checked directly, while original source,
    # control, previous candidate and host are verified using their build records.
    binary_paths={'control':OLD/'kernel/single_control.bin','banked':BANKED/'kernel/single_load64_banked.bin',
                  'refined':base/'kernel/single_load64_refined.bin'}
    expected_hashes={label:old.hashlib.sha256(old.read(path)).hexdigest() for label,path in binary_paths.items()}
    phases={};perf=[];validation=[]
    for phase,allocation in [('validation',None),('performance',0),('performance',128)]:
        stem='validation' if phase=='validation' else f'performance_d{allocation}'
        path=base/'runs'/(stem+'_manifest.json')
        expected=({f'val_{i}_e{e}' for i in range(11) for e in [0,1]}|{'val_all_e0','val_all_e1','val_full_d0','val_full_d128'}) if phase=='validation' else {f'perf_d{allocation}_{i}_{label}' for i,label in enumerate(ORDER)}
        if not path.exists():phases[stem]={'status':'MISSING','complete':False,'runs':[]};continue
        manifest=json.loads(old.read(path));seen=set();records=[]
        if manifest['phase']!=phase:raise ValueError('phase mismatch')
        if manifest['host']['sha256']!=host_build['generated']['single_load64_bench']:raise ValueError('host mismatch')
        old.read(ROOT/manifest['host']['path'],manifest['host']['sha256'])
        if set(manifest['binaries'])!=set(LABELS):raise ValueError('unexpected binaries')
        for label,spec in manifest['binaries'].items():
            if spec['sha256']!=expected_hashes[label] or (ROOT/spec['path']).resolve()!=binary_paths[label].resolve():raise ValueError('kernel mismatch')
            old.read(ROOT/spec['path'],spec['sha256'])
        for run in manifest['runs']:
            name=run['name'];label=run['label']
            if name not in expected or name in seen:raise ValueError('unexpected/duplicate process')
            seen.add(name)
            if label!=('refined' if phase=='validation' else name.rsplit('_',1)[1]):raise ValueError('wrong process label')
            if Path(run['command'][0]).resolve()!=(ROOT/manifest['host']['path']).resolve():raise ValueError('command host mismatch')
            if Path(old.option(run['command'],'binary','')).resolve()!=binary_paths[label].resolve():raise ValueError('command kernel mismatch')
            if phase=='performance' and int(old.option(run['command'],'dpus',0))!=allocation:raise ValueError('wrong allocation')
            artifacts={suffix:old.read(base/'runs'/(name+suffix),h) for suffix,h in run['artifacts'].items()}
            record={'name':name,'label':label,'returncode':run['returncode']}
            if run['returncode']==0:
                if '.log' not in artifacts or '.csv' not in artifacts:raise ValueError('missing artifact')
                rows,sig=old.timings(artifacts['.csv'],run,phase)
                record.update(measured_queries=len(rows),verified_outputs=sum(int(r['verified_outputs']) for r in rows))
                item={'name':name,'label':label,'rows':rows,'signature':sig,'dpus':int(rows[0]['nr_dpus'])}
                (perf if phase=='performance' else validation).append(item)
            else:record['failure_log']=artifacts.get('.log',b'').decode(errors='replace')[-2000:]
            records.append(record)
        if phase=='performance' and len({x['dpus'] for x in perf if x['name'] in expected})>1:raise ValueError('allocation changed')
        phases[stem]={'status':manifest['status'],'complete':manifest['status']=='COMPLETE' and seen==expected and all(r['returncode']==0 for r in records),
                      'runs':records,'missing_runs':sorted(expected-seen)}
    complete=all(p['complete'] for p in phases.values())
    failed=any(p['status']=='FAILED' or any(r['returncode'] for r in p['runs']) for p in phases.values())
    status='COMPLETE' if complete else 'FAILED' if failed else 'PARTIAL'
    perf_signatures={json.dumps(x['signature'],sort_keys=True) for x in perf}
    if len(perf_signatures)>1:raise ValueError('different matrix/query fingerprints in performance')
    checked={json.dumps(x['signature'],sort_keys=True) for x in validation if x['name'].startswith('val_full_')}
    if phases['validation']['complete'] and not perf_signatures.issubset(checked):raise ValueError('performance inputs lack full CPU validation')
    performance={};csv_rows=[]
    if not failed and phases['validation']['complete']:
        for dpus in sorted({x['dpus'] for x in perf}):
            labels={}
            for label in LABELS:
                selected=[x for x in perf if x['dpus']==dpus and x['label']==label]
                if not selected:continue
                rows=[r for x in selected for r in x['rows']]
                metrics={}
                for field in old.FIELDS:
                    mean=statistics.mean(float(r[field]) for r in rows)
                    pm=[statistics.mean(float(r[field]) for r in x['rows']) for x in selected]
                    metrics[field]={'mean':mean,'process_means':pm,'process_mean_range':[min(pm),max(pm)]}
                    if field in ['kernel_ms','total_ms']:metrics[field]['qps']=1000/mean
                labels[label]={'processes':len(selected),'measured_queries':len(rows),'measurements':metrics}
            comparisons={}
            if 'refined' in labels:
                for ref in ['control','banked']:
                    if ref not in labels:continue
                    comparisons[ref]={}
                    for field in ['kernel_ms','total_ms']:
                        before=labels[ref]['measurements'][field]['mean'];after=labels['refined']['measurements'][field]['mean']
                        comparisons[ref][field]={'speedup':before/after,'time_change_percent':100*(after/before-1),'qps_change_percent':100*(before/after-1)}
            performance[str(dpus)]={'labels':labels,'refined_vs':comparisons}
            for label,item in labels.items():
                m=item['measurements'];csv_rows.append({'nr_dpus':dpus,'label':label,'processes':item['processes'],'queries':item['measured_queries'],
                    'kernel_ms':m['kernel_ms']['mean'],'kernel_process_min_ms':m['kernel_ms']['process_mean_range'][0],
                    'kernel_process_max_ms':m['kernel_ms']['process_mean_range'][1],'total_ms':m['total_ms']['mean'],'qps':m['total_ms']['qps']})
    summary={'status':status,'phases':phases,'performance':performance,
        'cpu_checked_queries':sum(len(x['rows']) for x in validation),
        'cpu_checked_output_instances':sum(int(r['verified_outputs']) for x in validation for r in x['rows']),
        'performance_queries':sum(len(x['rows']) for x in perf),
        'performance_verified_output_instances':sum(int(r['verified_outputs']) for x in perf for r in x['rows']),
        'definitions':{'qps':'1000 / mean(total_ms)','kernel_timing':'synchronous launch stage',
          'total_timing':'pack+H2D+launch+D2H; excludes setup, warmup, validation and output vector copy',
          'ranges':'two opposite-order process means per label/allocation; not confidence intervals'},
        'input_sha256':dict(sorted(old.INPUT_HASHES.items()))}
    for name in ['summary.json','summary.csv']:
        path=base/name
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink!=1)):raise ValueError('unsafe summary output')
    (base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (base/'summary.csv').open('w',newline='') as f:
        fields=['nr_dpus','label','processes','queries','kernel_ms','kernel_process_min_ms','kernel_process_max_ms','total_ms','qps']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(csv_rows)
    print(status)
    for d,v in performance.items():
        print(d,json.dumps(v['refined_vs']))
if __name__=='__main__':main()
