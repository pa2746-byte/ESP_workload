"""GPU collection runtime embedded in the all-23 Colab notebook.

Run only against the notebook's extracted, hash-verified payload.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time

METRICS = ['sm__cycles_elapsed.avg', 'sm__cycles_active.avg']


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def locate(name):
    found=shutil.which(name)
    if found:return found
    import glob
    hits=sorted(p for pattern in ['/opt/nvidia/nsight-*/**/'+name,'/usr/local/cuda-11.8/**/'+name] for p in glob.glob(pattern,recursive=True) if Path(p).is_file())
    return hits[-1] if hits else None


def run(command, label, logs, cwd=None, stdin='', timeout=900):
    command=list(map(str,command));save(logs/(label+'.command.json'),command)
    try:
        result=subprocess.run(command,cwd=cwd,input=stdin,capture_output=True,text=True,timeout=timeout)
        code=result.returncode;output=result.stdout+'\n'+result.stderr
    except subprocess.TimeoutExpired as error:
        code=-1
        def decode(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
        output=decode(error.stdout)+'\n'+decode(error.stderr)+'\n'+str(error)
    except OSError as error:code=-1;output=str(error)
    (logs/(label+'.log')).write_text(output)
    print(label,'OK' if code==0 else f'FAILED ({code})',flush=True)
    if code:print(output[-1600:],flush=True)
    return code,output


def parse_cycles(path,case):
    rows=list(csv.reader(io.StringIO(path.read_text(errors='replace'))))
    header=next((i for i,row in enumerate(rows) if 'Metric Name' in row and 'Metric Value' in row),None)
    if header is None:return []
    names=rows[header];result=[]
    for row in rows[header+1:]:
        if len(row)!=len(names):continue
        data=dict(zip(names,row))
        if data.get('Metric Name') not in METRICS:continue
        value=float(data['Metric Value'].replace(',',''))
        if data.get('Metric Unit') not in {'cycle','cycles'} or not math.isfinite(value) or value<0:continue
        result.append(dict(workload=case,launch_id=data['ID'],kernel=data['Kernel Name'],metric=data['Metric Name'],unit='cycle',value=value))
    return result


def kernel_name_matches(expected, observed):
    if observed.startswith('_Z'):
        demangler = shutil.which('c++filt')
        if not demangler:
            return False
        observed = subprocess.run([demangler, '-n', observed], check=True,
                                  capture_output=True, text=True).stdout.strip()
    base = expected.split('<')[0].split('::')[-1]
    return bool(re.search(r'\b' + re.escape(base) + r'\s*(?:<|\(|$)', observed))


def validation_status(comparison):
    if comparison['cuda_runtime_errors']:
        return 'runtime_errors'
    if not comparison['launch_names_and_geometry_match']:
        return 'launch_mismatch'
    return 'launch_checks_passed'


def inspect_trace(db, reference):
    with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        tables={row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'CUPTI_ACTIVITY_KIND_KERNEL' not in tables:raise ValueError('Trace has no kernel table')
        strings=dict(conn.execute('SELECT id,value FROM StringIds'))
        kernels=[]
        for raw in conn.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start,correlationId'):
            row=dict(raw);row['kernel']=strings[row['demangledName']];row['duration_ns']=row['end']-row['start'];kernels.append(row)
        copies=[dict(row) for row in conn.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start,correlationId')] if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables else []
        kinds=dict(conn.execute('SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER')) if copies else {}
        for row in copies:row['duration_ns']=row['end']-row['start'];row['direction']=kinds[row['copyKind']]
        api_errors=[dict(row) for row in conn.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE returnValue!=0')] if 'CUPTI_ACTIVITY_KIND_RUNTIME' in tables else []
        for row in api_errors:row['api_name']=strings.get(row['nameId'], str(row['nameId']))
    expected=reference['launches'];count_match=len(kernels)==len(expected)
    checks=[]
    for source,actual in zip(expected,kernels):
        base=source['kernel'].split('<')[0].split('::')[-1]
        checks.append(dict(kernel_name_matches=kernel_name_matches(source['kernel'],actual['kernel']),
                           grid_matches=source['grid']==[actual['grid'+x] for x in 'XYZ'],
                           block_matches=source['block']==[actual['block'+x] for x in 'XYZ']))
    return dict(kernel_count=len(kernels),kernel_count_matches=count_match,
                launch_names_and_geometry_match=count_match and all(all(c.values()) for c in checks),
                per_launch_checks=checks,kernel_events=kernels,copy_events=copies,cuda_runtime_errors=api_errors,
                copy_footprints_verified=False,dependency_edges_verified=False,
                note='Checks launch sequence/names/geometry only. Kernel footprints, buffer dependencies, numerical correctness and simulator performance are not proven.')


def build_commands(plan, wd, build, nvcc, headers):
    defines=plan.get('compile_defines',{})
    flags=['-O3','-lineinfo','-std=c++14','-arch=sm_75','-ccbin','g++-11','-include',str(headers/'gpu_compat.h'),'-I'+str(headers)]
    flags += ['-I'+str(wd/d) for d in plan.get('include_directories',[])]
    flags += [f'-D{k}={v}' for k,v in defines.items() if k!='__CUDACC__']
    objects=[];commands=[]
    for index,unit in enumerate(plan.get('host_c_translation_units',[])):
        obj=build/f'host_{index}.o';objects.append(str(obj))
        cflags=['-O3','-std=gnu89' if plan.get('case')=='leukocyte' else '-std=gnu99','-Wno-implicit-function-declaration','-fopenmp','-I'+str(wd)]
        cflags += ['-I'+str(wd/d) for d in plan.get('include_directories',[])]
        cflags += [f'-D{k}={v}' for k,v in defines.items() if k!='__CUDACC__']
        commands.append(['gcc-11',*cflags,'-c',str(wd/unit),'-o',str(obj)])
    for index,unit in enumerate(plan['translation_units']):
        obj=build/f'cuda_{index}.o';objects.append(str(obj))
        commands.append([str(nvcc),*flags,'-c',str(wd/unit),'-o',str(obj)])
    commands.append([str(nvcc),*objects,'-Xcompiler','-fopenmp','-lcuda','-lm','-o',str(build/'capture_app')])
    return commands


def collect(payload, output, nvcc, cases=None):
    payload=Path(payload);output=Path(output);logs=output/'logs';logs.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((payload/'manifest.json').read_text())
    for relative,digest in manifest['sha256'].items():
        path=(payload/relative).resolve()
        if not path.is_relative_to(payload.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Payload changed: '+relative)
    # Copy immutable payload into evidence, then execute only fresh per-profiler workspaces.
    shutil.copytree(payload,output/'payload')
    nsys,ncu=locate('nsys'),locate('ncu')
    run(['nvidia-smi','-q'],'gpu_details',logs)
    for name,tool in [('nvcc',nvcc),('nsys',nsys),('ncu',ncu)]:
        if tool:run([str(tool),'--version'],name+'_version',logs)
    plans=manifest['workloads']
    if cases is not None:
        unknown=set(cases)-set(plans)
        if unknown:raise ValueError('Unknown workloads: '+str(sorted(unknown)))
        plans={case:plans[case] for case in cases}
    status={case:{'status':'pending'} for case in plans};cycles=[];denied=False
    def checkpoint():
        save(output/'status.json',status)
        with (output/'cycles.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['workload','launch_id','kernel','metric','unit','value']);writer.writeheader();writer.writerows(cycles)
    checkpoint()
    for case,plan in plans.items():
        s=status[case]=dict(status='running',built=False,plain_run_passed=False,trace_collected=False,cycles_measured=False,
                            matched_to_source_scenario=False,numerical_equivalence_established=False,source_graph_enriched=False,
                            validation_status='not_checked')
        checkpoint();start=time.monotonic()
        try:
            source=payload/'staged/cuda'/case;build=output/'build'/case;build.mkdir(parents=True)
            commands=build_commands(plan,source,build,nvcc,payload/'headers')
            save(build/'build_commands.json',commands)
            for index,command in enumerate(commands):
                code,_=run(command,f'{case}_build_{index}',logs,cwd=source)
                if code:raise RuntimeError('GPU build failed; inspect build logs')
            s['built']=True;s['arguments']=plan['arguments'];s['expected_kernel_count']=len(plan['launches'])
            def application(label):
                workspace=output/'execution'/case/label
                shutil.copytree(payload/'staged',workspace)
                # SRAD uses ../../../data from its original CUDA working directory.
                if case=='srad':
                    (workspace.parent/'data/srad').mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(workspace/'data/srad/image.pgm',workspace.parent/'data/srad/image.pgm')
                return workspace/'cuda'/case
            executable=[str(build/'capture_app'),*plan['arguments']]
            code,text=run(executable,case+'_plain',logs,cwd=application('plain'),stdin=plan.get('stdin',''))
            s['plain_returncode']=code
            s['required_stdout_passed']=all(marker in text for marker in plan.get('require_stdout',[]))
            if code or not s['required_stdout_passed']:raise RuntimeError('Plain GPU execution or required comparison marker failed')
            s['plain_run_passed']=True
            if nsys:
                prefix=output/case
                code,text=run([nsys,'profile','--trace=cuda','--sample=none','--cpuctxsw=none','--force-overwrite=true','-o',prefix,*executable],case+'_nsys',logs,cwd=application('nsys'),stdin=plan.get('stdin',''))
                s['nsys_returncode']=code
                s['nsys_required_stdout_passed']=all(marker in text for marker in plan.get('require_stdout',[]))
                report=prefix.with_suffix('.nsys-rep');db=prefix.with_suffix('.sqlite')
                if code==0 and report.exists():
                    exported,_=run([nsys,'export','--type=sqlite','--force-overwrite=true','--output',db,report],case+'_export',logs)
                    if exported==0 and db.exists():
                        comparison=inspect_trace(db,plan);save(output/(case+'_trace_comparison.json'),comparison)
                        s.update(trace_collected=comparison['kernel_count']>0 and s['nsys_required_stdout_passed'],observed_kernel_count=comparison['kernel_count'],
                                 kernel_count_matches=comparison['kernel_count_matches'],launch_names_and_geometry_match=comparison['launch_names_and_geometry_match'],
                                 cuda_runtime_error_count=len(comparison['cuda_runtime_errors']),
                                 validation_status=validation_status(comparison))
            else:s['trace_error']='Nsight Systems unavailable'
            if ncu and not denied:
                csv_path=output/(case+'_ncu.csv')
                code,text=run([ncu,'--metrics',','.join(METRICS),'--clock-control','none','--cache-control','none','--replay-mode','kernel','--csv','--page','details','--print-metric-name','name','--print-units','base','--log-file',csv_path,'--export',output/(case+'_cycles'),'--force-overwrite',*executable],case+'_ncu',logs,cwd=application('ncu'),stdin=plan.get('stdin',''),timeout=1800)
                s['ncu_returncode']=code
                s['ncu_required_stdout_passed']=all(marker in text for marker in plan.get('require_stdout',[]))
                raw=text+(csv_path.read_text(errors='replace') if csv_path.exists() else '')
                denied='ERR_NVGPUCTRPERM' in raw
                rows=parse_cycles(csv_path,case) if csv_path.exists() else []
                elapsed=[r for r in rows if r['metric']==METRICS[0]];active=[r for r in rows if r['metric']==METRICS[1]]
                observed=s.get('observed_kernel_count')
                s['cycles_measured']=code==0 and s['ncu_required_stdout_passed'] and not denied and bool(elapsed) and len(elapsed)==len(active) and len({r['launch_id'] for r in elapsed})==len(elapsed) and len({r['launch_id'] for r in active})==len(active) and {r['launch_id'] for r in elapsed}=={r['launch_id'] for r in active}
                s['cycle_launch_count']=len(elapsed)
                s['cycle_count_matches_systems']=observed is not None and len(elapsed)==observed
                s['cycle_count_matches_analyzer']=len(elapsed)==len(plan['launches'])
                if s['cycles_measured']:cycles.extend(rows)
                if denied:s['cycle_error']='Hardware-counter permission denied by host; no inferred cycles substituted'
                elif not s['cycles_measured']:s['cycle_error']='Incomplete or failed hardware-cycle capture; inspect logs'
            else:s['cycle_error']='Hardware-counter permission denied earlier; skipped' if denied else 'Nsight Compute unavailable'
            s['status']='complete' if s['trace_collected'] and s['cycles_measured'] else 'partial'
            s['scenario_notes']=plan['scenario_notes']
        except Exception as error:s.update(status='failed',error=str(error))
        finally:
            execution=output/'execution'/case
            if execution.exists():
                for phase in execution.iterdir():
                    if not phase.is_dir() or phase.name not in {'plain','nsys','ncu'}:continue
                    for file in phase.rglob('*'):
                        if not file.is_file():continue
                        relative=file.relative_to(phase);original=payload/'staged'/relative
                        if not original.exists() or hashlib.sha256(file.read_bytes()).digest()!=hashlib.sha256(original.read_bytes()).digest():
                            target=output/'application_outputs'/case/phase.name/relative
                            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
            s['elapsed_wall_seconds']=round(time.monotonic()-start,2);checkpoint();print(case,json.dumps(s),flush=True)
    save(output/'collection_summary.json',dict(workload_count=len(status),complete=sum(s['status']=='complete' for s in status.values()),
         partial=sum(s['status']=='partial' for s in status.values()),failed=sum(s['status']=='failed' for s in status.values()),
         scope='Collection completeness is separate from analyzer agreement and numerical correctness. See per-case comparison fields.',
         payload_manifest_sha256=hashlib.sha256((payload/'manifest.json').read_bytes()).hexdigest()))
    (output/'MEASUREMENT_SCOPE.md').write_text('''# Measurement scope

Per-kernel SM-average hardware cycles and Systems kernel/copy timestamps are separate profiler observations. No duration-to-cycle conversion. Neither is end-to-end application cycles. Counters may be denied in Colab; partial/failure statuses are retained.

Launch-name/count/geometry comparisons do not establish internal kernel footprints, copy/buffer correspondence, dependency-edge necessity, numerical correctness, or simulator performance. All matched/enriched flags remain false pending reviewed source/input/build and behavior checks. Some original AST cases use generated shape-matched inputs rather than evaluated numerical preparation. Sources, synthetic input definitions, build commands, configurations and analyzer references are in the payload.
''')
    return status
