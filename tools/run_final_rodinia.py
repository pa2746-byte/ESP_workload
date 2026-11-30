#!/usr/bin/env python3
"""Fresh bounded runs of all 23 configured Rodinia source scenarios."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.render_source_graphs import render

AST = {
    'backprop':'backprop_cuda.cu', 'bfs':'bfs.cu', 'btree':'main.c',
    'cfd':'euler3d.cu', 'gaussian':'gaussian.cu', 'hotspot2d':'hotspot.cu',
    'hotspot3d':'3D.cu', 'kmeans':'kmeans_cuda.cu', 'lavamd':'main.c',
    'lud':'analysis_unit.cu', 'nn':'nn_cuda.cu', 'nw':'needle.cu',
    'particlefilter':'ex_particle_CUDA_naive_seq.cu', 'pathfinder':'pathfinder.cu',
    'srad':'main.cu',
}
NATIVE = ('myocyte','streamcluster','mummergpu','heartwall','huffman','hybridsort','leukocyte')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',type=Path,default=ROOT/'final run')
    parser.add_argument('--staged-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--device-multiprocessor-count',type=int,default=1)
    parser.add_argument('--cases',nargs='+',choices=sorted([*AST,'dwt2d',*NATIVE]))
    args=parser.parse_args()
    cases=sorted(set(args.cases or [*AST,'dwt2d',*NATIVE]))
    if not 1 <= args.device_multiprocessor_count <= 1024:parser.error('SM count must be in 1..1024')
    out=args.out_dir.resolve()
    if out.exists():parser.error('Use a fresh output directory; refusing to mix runs')
    if args.workers<1 or args.workers>4:parser.error('Use between 1 and 4 workers')
    out.mkdir(parents=True)
    started=datetime.now(timezone.utc).isoformat()
    modules=list(ROOT.glob('cuda_*model.py'))+[ROOT/'source_region_graph.py',ROOT/'native_input_fixtures.py',ROOT/'export_workload_transfers.py',Path(__file__).resolve()]
    modules+=list((ROOT/'source_analysis').rglob('*.h'))+list((ROOT/'source_analysis').rglob('*.hpp'))
    backend={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(modules))}
    save(out/'analyzer_snapshot.json',backend)
    def git_info(*arguments):
        result=subprocess.run(['git',*arguments],cwd=ROOT,capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    summary=dict(started_utc=started,scope='All 23 configured bounded source scenarios; not arbitrary CUDA support',
                 gpu_runs_performed=False,gpu_measurements_attached=False,
                 git_head=git_info('rev-parse','HEAD'),
                 source_snapshot_sha256=sha(ROOT/'SOURCE_SNAPSHOT.json') if (ROOT/'SOURCE_SNAPSHOT.json').exists() else None,
                 git_status_at_start=git_info('status','--short'),
                 compiler=subprocess.check_output(['clang++','--version'],text=True).splitlines()[0],
                 workloads={})
    for case in cases:
        summary['workloads'][case]={'status':'pending'}
    def publish():save(out/'summary.json',summary)
    publish()
    def run_case(case):
        directory=out/case;directory.mkdir()
        native=case in NATIVE
        config=ROOT/'workloads/rodinia'/case/('native_analysis.json' if native else 'analysis.json')
        config_data=json.loads(config.read_text())
        if case=='huffman':config_data['device_multiprocessor_count']=args.device_multiprocessor_count
        save(directory/'scenario_config.json',config_data)
        config=directory/'scenario_config.json' if native else config
        if native:
            command=[sys.executable,str(ROOT/'tools/analyze_native_source.py'),'--config',str(config),'--staged-dir',str(args.staged_dir.resolve()),'--out-dir',str(directory)]
            stem='source'
        elif case=='dwt2d':
            command=[sys.executable,str(ROOT/'tools/analyze_captured_source_case.py'),'--case',case,'--staged-dir',str(args.staged_dir.resolve()),'--out-dir',str(directory)]
            stem='main'
        else:
            command=[sys.executable,str(ROOT/'export_workload_transfers.py'),'--source',str(ROOT/'workloads/rodinia'/case/AST[case]),'--analysis-config',str(config),'--out-dir',str(directory)]
            stem=Path(AST[case]).stem
        info=dict(status='running',backend='native_source_execution' if native else 'configured_ast',
                  command=command,configuration_sha256=sha(directory/'scenario_config.json'),started_utc=datetime.now(timezone.utc).isoformat())
        save(directory/'run_status.json',info)
        try:
            with (directory/'analyzer_stdout.log').open('w') as stdout,(directory/'analyzer_stderr.log').open('w') as stderr:
                result=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=900)
            info['returncode']=result.returncode
            if result.returncode:raise RuntimeError('Analyzer failed; see analyzer_stderr.log')
            graph_path=directory/f'{stem}_simulator.json';metadata_path=directory/f'{stem}_metadata.json'
            graph=json.loads(graph_path.read_text());metadata=json.loads(metadata_path.read_text())
            nodes=graph['nodes'];edges=graph['edges']
            ids={n['id'] for n in nodes}
            assert len(ids)==len(nodes)
            assert all(e['source'] in ids and e['target'] in ids and e['source']<e['target'] for e in edges)
            assert all(n['vol']>0 for n in nodes)
            launches=metadata['launches'] if native else metadata['configured_analysis']['launches']
            info.update(status='complete',launches=len(launches),nodes=len(nodes),edges=len(edges),
                        graph_file=graph_path.name,metadata_file=metadata_path.name,
                        graph_sha256=sha(graph_path),metadata_sha256=sha(metadata_path))
            try:
                render(case,str(directory),graph_path.name)
                info['render_status']='complete'
            except Exception as error:
                info['render_status']='failed';info['render_error']=str(error)
        except Exception as error:
            info.update(status='failed',error=str(error))
        info['finished_utc']=datetime.now(timezone.utc).isoformat()
        save(directory/'run_status.json',info)
        return case,info
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_case,case):case for case in summary['workloads']}
        for task in as_completed(pending):
            case,info=task.result();summary['workloads'][case]=info;publish()
            print(case,info['status'],f"{info.get('launches','?')} launches / {info.get('nodes','?')} nodes / {info.get('edges','?')} edges",flush=True)
    changed=[name for name,digest in backend.items() if sha(ROOT/name)!=digest]
    summary['backend_unchanged']=not changed
    summary['backend_changed_files']=changed
    summary['finished_utc']=datetime.now(timezone.utc).isoformat()
    summary['completed']=sum(x['status']=='complete' for x in summary['workloads'].values())
    summary['failed']=len(cases)-summary['completed']
    summary['status']='complete' if summary['completed']==len(cases) and not changed else 'incomplete'
    publish()
    return 0 if summary['status']=='complete' else 1


if __name__=='__main__':sys.exit(main())
