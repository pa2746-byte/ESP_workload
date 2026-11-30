#!/usr/bin/env python3
"""Package 23 analyzer DAGs with separately measured, launch-checked GPU evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.capture_all23_gpu import inspect_trace, kernel_name_matches, parse_cycles, validation_status
from tools.render_source_graphs import render


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def verified_manifest(bundle):
    manifest=json.loads(bundle.read('input_payload/manifest.json'))
    for name, digest in manifest['sha256'].items():
        if sha(bundle.read('input_payload/'+name)) != digest:
            raise ValueError('Payload hash mismatch: '+name)
    summary=json.loads(bundle.read('results/collection_summary.json'))
    if sha(bundle.read('input_payload/manifest.json')) != summary['payload_manifest_sha256']:
        raise ValueError('Collection manifest hash mismatch')
    return manifest


def build(archive, retry, huffman_reference, destination, render_cache=None):
    destination=destination.resolve()
    if destination.exists():raise ValueError('Use a fresh destination directory')
    archive_hash=sha(archive.read_bytes());retry_hash=sha(retry.read_bytes()) if retry else archive_hash
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(retry or archive) as corrected, tempfile.TemporaryDirectory(prefix='esp-final-graphs-') as temp:
        manifests=[verified_manifest(original), verified_manifest(corrected)]
        if len(manifests[0]['workloads']) != 23 or (retry is not None and set(manifests[1]['workloads']) != {'kmeans'}):
            raise ValueError('Expected all-23 original capture and K-means-only retry')
        staging=Path(temp)/'final graphs';staging.mkdir()
        summary={}
        for case in sorted(manifests[0]['workloads']):
            bundle=corrected if case=='kmeans' else original
            manifest=manifests[1] if case=='kmeans' else manifests[0]
            plan=manifest['workloads'][case]
            folder=staging/case;folder.mkdir()
            prefix='input_payload/analyzer_reference/'+case+'/'
            graph_name=next(n for n in bundle.namelist() if n.startswith(prefix) and n.endswith('_simulator.json'))
            metadata_name=next(n for n in bundle.namelist() if n.startswith(prefix) and n.endswith('_metadata.json'))
            graph_bytes=bundle.read(graph_name);metadata_bytes=bundle.read(metadata_name)
            config_bytes=bundle.read(prefix+'scenario_config.json')
            metadata=json.loads(metadata_bytes)
            if case=='huffman' and huffman_reference:
                def reference_file(original, packaged):
                    path=huffman_reference/original
                    return path if path.exists() else huffman_reference/packaged
                fresh=json.loads(reference_file('source_metadata.json','metadata.json').read_text())
                embedded_config=json.loads(config_bytes)
                fresh_config=dict(fresh['configuration']);fresh_config.pop('device_multiprocessor_count',None)
                if fresh_config != embedded_config:raise ValueError('Unexpected Huffman scenario change')
                if json.loads(reference_file('source_simulator.json','graph.json').read_text()) != json.loads(graph_bytes):
                    raise ValueError('Huffman reanalysis changed graph; review required')
                if json.loads(reference_file('status.json','analyzer_status.json').read_text())['status']!='complete':
                    raise ValueError('Incomplete Huffman source reanalysis')
                metadata_bytes=reference_file('source_metadata.json','metadata.json').read_bytes();metadata=fresh
                config_bytes=(huffman_reference/'scenario_config.json').read_bytes()
                shutil.copyfile(reference_file('status.json','analyzer_status.json'),folder/'analyzer_status.json')
                for name in ['stdout.log','stderr.log','build.log']:
                    shutil.copyfile(reference_file(name,'analyzer_'+name),folder/('analyzer_'+name))
            else:
                (folder/'analyzer_status.json').write_bytes(bundle.read(prefix+'run_status.json'))
            (folder/'graph.json').write_bytes(graph_bytes)
            (folder/'metadata.json').write_bytes(metadata_bytes)
            (folder/'scenario_config.json').write_bytes(config_bytes)
            view=metadata if 'launches' in metadata else metadata['configured_analysis']
            db=Path(temp)/(case+'.sqlite');db.write_bytes(bundle.read('results/'+case+'.sqlite'))
            comparison=inspect_trace(db,{**plan,'launches':view['launches']})
            if validation_status(comparison) != 'launch_checks_passed':
                raise ValueError(case+': trace validation failed')
            status=json.loads(bundle.read('results/status.json'))[case]
            if status['status']!='complete' or not status['required_stdout_passed']:
                raise ValueError(case+': incomplete capture')
            csv_path=folder/'ncu.csv';csv_path.write_bytes(bundle.read('results/'+case+'_ncu.csv'))
            rows=parse_cycles(csv_path,case);by_launch={}
            for row in rows:
                record=by_launch.setdefault(row['launch_id'],dict(kernel=row['kernel'],metrics={}))
                if record['kernel'] != row['kernel'] or row['metric'] in record['metrics']:
                    raise ValueError(case+': ambiguous cycle data')
                record['metrics'][row['metric']]=row['value']
            measured=sorted(by_launch.items(),key=lambda item:int(item[0]))
            if len(measured)!=len(view['launches']):raise ValueError(case+': cycle count mismatch')
            compute=[]
            for index, ((launch_id,record),expected) in enumerate(zip(measured,view['launches'])):
                if not kernel_name_matches(expected['kernel'],record['kernel']) or set(record['metrics']) != {'sm__cycles_elapsed.avg','sm__cycles_active.avg'}:
                    raise ValueError(case+': cycle launch mismatch')
                compute.append(dict(sequence_index=index,profiler_launch_id=launch_id,**record))
            save(folder/'trace_comparison.json',comparison)
            save(folder/'capture_status.json',status)
            for phase in ['plain','nsys','ncu']:
                name='results/logs/'+case+'_'+phase+'.log'
                if name in bundle.namelist():(folder/(phase+'.log')).write_bytes(bundle.read(name))
            evidence=dict(schema_version=1,workload=case,archive_sha256=retry_hash if case=='kmeans' else archive_hash,
                archive_name=retry.name if case=='kmeans' and retry else archive.name,
                analyzer_graph_sha256=sha(graph_bytes),analyzer_metadata_sha256=sha(metadata_bytes),
                capture_manifest_sha256=sha(bundle.read('input_payload/manifest.json')),
                launch_checks_passed=True,cuda_runtime_error_count=0,
                systems_observations=[dict(sequence_index=i,kernel=e['kernel'],duration_ns=e['duration_ns'],
                    grid=[e['grid'+x] for x in 'XYZ'],block=[e['block'+x] for x in 'XYZ']) for i,e in enumerate(comparison['kernel_events'])],
                compute_observations=compute,compute_launch_sequence_names_match=True,
                profiler_runs_are_separate=True,physical_copy_events_file='trace_comparison.json',
                full_source_scenario_equivalence_established=False,copy_footprints_verified=False,
                dependency_edges_verified=False,per_transfer_node_timing_assigned=False,
                scope='Per-kernel observations associated by checked sequence and names. Not timings of logical transfer nodes, full numerical validation, or simulator performance.')
            save(folder/'gpu_measurements.json',evidence)
            save(folder/'combined.json',dict(schema_version=1,workload=case,analyzer_graph='graph.json',
                analyzer_metadata='metadata.json',gpu_measurements='gpu_measurements.json',
                relationship='Launch-checked evidence sidecar; graph nodes and edges unchanged.'))
            cached=False
            if render_cache:
                source=render_cache/case
                manifest_path=source/'graphs/render_manifest.json'
                if manifest_path.exists():
                    cached_manifest=json.loads(manifest_path.read_text())
                    if cached_manifest['source_sha256']==sha(graph_bytes):
                        out=folder/'graphs';out.mkdir()
                        for suffix in ['png','svg','dot']:
                            image=source/'graphs'/Path(cached_manifest['source_file']).with_suffix('.'+suffix).name
                            shutil.copyfile(image,out/('graph.'+suffix))
                        cached_manifest['source_file']='graph.json';save(out/'render_manifest.json',cached_manifest)
                        cached=True
            if not cached:render(case,str(folder),'graph.json')
            graph=json.loads(graph_bytes)
            summary[case]=dict(nodes=len(graph['nodes']),edges=len(graph['edges']),launches=len(view['launches']),
                launch_checks_passed=True,cuda_runtime_errors=0,capture='corrected_retry' if case=='kmeans' and retry else 'original',
                huffman_device_multiprocessor_count=json.loads(config_bytes).get('device_multiprocessor_count') if case=='huffman' else None)
            print(case,'packaged',flush=True)
        save(staging/'summary.json',dict(workloads=summary,workload_count=23,
            original_archive_sha256=archive_hash,kmeans_retry_archive_sha256=retry_hash if retry else None))
        provenance=('K-means uses the corrected retry. Huffman uses a new 40-SM source analysis with an unchanged DAG.'
                    if retry else 'Every analyzer reference and GPU capture was regenerated in this run.')
        command=(' --retry KMEANS_RETRY.zip --huffman-reference "final graphs/huffman"' if retry else '')
        (staging/'README.md').write_text(f'''# Final graphs — 23 Rodinia workloads

Each workload folder contains its logical transfer DAG (`graph.json`), analyzer
metadata/configuration, PNG/SVG/DOT rendering, and measured GPU evidence.
Open `graphs/graph.svg` to zoom into every node. `combined.json` links the graph
and its GPU measurement sidecar.

All 23 pass kernel count/name/geometry checks with zero captured CUDA runtime
errors. {provenance}
Bounded input, host-preparation and stream-projection limits remain explicit in metadata.

GPU durations (Systems) and SM-average cycles (Compute) come from separate runs.
They are recorded per kernel in `gpu_measurements.json`, with checked sequence
and name correspondence. They are not assigned to each logical transfer node.
Graphs retain their original simulator schema. Full source/input equivalence,
internal footprints, dependency-edge necessity, general numerical correctness
and simulator performance are not established by these launch checks.

Reproduce with `python3 tools/build_final_graphs.py --archive GPU_CAPTURE.zip{command} --out NEW_FOLDER`.
The original ZIPs remain the raw evidence; their hashes are in `summary.json`.
The optional `--render-cache ANALYSIS_FOLDER` reuses existing graph renderings only
when their input graph hash matches. Without a cache, Graphviz renders the DAGs.
''')
        hashes={str(p.relative_to(staging)):sha(p.read_bytes()) for p in sorted(staging.rglob('*')) if p.is_file()}
        save(staging/'manifest.json',dict(sha256=hashes))
        shutil.copytree(staging,destination)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--retry',type=Path)
    parser.add_argument('--huffman-reference',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'final graphs')
    parser.add_argument('--render-cache',type=Path)
    args=parser.parse_args()
    build(args.archive,args.retry,args.huffman_reference,args.out,args.render_cache)
