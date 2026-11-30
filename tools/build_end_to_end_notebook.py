#!/usr/bin/env python3
"""Embed source-only analyzer inputs and the complete 23-workload rerun workflow."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native_input_fixtures import first_avi_frames
from tools.prepare_remaining_source_cases import CASES

TOOLS=['run_final_rodinia.py','analyze_native_source.py','analyze_captured_source_case.py',
       'prepare_remaining_source_cases.py','render_source_graphs.py','build_all23_gpu_notebook.py',
       'capture_all23_gpu.py','build_final_graphs.py','end_to_end_rodinia.py']


def snapshot(staged):
    staged=Path(staged);files={};derivations=[]
    for path in ROOT.glob('*.py'):
        files['repo/'+path.name]=path.read_bytes()
    for name in TOOLS:files['repo/tools/'+name]=(ROOT/'tools'/name).read_bytes()
    for directory in ['source_analysis','workloads']:
        for path in (ROOT/directory).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.name=='.DS_Store':continue
            if path.suffix in {'.zip','.pyc','.png','.svg','.pdf','.ipynb'}:continue
            files['repo/'+str(path.relative_to(ROOT))]=path.read_bytes()
    for case in CASES:
        scenario=json.loads((staged/'scenarios'/(case+'.json')).read_text())
        for relative,digest in scenario['source_and_input_sha256'].items():
            data=(staged/relative).read_bytes()
            if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Original staging changed: '+relative)
            if relative.endswith('.avi'):
                compact=first_avi_frames(data,1)
                config=json.loads((ROOT/'workloads/rodinia'/case/'native_analysis.json').read_text())
                for fixture in config['input_fixtures']:
                    if fixture.get('source')==relative:
                        original=first_avi_frames(data,fixture['frames'],fixture.get('width'))
                        derived=first_avi_frames(compact,fixture['frames'],fixture.get('width'))
                        if original!=derived:raise ValueError('Compact input changed consumed fixture')
                        reference=json.loads((ROOT/'final graphs'/case/'metadata.json').read_text())
                        expected=next(f['sha256'] for f in reference['input_fixtures'] if f['path']==fixture['path'])
                        if hashlib.sha256(derived).hexdigest()!=expected:raise ValueError('Consumed fixture changed from reviewed final scenario')
                derivation=dict(path=relative,original_sha256=digest,derived_sha256=hashlib.sha256(compact).hexdigest(),
                    original_archive_sha256=scenario['archive_sha256'],method='first_avi_frames(original,1); no pixel changes',
                    consumed_fixture_bytes_verified_identical=True)
                scenario.setdefault('input_derivations',[]).append(derivation);derivations.append(derivation)
                scenario['source_and_input_sha256'][relative]=derivation['derived_sha256'];data=compact
                scenario['scope']='Captured sources with a derived one-frame AVI; consumed bounded fixture verified identical to full original input.'
            files['staged/'+relative]=data
        encoded=(json.dumps(scenario,indent=2)+'\n').encode()
        files['staged/scenarios/'+case+'.json']=encoded
        files['repo/workloads/rodinia/captured_scenarios/'+case+'.json']=encoded
    manifest=dict(schema_version=1,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_head_is_base_revision=True,
        scope='Exact embedded source snapshot identified by file hashes; graphs and profiler results are generated fresh, not embedded.',
        input_derivations=derivations,sha256={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
    files['repo/SOURCE_SNAPSHOT.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as bundle:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            bundle.writestr(info,data)
    return memory.getvalue()


def cell(kind,text,index):
    return dict(cell_type=kind,id=f'final-{index}',metadata={},source=text.splitlines(keepends=True),
                **({'execution_count':None,'outputs':[]} if kind=='code' else {}))


def build(staged,destination):
    packed=snapshot(staged)
    # Keep the known CUDA 11.8/T4 installation recipe shared with the capture notebook.
    previous=json.loads((ROOT/'notebooks/rodinia_all23_gpu.ipynb').read_text())
    toolchain=''.join(previous['cells'][3]['source'])
    toolchain=toolchain.replace("'gcc-11','g++-11','make'", "'gcc-11','g++-11','clang','llvm','libclang-rt-dev','graphviz','make'")
    intro='''# Rodinia: source analysis → GPU capture → final graphs

Select **Runtime → Change runtime type → T4 GPU**, then **Run all**. No local
checkout, previous result ZIP, source upload, or GitHub authentication is needed.
The notebook embeds a hash-verified source snapshot and bounded inputs. It runs
all 23 analyzer scenarios first, then fresh GPU builds/execution and Nsight
Systems/Compute captures, then packages the newly generated DAGs and evidence.
The last cell downloads the results and diagnostics, including on failure.

Use the documented T4/CUDA 11.8 environment for these legacy sources. Setup
requires internet and may take several minutes; analysis and profiling take
additional time. GPU counters depend on runtime permissions. Missing counters,
analyzer errors, numerical comparison failures and runtime/launch mismatches
prevent a successful final package; diagnostics remain downloadable.

These are explicit small scenarios, not arbitrary-input Rodinia support. Heartwall
is initialization only; Leukocyte is cropped first-frame detection with no
tracking. The two AVI inputs retain only their consumed first frame, with recorded
derivation hashes and verified identical bounded fixtures. Selected host
numerical preparation is abstracted. Native analysis uses CPU instrumentation,
not GPU numerical emulation. Huffman uses the T4's measured SM count in its source
analysis; K-means uses the corrected, checked constant-memory upload.

GPU observations are associated per kernel through launch checks and kept in
sidecars. They are not assigned to individual logical transfer nodes and do not
establish internal footprints, every dependency edge, general numerical
correctness or simulator performance.
'''
    setup='''from pathlib import Path
import base64, datetime, hashlib, io, json, os, re, shutil, subprocess, sys, zipfile
RUN=Path('/content/rodinia_end_to_end')/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
RUN.mkdir(parents=True,exist_ok=False)
LOGS=RUN/'logs';LOGS.mkdir()
print('New run:',RUN)
'''
    unpack=f'''SNAPSHOT_BASE64 = {base64.b64encode(packed).decode()!r}
packed=base64.b64decode(SNAPSHOT_BASE64)
assert hashlib.sha256(packed).hexdigest()=={hashlib.sha256(packed).hexdigest()!r}, 'Snapshot digest mismatch'
(RUN/'source_snapshot.zip').write_bytes(packed)
SNAPSHOT=RUN/'source_snapshot';SNAPSHOT.mkdir()
with zipfile.ZipFile(io.BytesIO(packed)) as bundle:
    manifest=json.loads(bundle.read('repo/SOURCE_SNAPSHOT.json'))
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256(bundle.read(name)).hexdigest()==digest,name
    for info in bundle.infolist():
        target=(SNAPSHOT/info.filename).resolve()
        assert target.is_relative_to(SNAPSHOT.resolve()) and not info.is_dir()
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(bundle.read(info))
REPO=SNAPSHOT/'repo';STAGED=SNAPSHOT/'staged'
sys.path.insert(0,str(REPO))
from tools.capture_all23_gpu import run, locate, collect
from tools.end_to_end_rodinia import prepare_gpu_payload, archive_capture
from tools.build_final_graphs import build as combine_graphs
print('Verified source files:',len(manifest['sha256']))
print('No precomputed simulator graphs embedded.')
'''
    analyze='''# This stage reads source/configuration/fixtures only. No GPU trace exists yet.
import torch
SM_COUNT=torch.cuda.get_device_properties(0).multi_processor_count
assert SM_COUNT==40, 'Expected the documented T4 GPU configuration.'
ANALYSIS=RUN/'analysis'
code,_=run([sys.executable,'-B',REPO/'tools/run_final_rodinia.py',
    '--staged-dir',STAGED,'--out-dir',ANALYSIS,'--workers','2',
    '--device-multiprocessor-count',str(SM_COUNT)],'analyzer_all23',LOGS,cwd=REPO,timeout=7200)
assert code==0, 'Source analysis failed; inspect/download logs. GPU references will not use old graphs.'
summary=json.loads((ANALYSIS/'summary.json').read_text())
assert summary['completed']==23 and summary['status']=='complete'
print('Fresh source analyses:',summary['completed'])
'''
    payload='''PAYLOAD=RUN/'input_payload'
manifest=prepare_gpu_payload(STAGED,ANALYSIS,PAYLOAD)
assert len(manifest['workloads'])==23
print('Fresh analyzer outputs are now the GPU comparison references.')
'''
    capture='''OUTPUT=RUN/'results'
status=collect(PAYLOAD,OUTPUT,CUDA/'bin/nvcc')
print((OUTPUT/'collection_summary.json').read_text())
print('Launch validation:',{case:value.get('validation_status') for case,value in status.items()})
'''
    combine='''CAPTURE_ARCHIVE=archive_capture(PAYLOAD,OUTPUT,RUN/'gpu_capture.zip')
FINAL=RUN/'final graphs'
# No retry ZIP, old Huffman graph, or historical render cache is used.
combine_graphs(CAPTURE_ARCHIVE,None,None,FINAL,render_cache=ANALYSIS)
final_summary=json.loads((FINAL/'summary.json').read_text())
assert final_summary['workload_count']==23
print('Completed final graphs:',FINAL)
'''
    preview='''from IPython.display import display, Image, FileLink
if 'FINAL' in globals() and (FINAL/'summary.json').exists():
    display(Image(filename=str(FINAL/'nn/graphs/graph.png')))
    print('Each workload has graph.json, PNG/SVG/DOT, metadata, and GPU measurement sidecars.')
    display(FileLink(str(FINAL/'README.md')))
else:
    print('No complete final package. Download diagnostics from the next cell.')
'''
    download='''# Run manually after any failed stage to retrieve diagnostics too.
from google.colab import files
if 'PAYLOAD' in globals() and 'OUTPUT' in globals() and PAYLOAD.exists() and OUTPUT.exists():
    if not (RUN/'gpu_capture.zip').exists():
        archive_capture(PAYLOAD,OUTPUT,RUN/'gpu_capture.zip')
archive=RUN.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
    for path in RUN.rglob('*'):
        if not path.is_file():continue
        relative=path.relative_to(RUN)
        # Immutable source/input snapshots and raw capture are already ZIPs.
        if relative.parts[0] in {'source_snapshot','input_payload','results'}:continue
        if '__pycache__' in relative.parts:continue
        bundle.write(path,str(relative))
print('Download:',archive)
files.download(str(archive))
'''
    parts=[('markdown',intro),('code',setup),('code',unpack),('markdown','## Install the T4/CUDA 11.8 and CPU analysis tools\n'),('code',toolchain),('markdown','## 1. Run the analyzer on all 23 sources\n'),('code',analyze),('markdown','## 2. Build the fresh GPU recipes and profile all 23 workloads\n'),('code',payload),('code',capture),('markdown','## 3. Combine checked measurements with the new graphs\n'),('code',combine),('code',preview),('markdown','## Download results or failure diagnostics\n'),('code',download)]
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':destination.name,'provenance':[]},'accelerator':'GPU','kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[cell(kind,text,index) for index,(kind,text) in enumerate(parts)])
    for index,c in enumerate(notebook['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell_{index}','exec')
    destination.write_text(json.dumps(notebook,indent=1)+'\n')
    print('Notebook:',destination,'embedded ZIP bytes:',len(packed),'notebook bytes:',destination.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--staged-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'notebooks/rodinia_end_to_end.ipynb')
    args=p.parse_args();build(args.staged_dir,args.out)
