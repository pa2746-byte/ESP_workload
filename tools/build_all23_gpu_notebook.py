#!/usr/bin/env python3
"""Build a self-contained Colab notebook from current final-run references."""
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native_input_fixtures import first_avi_frames
from tools.run_final_rodinia import AST,NATIVE


def revision():
    result=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
    if result.returncode==0:return result.stdout.strip()
    snapshot=ROOT/'SOURCE_SNAPSHOT.json'
    return json.loads(snapshot.read_text()).get('git_head') if snapshot.exists() else None


def build(staged, destination, analysis_dir=None):
    analysis_dir=Path(analysis_dir) if analysis_dir else ROOT/'final run'
    with tempfile.TemporaryDirectory(prefix='esp-colab-payload-') as temp:
        payload=Path(temp);base=payload/'staged';plans={}
        final=json.loads((analysis_dir/'summary.json').read_text())
        for case,record in final['workloads'].items():
            wd=base/'cuda'/case;wd.mkdir(parents=True)
            cfg=json.loads((analysis_dir/case/'scenario_config.json').read_text())
            meta_path=analysis_dir/case/record['metadata_file'];meta=json.loads(meta_path.read_text())
            native=case in NATIVE
            config_view=meta if native else meta['configured_analysis']
            src=staged/'cuda'/case if native or case=='dwt2d' else ROOT/'workloads/rodinia'/case
            for path in src.rglob('*'):
                if not path.is_file() or path.suffix not in {'.c','.cu','.cpp','.cc','.h','.hpp','.hh','.cuh','.txt','.dat','.bin','.fa'}:continue
                target=wd/path.relative_to(src);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
            if native:
                for fix in meta['source_corrections']:
                    path=base/fix['path'];before=path.read_bytes()
                    assert hashlib.sha256(before).hexdigest()==fix['before_sha256']
                    after=before.replace(fix['old'].encode(),fix['new'].encode())
                    assert hashlib.sha256(after).hexdigest()==fix['after_sha256'];path.write_bytes(after)
                for item in meta['input_fixtures']:
                    definition=item['definition'];target=base/item['path'];target.parent.mkdir(parents=True,exist_ok=True)
                    if definition['kind']=='avi_first_frames':data=first_avi_frames((staged/definition['source']).read_bytes(),definition['frames'],definition.get('width'))
                    elif definition['kind']=='literal':data=definition['text'].encode()
                    else:data=bytes.fromhex(definition['pattern_hex'])*definition['repeats']
                    assert hashlib.sha256(data).hexdigest()==item['sha256'];target.write_bytes(data)
                # Original model numerical inputs are actually consumed by Myocyte.
                if case=='myocyte':shutil.copytree(staged/'data/myocyte',base/'data/myocyte')
                for relative,digest in meta['source_and_input_sha256'].items():
                    path=base/relative
                    if path.exists():assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,relative
            elif case=='dwt2d':
                shutil.copytree(staged/'data/dwt2d',base/'data/dwt2d')
                assert hashlib.sha256((wd/'main.cu').read_bytes()).hexdigest()==meta['source_sha256']
            params=cfg.get('parameters',{})
            args=[str(params[x['parameter']]) if isinstance(x,dict) else str(x) for x in cfg.get('arguments',[])]
            notes=['Bounded scenario; numerical correctness and full analyzer/GPU equivalence require separate review.']
            if case in {'nn','gaussian','hotspot2d','hotspot3d','srad'}:notes.append('Synthetic numerical input or original generator; shape/operation comparison only, not identity with opaque analyzer host data.')
            if case=='nn':
                args=['filelist.txt','-r','5','-lat','30','-lng','90','-q']
                records=[]
                for i in range(513):records.append(f'record{i:06d}'.ljust(28)+f'{10+(i%70)*.5:5.1f}{40+(i%90)*.5:5.1f}'+' '*10+'\n')
                assert all(len(x)==49 for x in records)
                (wd/'records.txt').write_text(''.join(records));(wd/'filelist.txt').write_text('records.txt\n')
            if case=='gaussian':args=['-s','3','-q']
            if case in {'hotspot2d','hotspot3d'}:
                n=16*16 if case=='hotspot2d' else 64*64*3
                for name in ['temperature','power']:
                    values=[70+(i%23)*.1 if name=='temperature' else .1+(i%17)*.01 for i in range(n)]
                    content=''.join(f'{v:.6f}\n' for v in values)
                    (wd/(name+'.txt')).write_text(content)
            if case=='srad':
                target=base/'data/srad/image.pgm';target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text('P2\n458 502\n255\n'+''.join(f'{16+((row*17+col*13)%200)}\n' for row in range(502) for col in range(458)))
            if native:units=cfg['translation_units'];host=cfg.get('host_c_translation_units',[])
            elif case=='dwt2d':units=['main.cu','dwt.cu','components.cu','dwt_cuda/fdwt53.cu','dwt_cuda/fdwt97.cu','dwt_cuda/common.cu','dwt_cuda/rdwt97.cu','dwt_cuda/rdwt53.cu'];host=[]
            elif case=='backprop':units=['backprop_cuda.cu'];host=['backprop.c','facetrain.c','imagenet.c']
            elif case=='lud':units=['lud.cu','lud_kernel.cu'];host=['common.c']
            elif case in {'lavamd','btree','kmeans'}:
                host={'lavamd':['main.c','util/timer/timer.c','util/num/num.c'],'btree':['main.c','util/timer/timer.c','util/num/num.c'],'kmeans':['kmeans.c','cluster.c','kmeans_clustering.c','rmse.c']}[case]
                units={'lavamd':['kernel/kernel_gpu_cuda_wrapper.cu','util/device/device.cu'],'btree':['kernel/kernel_gpu_cuda_wrapper.cu','kernel/kernel_gpu_cuda_wrapper_2.cu','util/cuda/cuda.cu'],'kmeans':['kmeans_cuda.cu']}[case]
            else:units=[AST[case]];host=[]
            for unit in units+host:assert (wd/unit).exists(),(case,unit)
            if case=='btree':
                (wd/'configured_rand.c').write_text('/* Explicit analysis query random_values=[0]. */\nint rand(void){return 0;}\n');host.append('configured_rand.c');notes.append('Explicit zero-valued query random input implemented in configured_rand.c.')
            if case=='kmeans':
                p=wd/'kmeans_cuda.cu';before=p.read_text();after=before.replace('cudaSetDevice(1)','cudaSetDevice(0)')
                after=after.replace('cudaMemcpyToSymbol("c_clusters",clusters[0],nclusters*nfeatures*sizeof(float),0,cudaMemcpyHostToDevice);', 'if (cudaMemcpyToSymbol(c_clusters,clusters[0],nclusters*nfeatures*sizeof(float),0,cudaMemcpyHostToDevice) != cudaSuccess) { fprintf(stderr, "Cluster constant upload failed\\n"); exit(EXIT_FAILURE); }');p.write_text(after)
                if before!=after:notes.append('GPU compatibility: logical device 1 remapped to Colab device 0; source edit recorded in payload.')
            if case=='kmeans':
                args.append('-o')
                cfg={**cfg,'require_stdout':[*cfg.get('require_stdout',[]),'0: 2.00']}
            if case=='kmeans':notes.append('GPU compatibility: checked symbol-reference constant upload replaces unsupported string symbol lookup.')
            if native and case in {'heartwall','leukocyte'}:notes.append('Initialization/detection only; tracking not covered. Leukocyte zero-frame tracking diagnostics may print nan/inf.')
            for name,digest in cfg.get('input_files',{}).items():assert hashlib.sha256((wd/name).read_bytes()).hexdigest()==digest,(case,name)
            reference=payload/'analyzer_reference'/case;reference.mkdir(parents=True)
            for name in [record['graph_file'],record['metadata_file'],'scenario_config.json','run_status.json']:
                shutil.copyfile(analysis_dir/case/name,reference/name)
            plans[case]=dict(case=case,arguments=args,translation_units=units,host_c_translation_units=host,
                             include_directories=cfg.get('include_directories',[]),compile_defines=cfg.get('compile_defines',{}),
                             require_stdout=cfg.get('require_stdout',[]),stdin='\n' if case=='btree' else '',
                             launches=config_view['launches'],scenario_notes=notes)
        headers=payload/'headers';headers.mkdir()
        for name in ['helper_cuda.h','helper_timer.h','helper_string.h','exception.h']:
            shutil.copyfile(staged/'cuda/hybridsort'/name,headers/name)
        (headers/'gpu_compat.h').write_text('#pragma once\n#include <cuda_runtime.h>\n#include <cmath>\n#include <cstring>\n#include <cstdlib>\n#include <ctime>\n#define cudaThreadSynchronize cudaDeviceSynchronize\n#define cudaThreadExit cudaDeviceReset\n')
        shutil.copyfile(ROOT/'workloads/rodinia/LICENSE',payload/'RODINIA_LICENSE')
        runtime=(ROOT/'tools/capture_all23_gpu.py').read_text();(payload/'capture_all23_gpu.py').write_text(runtime)
        manifest=dict(schema_version=1,workloads=plans,git_head=revision(),
                      source='Embedded source/input snapshot; no remote branch fetch.',sha256={str(p.relative_to(payload)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(payload.rglob('*')) if p.is_file()})
        (payload/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        memory=io.BytesIO()
        with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(payload.rglob('*')):
                if p.is_file():z.write(p,str(p.relative_to(payload)))
        packed=memory.getvalue();encoded=base64.b64encode(packed).decode()
    def cell(kind,text):return dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True),**({'execution_count':None,'outputs':[]} if kind=='code' else {}))
    intro='''# Collect all 23 Rodinia GPU runs

1. Select **Runtime → Change runtime type → T4 GPU**.
2. **Run all**. Keep the Colab tab open; toolkit installation and profiling can take a while.
3. Download the final ZIP and return it for review.

This single notebook embeds all sources, small inputs, build recipes, and the final-run analyzer references. **No GitHub push, separate upload or Rodinia dataset download is needed.** CUDA 11.8 preserves the legacy texture APIs used by these sources. The notebook installs the toolkit only and retains Colab's driver.

It attempts all 23 workloads, runs each normally, collects a separate Nsight Systems trace and Nsight Compute cycle capture, and continues after individual failures. Missing tools/counter permissions are reported as partial collection, never invented measurements. These recipes have been statically checked locally; GPU execution of this new combined notebook has not yet been tested.

Inputs follow the bounded final-run configurations. Some original AST cases have opaque host preparation: their synthetic numerical inputs match sizes, not proven numerical state. Heartwall is initialization only; Leukocyte is cropped detection with zero subsequent tracking frames. Source corrections and build options are embedded. No analysis-only CUDA header or CPU emulation runtime is used to build the GPU executables.

The comparison checks kernel names/counts and grid/block geometry. It does **not** claim complete buffer-copy/dependency correspondence, numerical verification, or automatic source-graph enrichment. All matched/enriched flags remain false until reviewed.
'''
    setup='''from pathlib import Path
import base64, datetime, hashlib, io, json, os, re, shutil, subprocess, sys, zipfile
RUN=Path('/content/rodinia_all23')/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
RUN.mkdir(parents=True,exist_ok=False)
LOGS=RUN/'logs';LOGS.mkdir()
print('Evidence folder:',RUN)
'''
    unpack=f'''# Embedded, hash-pinned sources/inputs and analyzer references.
PAYLOAD_BASE64 = {encoded!r}
packed=base64.b64decode(PAYLOAD_BASE64)
assert hashlib.sha256(packed).hexdigest()=={hashlib.sha256(packed).hexdigest()!r}
PAYLOAD=RUN/'input_payload';PAYLOAD.mkdir()
with zipfile.ZipFile(io.BytesIO(packed)) as z:
    for info in z.infolist():
        target=(PAYLOAD/info.filename).resolve()
        assert target.is_relative_to(PAYLOAD.resolve()) and not info.is_dir()
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info))
manifest=json.loads((PAYLOAD/'manifest.json').read_text())
for name,digest in manifest['sha256'].items():
    assert hashlib.sha256((PAYLOAD/name).read_bytes()).hexdigest()==digest,name
sys.path.insert(0,str(PAYLOAD))
from capture_all23_gpu import run, locate, collect
assert len(manifest['workloads'])==23
print('Verified all 23 embedded scenarios:',', '.join(manifest['workloads']))
'''
    toolchain='''assert shutil.which('nvidia-smi'), 'Select a T4 GPU runtime, reconnect and rerun.'
code,_=run(['nvidia-smi'],'gpu',LOGS);assert code==0
code,cap=run(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],'gpu_capability',LOGS)
assert code==0 and cap.strip()=='7.5', 'Select T4 (compute capability 7.5) for these legacy CUDA 11.8 recipes.'
code,_=run(['apt-get','update','-qq'],'apt_update',LOGS,timeout=1800);assert code==0
code,_=run(['apt-get','install','-y','gcc-11','g++-11','make','curl','libgl1-mesa-dev','libglu1-mesa-dev','libglew-dev','freeglut3-dev'],'dependencies',LOGS,timeout=1800);assert code==0
CUDA=Path('/usr/local/cuda-11.8')
if not (CUDA/'bin/nvcc').exists():
    installer=Path('/content/cuda_11.8.0_520.61.05_linux.run')
    url='https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/'+installer.name
    code,_=run(['curl','-fL','--retry','3',url,'-o',installer],'cuda_download',LOGS,timeout=2400);assert code==0
    code,_=run(['sh',installer,'--silent','--toolkit','--override','--toolkitpath='+str(CUDA)],'cuda_install',LOGS,timeout=2400)
    for log in [Path('/var/log/cuda-installer.log')]:
        if log.exists():shutil.copyfile(log,LOGS/log.name)
    assert code==0 and (CUDA/'bin/nvcc').exists(), 'Toolkit installation failed. Download diagnostics using the final cell.'
os.environ['PATH']=str(CUDA/'bin')+':'+os.environ['PATH']
os.environ['LD_LIBRARY_PATH']=str(CUDA/'lib64')+':'+os.environ.get('LD_LIBRARY_PATH','')
for tool,prefix in [('nsys','nsight-systems'),('ncu','nsight-compute')]:
    if locate(tool):continue
    _,listing=run(['apt-cache','search','--names-only','^'+prefix],tool+'_packages',LOGS)
    names=[line.split(' - ')[0].strip() for line in listing.splitlines()]
    names=[name for name in names if re.fullmatch(re.escape(prefix)+r'(?:-cli)?(?:-\\d[\\d.]*)?',name)]
    if names:
        package=max(names,key=lambda name:tuple(map(int,re.findall(r'\\d+',name))) or (0,))
        run(['apt-get','install','-y',package],tool+'_install',LOGS,timeout=1800)
print('Collectors:',locate('nsys'),locate('ncu'))
'''
    capture='''# One case's failure does not prevent collection of the others.
OUTPUT=RUN/'results'
status=collect(PAYLOAD,OUTPUT,CUDA/'bin/nvcc')
print((OUTPUT/'collection_summary.json').read_text())
'''
    download='''# Run this cell manually even after a setup/capture error.
from google.colab import files
archive=RUN.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in RUN.rglob('*'):
        if p.is_file():
            # Keep source/input payload once, plus logs, reports and outputs.
            if 'execution' in p.relative_to(RUN).parts:continue
            z.write(p,str(p.relative_to(RUN)))
print('Download:',archive,'bytes:',archive.stat().st_size)
files.download(str(archive))
'''
    notes='''## Reading the results

- `results/status.json`: build, plain execution, trace, cycles, count/geometry checks, and explicit failure/partial reasons for every case.
- `results/collection_summary.json`: collection totals; collection success is separate from analyzer agreement.
- `results/*_trace_comparison.json`: observed launches/copies and per-launch name/geometry checks against the embedded analyzer reference.
- `results/cycles.csv`: measured `sm__cycles_elapsed.avg` and `sm__cycles_active.avg` rows. These are per-kernel SM averages, not whole-application cycles.
- `results/logs/`: exact commands and stdout/stderr for each phase.
- `results/payload/`: exact sources, inputs, recipes, hashes, configurations and analyzer JSONs used for comparison.

Systems and Compute are separate profiler runs. No timestamp-to-cycle conversion or automatic per-transfer-node timing assignment occurs. Hardware-counter denial (`ERR_NVGPUCTRPERM`) is retained; remaining Systems captures still run. Plain execution success and comparison markers are not comprehensive GPU numerical validation.

Toolkit setup follows [NVIDIA's CUDA 11.8 Linux installation guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/). Profiling semantics are documented in the [Nsight Compute CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) and [profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).
'''
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={'colab':{'name':'rodinia_all23_gpu.ipynb','provenance':[]},'accelerator':'GPU','kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=[cell('markdown',intro),cell('code',setup),cell('code',unpack),cell('code',toolchain),cell('code',capture),cell('markdown',notes),cell('code',download)])
    for index,c in enumerate(notebook['cells']):
        c['id']=f'all23-{index}'
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell_{index}','exec')
    destination.write_text(json.dumps(notebook,indent=1)+'\n')
    print('Notebook:',destination,'payload bytes:',len(packed),'notebook bytes:',destination.stat().st_size)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--staged-dir',type=Path,required=True);p.add_argument('--out',type=Path,default=ROOT/'notebooks/rodinia_all23_gpu.ipynb');p.add_argument('--analysis-dir',type=Path);a=p.parse_args();build(a.staged_dir,a.out,a.analysis_dir)
