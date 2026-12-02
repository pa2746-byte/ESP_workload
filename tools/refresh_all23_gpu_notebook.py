#!/usr/bin/env python3
"""Refresh an existing embedded snapshot without fetching or changing its inputs."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def refresh(source, destination, cases=None):
    notebook = json.loads(source.read_text())
    cell = notebook['cells'][2]
    text = ''.join(cell['source'])
    encoded = re.search(r"PAYLOAD_BASE64 = '([^']+)'", text).group(1)
    old = base64.b64decode(encoded)
    with zipfile.ZipFile(io.BytesIO(old)) as bundle:
        files = {n: bundle.read(n) for n in bundle.namelist()}
    manifest = json.loads(files['manifest.json'])
    for name, digest in manifest['sha256'].items():
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError('Payload hash mismatch: ' + name)
    files['capture_all23_gpu.py'] = (ROOT/'tools/capture_all23_gpu.py').read_bytes()
    name = 'staged/cuda/kmeans/kmeans_cuda.cu'
    before = files[name]
    old_call = b'cudaMemcpyToSymbol("c_clusters",clusters[0],nclusters*nfeatures*sizeof(float),0,cudaMemcpyHostToDevice);'
    new_call = b'if (cudaMemcpyToSymbol(c_clusters,clusters[0],nclusters*nfeatures*sizeof(float),0,cudaMemcpyHostToDevice) != cudaSuccess) { fprintf(stderr, "Cluster constant upload failed\\n"); exit(EXIT_FAILURE); }'
    if old_call in before:
        files[name] = before.replace(old_call, new_call)
        manifest['workloads']['kmeans']['scenario_notes'].append('GPU compatibility: checked symbol-reference constant upload replaces unsupported string symbol lookup.')
    elif new_call not in before:
        raise ValueError('Unrecognized K-means constant upload')
    plan=manifest['workloads']['kmeans']
    if '-o' not in plan['arguments']:plan['arguments'].append('-o')
    if '0: 2.00' not in plan['require_stdout']:plan['require_stdout'].append('0: 2.00')
    manifest['sha256'] = {n: hashlib.sha256(b).hexdigest() for n,b in files.items() if n != 'manifest.json'}
    files['manifest.json'] = (json.dumps(manifest, indent=2)+'\n').encode()
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for n,b in files.items():bundle.writestr(n,b)
    packed = memory.getvalue()
    text = text.replace(encoded, base64.b64encode(packed).decode()).replace(hashlib.sha256(old).hexdigest(), hashlib.sha256(packed).hexdigest())
    cell['source'] = text.splitlines(keepends=True)
    for c in notebook['cells']:
        if c['cell_type'] != 'code':continue
        text = ''.join(c['source'])
        if cases:
            text = text.replace("status=collect(PAYLOAD,OUTPUT,CUDA/'bin/nvcc')", f"status=collect(PAYLOAD,OUTPUT,CUDA/'bin/nvcc',cases={cases!r})")
        c['source'] = text.splitlines(keepends=True)
        c['outputs'] = [];c['execution_count'] = None
        compile(text,'notebook_cell','exec')
    if cases:
        notebook['cells'][0]['source'] = ('# Targeted GPU retry: '+', '.join(cases)+'\n\nRun all cells on a T4 GPU. Only the listed workloads execute; the original source/input snapshot is retained.\n').splitlines(keepends=True)
    destination.write_text(json.dumps(notebook,indent=1)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'notebooks/rodinia_all23_gpu.ipynb')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cases', nargs='+')
    args = parser.parse_args()
    refresh(args.source,args.out,args.cases)
