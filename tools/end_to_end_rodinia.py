"""Stage boundaries for the self-contained analyzer/GPU notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def extract_snapshot(packed, destination, expected_sha256):
    if hashlib.sha256(packed).hexdigest()!=expected_sha256:raise ValueError('Snapshot digest mismatch')
    destination=Path(destination).resolve()
    if destination.exists():raise ValueError('Use a fresh snapshot destination')
    with zipfile.ZipFile(io.BytesIO(packed)) as bundle:
        manifest=json.loads(bundle.read('repo/SOURCE_SNAPSHOT.json'))
        for name,digest in manifest['sha256'].items():
            if hashlib.sha256(bundle.read(name)).hexdigest()!=digest:raise ValueError('Snapshot file changed: '+name)
        for info in bundle.infolist():
            path=destination/info.filename
            if not path.resolve().is_relative_to(destination) or info.is_dir():raise ValueError('Unsafe snapshot path')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(bundle.read(info))
    return manifest


def prepare_gpu_payload(staged, analysis, destination):
    from tools.build_all23_gpu_notebook import build
    analysis=Path(analysis);destination=Path(destination)
    summary=json.loads((analysis/'summary.json').read_text())
    if summary['status']!='complete' or summary['completed']!=23:
        raise ValueError('All 23 fresh source analyses must complete before GPU collection')
    notebook_path=destination.parent/'fresh_gpu_recipe.ipynb'
    build(Path(staged),notebook_path,analysis)
    notebook=json.loads(notebook_path.read_text())
    encoded=re.search(r"PAYLOAD_BASE64 = '([^']+)'",''.join(notebook['cells'][2]['source'])).group(1)
    destination.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as bundle:
        for info in bundle.infolist():
            target=(destination/info.filename).resolve()
            if not target.is_relative_to(destination.resolve()) or info.is_dir():raise ValueError('Unsafe GPU payload path')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(bundle.read(info))
    manifest=json.loads((destination/'manifest.json').read_text())
    for name,digest in manifest['sha256'].items():
        if hashlib.sha256((destination/name).read_bytes()).hexdigest()!=digest:raise ValueError('GPU payload changed: '+name)
    # Ensure the profiler recipe references these fresh DAGs, not saved results.
    for case,record in summary['workloads'].items():
        reference=destination/'analyzer_reference'/case
        for name in [record['graph_file'],record['metadata_file']]:
            if (reference/name).read_bytes()!=(analysis/case/name).read_bytes():raise ValueError('Stale graph reference: '+case)
    notebook_path.unlink()
    return manifest


def archive_capture(payload, output, destination):
    """Keep original profiler evidence and immutable payload; omit duplicate builds."""
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as bundle:
        for root,prefix in [(Path(payload),'input_payload'),(Path(output),'results')]:
            for path in root.rglob('*'):
                if not path.is_file():continue
                relative=path.relative_to(root)
                if prefix=='results' and relative.parts[0] in {'execution','build','payload'}:continue
                bundle.write(path,str(Path(prefix)/relative))
    return Path(destination)
