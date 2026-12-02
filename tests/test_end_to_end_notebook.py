"""Self-contained source snapshot and stage-boundary contracts."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
import zipfile
from tools.end_to_end_rodinia import extract_snapshot, prepare_gpu_payload

ROOT=Path(__file__).resolve().parents[1]


class EndToEndNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook=json.loads((ROOT/'notebooks/rodinia_end_to_end.ipynb').read_text())
        code=''.join(cls.notebook['cells'][2]['source'])
        cls.packed=base64.b64decode(re.search(r"SNAPSHOT_BASE64 = '([^']+)'",code).group(1))

    def test_cells_compile_and_workflow_runs_source_before_profiling(self):
        cells=self.notebook['cells'];code=[]
        for index,c in enumerate(cells):
            if c['cell_type']=='code':
                text=''.join(c['source']);compile(text,f'cell_{index}','exec');code.append(text)
        joined='\n'.join(code)
        self.assertLess(joined.index("'--device-multiprocessor-count'"),joined.index('status=collect('))
        self.assertLess(joined.index('status=collect('),joined.index('combine_graphs('))
        self.assertIn('libclang-rt-dev',joined);self.assertIn('graphviz',joined)
        self.assertIn('combine_graphs(CAPTURE_ARCHIVE,None,None,FINAL',joined)
        self.assertIn('files.download',code[-1])
        self.assertNotIn('assert summary',code[-1])

    def test_snapshot_is_hashed_and_has_sources_instead_of_cached_graphs(self):
        with tempfile.TemporaryDirectory() as temp:
            destination=Path(temp)/'snapshot'
            manifest=extract_snapshot(self.packed,destination,hashlib.sha256(self.packed).hexdigest())
            self.assertGreater(len(manifest['sha256']),100)
            self.assertFalse(list(destination.rglob('*_simulator.json')))
            self.assertFalse((destination/'repo/final graphs').exists())
            self.assertFalse((destination/'repo/results').exists())
            for filename in ['cuda_native_source_model.py','cuda_configured_model.py','tools/run_final_rodinia.py','tools/build_final_graphs.py']:
                self.assertEqual((destination/'repo'/filename).read_bytes(),(ROOT/filename).read_bytes())
            for case in ['heartwall','leukocyte']:
                scenario=json.loads((destination/'staged/scenarios'/(case+'.json')).read_text())
                derived=scenario['input_derivations'][0]
                self.assertTrue(derived['consumed_fixture_bytes_verified_identical'])
                raw=(destination/'staged'/derived['path']).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),derived['derived_sha256'])
                self.assertLess(len(raw),2_000_000)

    def test_corrupted_snapshot_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            destination=Path(temp)/'snapshot'
            with self.assertRaises(ValueError):extract_snapshot(self.packed+b'bad',destination,hashlib.sha256(self.packed).hexdigest())
            self.assertFalse(destination.exists())

    def test_incomplete_analysis_cannot_create_gpu_recipe(self):
        with tempfile.TemporaryDirectory() as temp:
            analysis=Path(temp)/'analysis';analysis.mkdir()
            (analysis/'summary.json').write_text(json.dumps({'status':'incomplete','completed':22}))
            destination=Path(temp)/'gpu'
            with self.assertRaises(ValueError):prepare_gpu_payload(Path(temp)/'staged',analysis,destination)
            self.assertFalse(destination.exists())


if __name__=='__main__':unittest.main()
