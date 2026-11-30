"""Offline checks for the self-contained GPU collection notebook."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
import zipfile

from tools.capture_all23_gpu import build_commands, inspect_trace, parse_cycles

ROOT=Path(__file__).resolve().parents[1]


class All23GPUNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook=json.loads((ROOT/'notebooks/rodinia_all23_gpu.ipynb').read_text())
        text=''.join(cls.notebook['cells'][2]['source'])
        encoded=re.search(r"PAYLOAD_BASE64 = '([^']+)'",text).group(1)
        cls.packed=base64.b64decode(encoded)
        cls.bundle=zipfile.ZipFile(io.BytesIO(cls.packed))
        cls.manifest=json.loads(cls.bundle.read('manifest.json'))

    def test_cells_and_collector_syntax_and_tool_discovery(self):
        self.assertEqual(self.notebook['metadata']['accelerator'],'GPU')
        for index,cell in enumerate(self.notebook['cells']):
            if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell_{index}','exec')
        runtime=self.bundle.read('capture_all23_gpu.py')
        compile(runtime,'capture_all23_gpu.py','exec')
        self.assertEqual(runtime,(ROOT/'tools/capture_all23_gpu.py').read_bytes())
        setup=''.join(self.notebook['cells'][3]['source'])
        self.assertIn("r'(?:-cli)?(?:-\\d[\\d.]*)?'",setup)
        self.assertIn('--toolkit',setup)
        self.assertNotIn("'--driver'",setup)
        self.assertIn("files.download",''.join(self.notebook['cells'][-1]['source']))

    def test_payload_hashes_and_all_23_reference_build_plans(self):
        summary=json.loads((ROOT/'final graphs/summary.json').read_text())
        self.assertEqual(set(self.manifest['workloads']),set(summary['workloads']))
        self.assertEqual(len(self.manifest['workloads']),23)
        for name,digest in self.manifest['sha256'].items():
            self.assertEqual(hashlib.sha256(self.bundle.read(name)).hexdigest(),digest,name)
        for case,plan in self.manifest['workloads'].items():
            with self.subTest(case=case):
                for name in plan['translation_units']+plan['host_c_translation_units']:
                    self.assertIn(f'staged/cuda/{case}/{name}',self.bundle.namelist())
                self.assertEqual(len(plan['launches']),summary['workloads'][case]['launches'])
                commands=build_commands(plan,Path('/payload/staged/cuda')/case,Path('/build')/case,Path('/cuda/bin/nvcc'),Path('/payload/headers'))
                self.assertEqual(len(commands),len(plan['translation_units'])+len(plan['host_c_translation_units'])+1)
                self.assertFalse(any('source_analysis' in arg or 'runtime.hpp' in arg for command in commands for arg in command))
        self.assertEqual(self.manifest['workloads']['leukocyte']['arguments'][-1],'0')
        self.assertEqual(len(self.bundle.read('staged/data/huffman/uniform.in')),2048)
        self.assertEqual(self.bundle.read('staged/cuda/hybridsort/tiny.txt'),b'0.25\n0.75\n')
        first=self.bundle.read('staged/cuda/hotspot2d/temperature.txt').decode().splitlines()[0]
        self.assertEqual(float(first),70.0)

    def test_cycle_parser_accepts_only_measured_cycle_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'metrics.csv'
            path.write_text('ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,k,sm__cycles_elapsed.avg,cycle,123\n0,k,sm__cycles_active.avg,nsecond,22\n')
            rows=parse_cycles(path,'case')
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['value'],123)
            path.write_text('ERR_NVGPUCTRPERM: access denied\n')
            self.assertEqual(parse_cycles(path,'case'),[])

    def test_existing_mismatched_capture_is_not_reported_as_matching(self):
        plan=self.manifest['workloads']['huffman']
        result=inspect_trace(ROOT/'results/rodinia_huffman_native/gpu_capture/capture.sqlite',plan)
        self.assertEqual(result['kernel_count'],46)
        self.assertFalse(result['kernel_count_matches'])
        self.assertFalse(result['launch_names_and_geometry_match'])
        self.assertFalse(result['dependency_edges_verified'])
        self.assertFalse(result['copy_footprints_verified'])


if __name__=='__main__':unittest.main()
