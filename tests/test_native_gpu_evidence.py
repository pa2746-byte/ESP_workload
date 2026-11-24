"""Archived GPU values remain auditable and separate from unmatched source graphs."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeGPUEvidenceTests(unittest.TestCase):
    def test_archived_values_provenance_and_mismatch_gates(self):
        for case, source_count, captured_count in [('heartwall',1,2),('huffman',44,46),('hybridsort',28,68),('leukocyte',2,4),('dwt2d',4,4),('myocyte',39,39),('streamcluster',128,144),('mummergpu',2,2)]:
            with self.subTest(case=case):
                directory=ROOT/('results/rodinia_dwt2d' if case=='dwt2d' else f'results/rodinia_{case}_native')
                data=json.loads((directory/'gpu_measurements.json').read_text())
                self.assertTrue(data['measured_on_gpu'])
                self.assertFalse(data['matched_to_source_scenario'])
                self.assertFalse(data['source_graph_enriched'])
                self.assertEqual(data['source_launch_mappings'],[])
                self.assertTrue(data['mismatch_reasons'])
                self.assertEqual(data['source_kernel_count'],source_count)
                self.assertEqual(data['captured_kernel_count'],captured_count)
                for file,field in [('main_metadata.json' if case=='dwt2d' else 'source_metadata.json','source_metadata_sha256'),('main_simulator.json' if case=='dwt2d' else 'source_simulator.json','source_graph_sha256'),('gpu_capture/capture.sqlite','sqlite_sha256'),('gpu_capture/cycles.csv','original_cycles_csv_sha256'),('gpu_capture/capture_status.json','capture_status_sha256')]:
                    self.assertEqual(hashlib.sha256((directory/file).read_bytes()).hexdigest(),data['provenance'][field])
                with (directory/'gpu_capture/cycles.csv').open() as f:
                    original=[r for r in csv.DictReader(f) if r['workload']==case]
                attached=data['nsight_compute']['metrics']
                self.assertEqual(len(attached),2*captured_count)
                self.assertEqual([(int(r['launch_id']),r['kernel'],r['metric'],r['unit'],float(r['value'])) for r in original],[(r['capture_launch_id'],r['kernel'],r['metric'],r['unit'],r['value']) for r in attached])
                self.assertEqual(len(data['nsight_systems']['kernel_launches']),captured_count)
                for event in data['nsight_systems']['kernel_launches']+data['nsight_systems']['copies']:
                    self.assertEqual(event['duration_ns'],event.get('end_ns',event.get('end'))-event.get('start_ns',event.get('start')))
                self.assertFalse(json.loads((directory/('source_scenario.json' if case=='dwt2d' else 'source_metadata.json')).read_text())['gpu_measurements_attached'])


if __name__=='__main__':unittest.main()
