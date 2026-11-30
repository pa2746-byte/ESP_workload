"""Contracts for the shipped graph/evidence package and its simulator boundary."""
import hashlib
import json
from pathlib import Path
import unittest
from tools.capture_all23_gpu import kernel_name_matches

ROOT=Path(__file__).resolve().parents[1]


class FinalGraphTests(unittest.TestCase):
    def test_package_hashes_and_all_graphs_are_intact(self):
        root=ROOT/'final graphs'
        summary=json.loads((root/'summary.json').read_text())
        self.assertEqual(summary['workload_count'],23)
        manifest=json.loads((root/'manifest.json').read_text())
        for relative,digest in manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((root/relative).read_bytes()).hexdigest(),digest,relative)
        for case in summary['workloads']:
            folder=root/case
            graph=json.loads((folder/'graph.json').read_text())
            ids={n['id'] for n in graph['nodes']}
            self.assertEqual(len(ids),len(graph['nodes']))
            for edge in graph['edges']:
                self.assertIn(edge['source'],ids);self.assertIn(edge['target'],ids)
                self.assertLess(edge['source'],edge['target'])
            for node in graph['nodes']:
                self.assertEqual(set(node),{'id','vol','src_comp','dest_comp'})
                self.assertGreater(node['vol'],0)
            evidence=json.loads((folder/'gpu_measurements.json').read_text())
            self.assertFalse(evidence['per_transfer_node_timing_assigned'])
            self.assertFalse(evidence['dependency_edges_verified'])
            self.assertEqual(evidence['cuda_runtime_error_count'],0)
            systems=evidence['systems_observations'];compute=evidence['compute_observations']
            self.assertEqual(len(systems),summary['workloads'][case]['launches'])
            self.assertEqual(len(systems),len(compute))
            metadata=json.loads((folder/'metadata.json').read_text())
            launches=metadata['launches'] if 'launches' in metadata else metadata['configured_analysis']['launches']
            for source,sys,comp in zip(launches,systems,compute):
                self.assertTrue(kernel_name_matches(source['kernel'],sys['kernel']))
                self.assertTrue(kernel_name_matches(source['kernel'],comp['kernel']))
                self.assertEqual(source['grid'],sys['grid'])
                self.assertEqual(source['block'],sys['block'])
                self.assertEqual(len(comp['metrics']),2)

    def test_kmeans_retry_and_huffman_device_are_explicit(self):
        root=ROOT/'final graphs'
        kmeans=json.loads((root/'kmeans/gpu_measurements.json').read_text())
        self.assertIn('kmeans_fixed_',kmeans['archive_name'])
        self.assertIn('0: 2.00',(root/'kmeans/plain.log').read_text())
        config=json.loads((root/'huffman/scenario_config.json').read_text())
        self.assertEqual(config['device_multiprocessor_count'],40)
        trace=json.loads((root/'huffman/trace_comparison.json').read_text())
        histograms=[e for e in trace['kernel_events'] if e['kernel'].startswith('histo_kernel(')]
        self.assertEqual(len(histograms),32)
        self.assertTrue(all(e['gridX']==80 for e in histograms))


if __name__=='__main__':unittest.main()
