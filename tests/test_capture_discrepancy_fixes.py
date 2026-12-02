"""Regression checks for the final capture's false matches and runtime errors."""
import unittest
from tools.capture_all23_gpu import kernel_name_matches, validation_status


class CaptureDiscrepancyTests(unittest.TestCase):
    def test_bare_c_kernel_name_and_wrong_names(self):
        self.assertTrue(kernel_name_matches('findK','findK'))
        self.assertFalse(kernel_name_matches('findK','findK2'))
        self.assertFalse(kernel_name_matches('findK','other_findK'))

    def test_mangled_lavamd_name(self):
        self.assertTrue(kernel_name_matches('kernel_gpu_cuda',
            '_Z15kernel_gpu_cuda7par_str7dim_strP7box_strP11FOUR_VECTORPdS4_'))
        self.assertFalse(kernel_name_matches('other_kernel',
            '_Z15kernel_gpu_cuda7par_str7dim_strP7box_strP11FOUR_VECTORPdS4_'))

    def test_errors_override_matching_launches(self):
        self.assertEqual(validation_status(dict(cuda_runtime_errors=[{'returnValue':13}],
            launch_names_and_geometry_match=True)), 'runtime_errors')
        self.assertEqual(validation_status(dict(cuda_runtime_errors=[],
            launch_names_and_geometry_match=False)), 'launch_mismatch')
        self.assertEqual(validation_status(dict(cuda_runtime_errors=[],
            launch_names_and_geometry_match=True)), 'launch_checks_passed')

    def test_gpu_payload_checks_actual_constant_symbol(self):
        import base64, io, json, re, zipfile
        from pathlib import Path
        notebook=json.loads((Path(__file__).resolve().parents[1]/'notebooks/rodinia_kmeans_fixed_gpu.ipynb').read_text())
        packed=base64.b64decode(re.search(r"PAYLOAD_BASE64 = '([^']+)'",''.join(notebook['cells'][2]['source'])).group(1))
        with zipfile.ZipFile(io.BytesIO(packed)) as z:
            source=z.read('staged/cuda/kmeans/kmeans_cuda.cu').decode()
            self.assertNotIn('cudaMemcpyToSymbol("c_clusters"',source)
            self.assertIn('if (cudaMemcpyToSymbol(c_clusters',source)
            self.assertIn('exit(EXIT_FAILURE)',source)
        self.assertIn("cases=['kmeans']",''.join(''.join(c['source']) for c in notebook['cells']))
