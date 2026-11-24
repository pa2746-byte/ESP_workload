#!/usr/bin/env python3
"""Attach archived GPU observations as explicit, unmatched reference sidecars."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CASES = ('heartwall', 'huffman', 'hybridsort', 'leukocyte', 'dwt2d', 'myocyte', 'streamcluster', 'mummergpu')
METRICS = ('sm__cycles_active.avg', 'sm__cycles_elapsed.avg')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def attach(case, archives):
    scenario = json.loads((ROOT / f'workloads/rodinia/captured_scenarios/{case}.json').read_text())
    directory = ROOT / ('results/rodinia_dwt2d' if case == 'dwt2d' else f'results/rodinia_{case}_native')
    metadata_file = 'main_metadata.json' if case == 'dwt2d' else 'source_metadata.json'
    graph_file = 'main_simulator.json' if case == 'dwt2d' else 'source_simulator.json'
    metadata_bytes = (directory / metadata_file).read_bytes()
    original_metadata = json.loads(metadata_bytes)
    if case == 'dwt2d':
        assert scenario['analysis_status'] == 'completed_with_reviewed_source_corrections'
        metadata = dict(original_metadata['configured_analysis'])
        metadata['source_corrections'] = json.loads((directory / 'source_scenario.json').read_text())['reviewed_source_corrections']
    else:
        metadata = original_metadata
        assert json.loads((directory / 'status.json').read_text())['status'] == 'complete'
    archive = archives / (scenario['capture'] + '.zip')
    assert digest(archive.read_bytes()) == scenario['archive_sha256'], 'Archive hash mismatch'
    evidence = directory / 'gpu_capture'
    evidence.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        status_bytes = bundle.read('status.json')
        status = json.loads(status_bytes)[case]
        assert status['trace_collected'] and status['cycles_measured']
        assert status['nsys_returncode'] == status['ncu_returncode'] == 0
        assert status['arguments'] == scenario['arguments']
        db_bytes = bundle.read(case + '.sqlite')
        csv_bytes = bundle.read('cycles.csv')
        (evidence / 'capture.sqlite').write_bytes(db_bytes)
        (evidence / 'capture_status.json').write_bytes(status_bytes)
        # Keep the original CSV intact so every reported value can be audited.
        (evidence / 'cycles.csv').write_bytes(csv_bytes)
        (evidence / 'gpu.log').write_bytes(bundle.read('logs/gpu.log'))
        builds = {}
        for name in bundle.namelist():
            if name.startswith('logs/') and case in name and name.endswith('command.json') and 'build' in name:
                builds[name] = json.loads(bundle.read(name))
        (evidence / 'build_commands.json').write_text(json.dumps(builds, indent=2) + '\n')
    cycles = []
    for row in csv.DictReader(io.StringIO(csv_bytes.decode())):
        if row['workload'] != case:
            continue
        value = float(row['value'])
        assert row['metric'] in METRICS and row['unit'] == 'cycle'
        assert math.isfinite(value) and value >= 0
        cycles.append(dict(capture_launch_id=int(row['launch_id']), kernel=row['kernel'],
                           metric=row['metric'], unit='cycle', value=value))
    for metric in METRICS:
        selected = [r for r in cycles if r['metric'] == metric]
        assert len(selected) == status['kernel_count']
        assert len({r['capture_launch_id'] for r in selected}) == len(selected)
    with sqlite3.connect(f'file:{evidence / "capture.sqlite"}?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        strings = dict(conn.execute('SELECT id,value FROM StringIds'))
        kernels = []
        for index, raw in enumerate(conn.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start,correlationId')):
            row = dict(raw)
            assert row['end'] >= row['start']
            kernels.append(dict(capture_trace_index=index, kernel=strings[row['demangledName']],
                                start_ns=row['start'], end_ns=row['end'], duration_ns=row['end'] - row['start'],
                                grid=[row['grid' + x] for x in 'XYZ'], block=[row['block' + x] for x in 'XYZ'],
                                device_id=row['deviceId'], context_id=row['contextId'], stream_id=row['streamId'],
                                correlation_id=row['correlationId']))
        copies = [dict(row) for row in conn.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start,correlationId')]
        for row in copies:
            assert row['end'] >= row['start']
            row['duration_ns'] = row['end'] - row['start']
        kinds = dict(conn.execute('SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER'))
        for row in copies:
            row['direction'] = kinds[row['copyKind']]
    assert len(kernels) == status['kernel_count'] == scenario['captured_kernel_count']
    reasons = []
    if metadata['configuration']['arguments'] != scenario['arguments']:
        reasons.append('Application arguments/input paths differ from this source scenario.')
    if metadata.get('input_fixtures'):
        reasons.append('The source graph uses generated smaller/different input fixtures.')
    if metadata.get('source_corrections'):
        reasons.append('The source graph includes corrections absent from this GPU capture.')
    if metadata['configuration'].get('compile_defines'):
        reasons.append('Source-scenario compile definitions are not established equivalent to the captured build.')
    if len(metadata['launches']) != len(kernels):
        reasons.append('Source and captured kernel counts differ.')
    reasons.append('CPU/GPU ABI, numerical behavior and per-launch footprint equivalence have not been established.')
    result = dict(schema_version=1, workload=case,
                  attachment_kind='archived_gpu_reference_evidence',
                  measured_on_gpu=True, matched_to_source_scenario=False,
                  source_graph_enriched=False, source_launch_mappings=[],
                  mismatch_reasons=reasons,
                  provenance=dict(capture=scenario['capture'], archive_name=archive.name,
                                  source_metadata_file=metadata_file, source_graph_file=graph_file,
                                  archive_sha256=scenario['archive_sha256'], sqlite_sha256=digest(db_bytes),
                                  original_cycles_csv_sha256=digest(csv_bytes),
                                  capture_status_sha256=digest(status_bytes),
                                  source_metadata_sha256=digest(metadata_bytes),
                                  source_graph_sha256=digest((directory / graph_file).read_bytes())),
                  captured_arguments=scenario['arguments'],
                  source_arguments=metadata['configuration']['arguments'],
                  captured_kernel_count=len(kernels), source_kernel_count=len(metadata['launches']),
                  nsight_systems=dict(kernel_launches=kernels, copies=copies),
                  nsight_compute=dict(metrics=cycles, collection='Separate profiled execution; kernel replay; per-kernel SM averages'),
                  scope=['Measurements describe the archived captured scenario, not the current bounded source graph.',
                         'Systems timestamps and Compute cycles come from separate runs; their launch IDs are not cross-run identities.',
                         'Cycles are hardware-measured SM averages, not whole-application cycles. No time-to-cycle conversion.',
                         'No timings/cycles are assigned to logical transfer nodes; source graph structure is unchanged.'])
    (directory / 'gpu_measurements.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'{case}: attached {len(kernels)} captured launches; reference only (source has {len(metadata["launches"])})')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--workloads', nargs='+', choices=CASES, default=CASES)
    args = parser.parse_args()
    for case in args.workloads:
        attach(case, args.archives)
