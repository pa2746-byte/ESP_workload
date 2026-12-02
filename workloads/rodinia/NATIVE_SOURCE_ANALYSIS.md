# Experimental native source analysis

All eight additional Rodinia applications now have complete **bounded source scenarios**: DWT2D in the Python AST evaluator, plus seven applications in the experimental `native_source_execution` backend. The four newly completed scenarios are **Heartwall initialization, Huffman (2 KB), Hybrid Sort (two floats), and Leukocyte detection only**.

This does not establish arbitrary-input support, support in the older AST interpreter, CUDA numerical equivalence, or equivalence to existing captured builds. Heartwall and Leukocyte do not validate multi-frame tracking. No matched GPU measurements enrich these source graphs; archived reference measurements are attached separately as described below.

## How this backend constructs a graph

Clang preprocesses the selected original translation units and produces ASTs. Source rewriting instruments device lvalues and transforms each launch into bounded CPU execution of its original kernel body. The original complete application drivers execute their input preparation, C++ objects, numerical calculations and host feedback. Kernel arguments evaluate once. Source accesses determine input/output footprints; GPU event counts and profiler values are never consulted.

The default `reject` mode rejects shared memory, barriers and atomics. `reject_accesses` permits unused declarations but rejects executed shared accesses and barriers. Opt-in `checked_blocks` executes threads within a block with checked shared initialization, barrier phases and supported atomics; it rejects unordered conflicts and nonuniform barriers. Non-default streams require explicit serial projection. The runtime also rejects uninitialized device reads, ordinary host-pointer kernel arguments, conflicting cross-thread global accesses, dynamic device allocation, unsupported device memory-library calls and concurrent host paths. ASan/UBSan additionally check the native run. Failure leaves `status.json` marked failed and does not publish a new graph as complete.

The simulator graph models **external kernel input reads and global output writes**. Reads of values written earlier by the same thread in that kernel are recorded in `launches[].global_access_footprints[].reads`, but are not invented as dependencies on pre-launch data. `external_reads` identifies input regions. Aggregate copies conservatively cover native object storage, including padding. This boundary model differs from an instruction-level memory-access graph and is labeled separately from the existing AST footprint model.

Dependency construction uses interval partitions, not per-byte Python tables. RAW/WAR/WAW edges follow overlapping regions, and kernel outputs conservatively depend on their external inputs. A CPU-visible download becomes a control dependency of subsequent source operations. Keeping the latest download as a frontier preserves older control dependencies transitively. Default-stream operation metadata retains its immediate predecessor; it does not add raw execution-order chains to the transfer DAG.

## Configured scenarios and source corrections

- **Myocyte:** arguments `1 1 0`, original data and complete driver. Two CAM helpers mistakenly wrote their communication result to `d_finavalu[com_offset]`, overlapping ECC output and leaving `d_com` unwritten. The original captured source is rejected by the cross-thread check. The corrected scenario writes through the declared `d_com` output. Literal percent signs in host timing diagnostics are also escaped to avoid invalid `printf` formats. All changes are hash-pinned in `myocyte/native_source_fixes.json` and applied only to an isolated copy. The corrected CPU source execution produces 39 launches, 312 transfer nodes and 883 edges. This is not a corrected-source GPU run.
- **Streamcluster:** arguments `2 4 2 32 32 16 none output.txt 1`, serial host execution and the original synthetic stream generator. Source bytes match the staged capture, but the input configuration is smaller than its 128-point, 8-dimensional GPU scenario. It produces 128 launches, 1,495 nodes and 4,256 edges on the recorded native environment. C++ classes, virtual stream calls and clustering decisions execute normally. The unused serial-path POSIX barrier object has a platform token; actual pthread barrier/thread execution is rejected.
- **MUMmerGPU:** original tiny reference/query inputs and `-l 1`, with the source's existing `TREETEX=0` pointer-storage option and `UNIX=1`. The captured null-node fix is retained. Two further host corrections prevent division by zero when an unused texture pitch is zero and add a defined return from `addMatchToBuffer`. They are recorded in `mummergpu/native_source_fixes.json`. The original host/suffix-tree drivers and both kernels complete: two launches, 85 nodes and 55 edges. The captured default texture build is not claimed supported by this backend.

All native runs retain source/input hashes, source corrections, compiler/host environment, backend hashes, sanitizer logs, per-launch global footprints and source execution events. `status.json` is the completion gate. Benchmark diagnostic timing printed in stdout is not a GPU measurement and must not be used for enrichment.

## Reproduction

First recover the hash-verified source/input layout using `tools/prepare_remaining_source_cases.py`. Then run, for each case:

```sh
python3 tools/analyze_native_source.py --config workloads/rodinia/myocyte/native_analysis.json --staged-dir /tmp/rodinia-matched-source --out-dir results/rodinia_myocyte_native
python3 tools/analyze_native_source.py --config workloads/rodinia/streamcluster/native_analysis.json --staged-dir /tmp/rodinia-matched-source --out-dir results/rodinia_streamcluster_native
python3 tools/analyze_native_source.py --config workloads/rodinia/mummergpu/native_analysis.json --staged-dir /tmp/rodinia-matched-source --out-dir results/rodinia_mummergpu_native
```

Builds and application writes occur in isolated temporary workspaces. The staged capture sources and repository benchmark sources are not patched in place.

## Limits and verification

Native arithmetic, library math, ABI layout, pitched allocation geometry and source-selected control flow are specific to the recorded CPU environment. GPU floating-point/FMA behavior, CUDA vector ABI, textures and hardware scheduling are not validated. Myocyte, Streamcluster and MUMmerGPU use serial host execution and barrier-free kernels. The runtime also contains experimental opt-in checked block/shared-memory/barrier/atomic execution, bounded texture reads, original host-C translation units, generated AVI fixtures and serial stream projection for ongoing remaining-workload experiments. Each extension is limited to its configured bounded scenario. Heartwall initialization does not validate frame-to-frame tracking; detection-only Leukocyte does not validate tracking. Serial stream projection does not validate concurrent CUDA streams. Default configurations retain rejection gates. These graphs cannot inherit measurements from different sources, arguments or compile options. Matching GPU reruns and execution/footprint checks are required before GPU enrichment.

`tests/test_native_source_model.py` checks source-dependent indexing, host feedback, argument side effects, aggregate copies, same-thread intermediate reads, initialized-region tracking, large interval footprints, partial hazards and rejection of races, bounds errors, host-pointer arguments and shared memory. `tests/test_native_rodinia_artifacts.py` checks completion, scenario provenance, corrections, graph integrity and independently specified Myocyte output extents. These checks do not prove application numerical correctness or simulator compatibility.

## Rendered graph artifacts

Run `python3 tools/render_source_graphs.py` after generating the source datasets. This renders all eight configured source scenarios into each result directory's `graphs/` folder. The SVG and DOT retain every transfer node and dependency; the bounded PNG is an overview. `render_manifest.json` pins the input JSON hash and counts. These are logical source graphs, without GPU cycles or timings.

## Remaining-four validation checkpoint (2026-11-24)

- **Heartwall:** original complete driver and AVI C library, a deterministic first-frame raw AVI fixture, argument `1`, and `reject_accesses`. Only initialization executes: 1 launch, 26 nodes, 63 edges. Multi-frame tracking remains unsupported by this checkpoint.
- **Huffman:** a generated 2,048-byte alternating `00ff` fixture (entropy 1 bit/byte), checked block/shared/barrier execution and explicit serial stream projection. The original driver, CPU reference encoder and device kernels execute. Hash-pinned packing corrections round up the launch, guard padding threads, and avoid shifts by 32. The 1 KB trial reached a zero-thread scan; 2 KB exercises the original two-element scan. Completion requires `PASS! vectors are matching!`: 44 launches, 193 nodes, 406 edges. Printed GPU timing labels contain CPU compatibility timer values, not GPU measurements.

- **Hybrid Sort:** two source-read floats (`0.25`, `0.75`), four original benchmark iterations, `VERIFY=1`, and explicit smaller workgroup compile definitions. Checked shared execution and bounded texture reads are enabled. The original helper timer implementation is retained. Completion requires `PASSED.`: 28 launches, 152 nodes, 378 edges. This does not establish the captured 4,194,304-element or default-workgroup scenario.

- **Leukocyte:** original host-C detection/AVI/Meschach units plus both CUDA units, with a one-frame AVI cropped to width 48 and argument `0` for subsequent tracking frames. The complete driver executes detection, finds zero cells in this crop, and completes without entering the tracking loop: 2 launches (`GICOV_kernel`, `dilate_kernel`), 20 nodes, 25 edges. Hash-pinned dilation corrections cover the final block and guard padding threads. Completion requires the detection and final application messages. The original driver still prints “Tracking cells across 1 frame” for argument zero and prints `nan`/`inf` in average-per-tracking-frame timing diagnostics; those diagnostics do not represent executed tracking or GPU measurements. This scenario validates bounded detection footprints only, not tracking, cell-detection accuracy or positive-cell behavior. The earlier argument-1 trial exhausted its single-frame fixture and is not the completed scenario.

The native executable is compiled at `-O1` with ASan/UBSan, `-ffp-contract=off`, and frame pointers; host C units retain sanitizer instrumentation. An address index replaces repeated linear allocation searches without relaxing bounds checks. Backend hashes are captured before build and checked again before publication. Builds must run against stable backend files.

All four scenario definitions are `workloads/rodinia/<case>/native_analysis.json`; invoke the same analyzer command above with the matching case and result directory. Generated AVI fixtures preserve raw pixel format, row stride and palette. No old capture timings may be attached to these changed inputs/builds without matching GPU reruns.

## Existing GPU capture attachments

All eight source result directories now include `gpu_measurements.json` and `gpu_capture/` with archived Nsight Systems SQLite, the original cycles CSV, capture status, GPU information and build commands. These are **reference measurements for the original captured scenarios**, not matched timing enrichment of the bounded source graphs. The captured/source launch counts are Heartwall 2/1, Huffman 46/44, Hybrid Sort 68/28, and Leukocyte 4/2. Inputs, arguments and/or source/build definitions differ; every attachment records the reasons.

Hardware cycles (`sm__cycles_active.avg`, `sm__cycles_elapsed.avg`) are per-kernel SM averages. Kernel and explicit-copy durations come from Nsight Systems timestamps. Compute and Systems use separate profiled executions; their launch identifiers are not cross-run identities. No cycles are inferred from durations, and no values are assigned to logical transfer nodes. Source metadata deliberately retains `gpu_measurements_attached=false` to mean the source graph itself has no matched enrichment; the sidecar records `measured_on_gpu=true`, `matched_to_source_scenario=false`, and `source_graph_enriched=false`.

Reproduce these attachments with:

```sh
python3 tools/attach_native_gpu_evidence.py --archives /Users/priyalagarwal/Downloads
```

The tool verifies each full archive hash against the captured-scenario manifest, capture success and launch counts, cycle units and complete metric rows. Sidecars pin source graph/metadata and evidence hashes. `tests/test_native_gpu_evidence.py` verifies exact archived cycle values, duration arithmetic, provenance and mismatch gates. Matching GPU reruns remain necessary to assign measurements to the smaller/corrected source scenarios.

The previously completed four now have the same reference attachments: DWT2D 4 captured / 4 source launches; Myocyte 39/39; Streamcluster 144/128; MUMmerGPU 2/2. Matching counts do not establish scenario equivalence. DWT2D has corrected filename allocations, Myocyte has corrected communication writes, Streamcluster uses smaller input, and MUMmerGPU has source/build differences. DWT2D uses `main_metadata.json` / `main_simulator.json`; its evidence sidecar pins those original files. The other seven use `source_metadata.json` / `source_simulator.json`.

To regenerate only the previous four attachments:

```sh
python3 tools/attach_native_gpu_evidence.py --archives /Users/priyalagarwal/Downloads --workloads dwt2d myocyte streamcluster mummergpu
```
