# Rodinia source-analysis experiments

For suite background and a brief description of every application we use, see
[Rodinia background and the 23 benchmarks](../../docs/RODINIA_BENCHMARKS.md).

The original fifteen analysis cases are listed below; the additional configured DWT2D case is described in [expansion status](REMAINING_EIGHT.md).

## Shared-memory limitation across supported cases

The original fifteen Rodinia cases and the additional DWT2D case are supported only for their documented logical global-buffer footprints and configured scenarios. Support does not imply full simulation or validation of shared-memory execution. Where `shared_memory: opaque_values` is selected, shared arrays have checked shapes/bounds but unknown contents, including after writes and barriers. Internal shared-memory traffic, numerical results, initialization and shared-memory race freedom are not established. Global footprints assume valid kernel synchronization; optional barrier checks cover selected global-memory conflicts only.

A graph can complete when unknown shared values do not determine global addresses, access counts or launch/control decisions. If such decisions depend on unresolved shared results, source analysis must reject the case. GPU timings/cycles annotate a completed graph separately and do not remove this limitation or prove numerical correctness.

Three more applications have [experimental native source-execution scenarios](NATIVE_SOURCE_ANALYSIS.md): corrected Myocyte, 32-point Streamcluster, and corrected pointer-storage MUMmerGPU. They retain complete original drivers, but do not establish support in the Python AST interpreter or equivalence to the existing GPU captures.

The original fifteen cases:

- **Nearest Neighbor**, described below: struct fields, pointer offsets, and
  configured input size.
- **[HotSpot3D](hotspot3d/README.md)**: stencil accesses, included CUDA source,
  bounded loops, repeated launches, and temperature-buffer swaps. Its upstream
  download selects the previous result; the linked guide explains how the graph
  preserves that behavior.
- **[Gaussian elimination](gaussian/README.md)**: the original `ForwardSub` GPU
  phase, partial/strided regions, safe in-place updates, and iterative dependencies.
- **[HotSpot 2D](hotspot2d/README.md)**: tiled temperature updates with opaque
  shared values, global footprints, pointer arrays, and alternating outputs.
- **[Pathfinder](pathfinder/README.md)**: integer path costs, row-window reads,
  host-copy offsets, and tiled iterations. Shared values remain unknown.

- **[Needleman–Wunsch](nw/README.md)**: complete configured application flow,
  both wavefront loops, lexical scopes, and a pure scalar device helper.
- **[LU decomposition](lud/README.md)**: complete configured application flow,
  original command-line driver and tiled in-place matrix updates.

All five requested additions are implemented for explicit bounded scenarios; see [expansion status](EXPANSION.md).

- **[Backpropagation](backprop/README.md)**: 32 inputs, 16 hidden units and one output; 18 nodes / 28 edges; two kernel launches.
- **[SRAD v1](srad/README.md)**: 4 × 4 image and two iterations; 66 nodes / 169 edges; ten kernel launches.
- **[CFD](cfd/README.md)**: four-cell synthetic mesh and two iterations; 102 nodes / 186 edges; seventeen kernel launches.

- **[BFS](bfs/README.md)**: Four-node directed chain, source vertex 0.
- **[LavaMD](lavamd/README.md)**: Default one box with 100 particles.
- **[Particle Filter](particlefilter/README.md)**: 16 × 16 synthetic video, two frames and one particle.
- **[K-means](kmeans/README.md)**: One float32 point [2.0], one feature and one cluster, binary input.
- **[B+tree](btree/README.md)**: One key (0), one lookup, order 4, explicit query random draw 0, and newline on stdin.

[GPU cycles and traces notebook](CYCLES_CAPTURE.md) covers these five additions.

`nn/nn_cuda.cu` is an **unchanged upstream CUDA Nearest Neighbor implementation**
from [yuhc/gpu-rodinia](https://github.com/yuhc/gpu-rodinia), commit
`9c10d3ea16ddba2ba057cc3951a9efc4c2cc18a4`, path `cuda/nn/nn_cuda.cu`.
The source was compared byte-for-byte with that revision. Upstream licensing is
preserved in [LICENSE](LICENSE). No dataset or CUDA binary is bundled here.

See [source-to-graph validation](VALIDATION.md) for independent checks of the
Rodinia graphs, the exact expected dependencies, and the scope of the results.

## Generate the graph without a GPU

From the repository root, in a Python environment with Clang available:

```bash
python3 export_workload_transfers.py \
  --source workloads/rodinia/nn/nn_cuda.cu \
  --analysis-config workloads/rodinia/nn/analysis.json \
  --out-dir results/rodinia_nn \
  --render
```

Rendering additionally needs matplotlib and networkx. JSON generation needs
only Python and Clang. Source parsing and tests were validated with Apple
Clang 17; this is not a claim of a CUDA build, GPU execution, or a simulator run.
The analysis-only headers must never be used to build a CUDA executable.

Outputs:

- `results/rodinia_nn/nn_cuda_simulator.json`: transfer/dependency graph.
- `results/rodinia_nn/nn_cuda_metadata.json`: source hash, resolved configuration,
  assumptions, launch dimensions, and node descriptions.
- `results/rodinia_nn/graphs/nn_cuda_simulator.png`: rendered graph.

The supplied configuration models **513 records**. Each coordinate record has
two floats (8 bytes); each distance is one float (4 bytes). The derived graph is:

1. Upload coordinates: 4,104 bytes, `cpu -> mem`.
2. Kernel reads coordinates: 4,104 bytes, `mem -> acc`.
3. Kernel writes distances: 2,052 bytes, `acc -> mem`.
4. Download distances: 2,052 bytes, `mem -> cpu`.

There are four nodes and three edges. The configured device permits 256 threads
per block, so the original source chooses three blocks; its guard excludes the
255 extra threads from memory access. Both repeated latitude/longitude reads
are deduplicated into unique byte footprints, not counted as instructions.

Try another record count without editing the source or analyzer:

```bash
python3 export_workload_transfers.py \
  --source workloads/rodinia/nn/nn_cuda.cu \
  --analysis-config workloads/rodinia/nn/analysis.json \
  --parameter records=1025 \
  --out-dir results/rodinia_nn_1025 \
  --render
```

## What is analyzed and what is assumed

The new bounded evaluator in `cuda_configured_model.py` walks Clang's AST for
host allocations, copies, scalar calculations, conditionals, and kernel launches.
It enumerates configured kernel threads and tracks struct-field reads and
pointer-offset writes as byte addresses. Buffer names, kernel names, launch
formulas, access footprints, and graph edges are derived from source. There is
no prewritten Nearest Neighbor graph template.

Device buffer contents remain unknown. A value-dependent branch or address
therefore causes an error. This analysis models memory accesses; it does not
calculate distances or validate the CPU's nearest-record selection.

Three host helper functions have explicit contracts in `nn/analysis.json`:

- `parseCommandline`: assume valid options, query `(30, 90)`, five requested
  results, quiet mode, and timing disabled. `writes` keys are zero-based argument
  positions; they specify values written through pointer arguments.
- `loadData`: assume a successful load of the configured record count into both
  host vectors. `vectors` keys identify vector argument positions. Dataset
  contents and file loading are **not executed or verified**.
- `findLowest`: CPU postprocessing contributes no GPU transfer nodes. Its CPU
  work and modifications to the host result buffers are outside this graph.

`body_sha256` checks the function's source signature and body. Preprocessor
lines are also pinned because macros can change helper behavior. If either
changes, analysis refuses the old contract. Review the helper before updating
its contract/hash; never refresh hashes automatically to bypass a failure.
These contracts are assumptions supplied for the experiment, not proofs that
arbitrary host helpers are side-effect-free. They receive no device pointers.

Device memory capacity, maximum grid dimensions, and threads per block are
explicit configuration values, not queried hardware. They determine the path
through Rodinia's original sizing and input-capacity checks. `records=513` is a
small configured scenario, not a claim that a real dataset was loaded.

## Limits and tests

This configured mode is separate from the original affine analyzer. It supports
this default-stream, single-file example and a restricted subset of scalar
expressions, plain primitive-field structs, and direct pointer arithmetic.
It rejects data-dependent control/indexing, unsupported calls/loops, pointer
aliases between kernel arguments, overlapping writes by threads, and
out-of-bounds accesses. In the default whole-buffer mode, in-place kernels,
non-contiguous footprints, and partial writes are also rejected. Gaussian
explicitly enables byte-region tracking with additional race checks; see its guide.
HotSpot 2D and Pathfinder additionally enable opaque shared arrays for global
footprints. This does not validate internal shared-memory/barrier correctness. Integer overflow/narrowing, arbitrary C++ object lifetimes, general
scope resolution, and full host-program behavior are outside its model.

Thread enumeration across all launches defaults to a configured limit of 65,536 and has an absolute
cap of 262,144. This is a correctness experiment for small inputs; it is not yet
a scalable analysis of million-record runs. Increasing input size may require
symbolic range analysis rather than increasing the cap.

```bash
python3 -B -m unittest discover -s tests -p test_rodinia_source_model.py -v
```

Tests cover multiple input sizes, partial blocks, a two-dimensional grid,
changed device limits, renamed source identifiers, exact schema/volumes/edges,
and rejection of invalid accesses, races, data-dependent conditions, changed
host contracts, and invalid configurations. No GPU or simulator is used.
