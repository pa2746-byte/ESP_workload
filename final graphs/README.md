# Final graphs — 23 Rodinia workloads

Each workload folder contains its logical transfer DAG (`graph.json`), analyzer
metadata/configuration, PNG/SVG/DOT rendering, and measured GPU evidence.
Open `graphs/graph.svg` to zoom into every node. `combined.json` links the graph
and its GPU measurement sidecar.

All 23 pass kernel count/name/geometry checks with zero captured CUDA runtime
errors. K-means uses the corrected retry; Huffman uses a fresh 40-SM CPU source
analysis with identical transfer graph and matching 80-block histogram launches.
Other captures retain their original bounded input and host-preparation limits.

GPU durations (Systems) and SM-average cycles (Compute) come from separate runs.
They are recorded per kernel in `gpu_measurements.json`, with checked sequence
and name correspondence. They are not assigned to each logical transfer node.
Graphs retain their original simulator schema. Full source/input equivalence,
internal footprints, dependency-edge necessity, general numerical correctness
and simulator performance are not established by these launch checks.

Reproduce with `tools/build_final_graphs.py --archive ORIGINAL.zip --retry
KMEANS_RETRY.zip --huffman-reference "final graphs/huffman" --out NEW_FOLDER`.
The original ZIPs remain the raw evidence; their hashes are in `summary.json`.
The optional `--render-cache "final run"` reuses existing graph renderings only
when their input graph hash matches. Without a cache, Graphviz renders the DAGs.
