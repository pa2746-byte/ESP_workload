# Rodinia background and the 23 benchmarks we use

## Background

Rodinia is a benchmark suite developed at the University of Virginia for studying
heterogeneous computing: systems that combine conventional multicore CPUs with
accelerators such as GPUs. Its aim is to provide diverse application workloads
for architecture, compiler, and programming-system research. The suite includes
CUDA, OpenMP, and OpenCL implementations, although implementation availability
varies by application and release. The original Rodinia paper appeared at IISWC
in 2009. See the [official project site](https://rodinia.cs.virginia.edu/) and
[original paper](https://www.cs.virginia.edu/~skadron/Papers/rodinia_iiswc09.pdf).

The suite spans scientific computing, medical imaging, bioinformatics, data
mining, graph processing, and compression. Its application families expose
different kinds of parallel work rather than repeating one computational
pattern. Rodinia's official catalog groups applications by computational
patterns often called “dwarfs,” including structured grids, graph traversal,
dense linear algebra, dynamic programming, and sorting.
[Official application catalog](https://rodinia.cs.virginia.edu/).

Rodinia also evolved over several releases. Version 3.0 added Hybrid Sort and
DWT2D; version 3.1 added HotSpot3D and Huffman, alongside fixes and performance
updates. This helps explain why the codebase combines different programming
styles and generations of CUDA APIs.
[Official release notes](https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html).

## How we use Rodinia

Our repository contains **23 Rodinia application cases**. HotSpot 2D and
HotSpot3D are separate cases; SRAD refers to the selected v1 implementation,
not two separately counted applications. The directory names below match
`workloads/rodinia/`.

We use these programs to exercise source-derived **logical transfer and
dependency graphs**. The “graph-analysis relevance” notes below describe our
engineering interpretation of each workload's source structure, not an
upstream claim about measured performance. These workloads let us test regular
and irregular addressing, buffer reuse, iterative state, host feedback, and
independent or dependent kernel stages.

A benchmark's full purpose is broader than the particular path we currently
analyze. Our graphs use documented bounded inputs and assumptions; some cases
have source corrections, host preparation contracts, or experimental CPU source
execution. Completion of a configured graph is not proof of full benchmark
support, numerical correctness, shared-memory correctness, or simulator
performance. See [why we chose Clang](WHY_CLANG.md), the
[local Rodinia guide](../workloads/rodinia/README.md), and the
[native scenario scope](../workloads/rodinia/NATIVE_SOURCE_ANALYSIS.md).

## The 23 applications

### 1. Nearest Neighbor (`nn`)

Finds records closest to a query location by computing distances from latitude
and longitude coordinates. The GPU performs parallel distance calculations;
host code selects nearby records. This is a relatively simple example of many
independent reads feeding an output array.
[Upstream description](https://rodinia.cs.virginia.edu/k-nearest_neighbors.html).

**Graph-analysis relevance:** record-field offsets, regular per-record access,
and the distinction between GPU distance calculation and host selection.
Our configured case uses 513 records.

### 2. HotSpot 2D (`hotspot2d`)

Simulates chip temperature on a two-dimensional grid using temperature and
power values. Repeated updates combine each location with neighboring
locations, producing a stencil computation.
[Upstream description](https://rodinia.cs.virginia.edu/hotspot.html).

**Graph-analysis relevance:** overlapping neighborhood reads, tiled kernels,
and alternating temperature buffers across iterations.

### 3. HotSpot3D (`hotspot3d`)

Extends thermal simulation to a three-dimensional chip grid, including heat
relationships between layers. Our source uses repeated stencil updates with
separate temperature input/output storage. Rodinia identifies it as the
three-dimensional HotSpot benchmark in its
[application catalog](https://rodinia.cs.virginia.edu/).

**Graph-analysis relevance:** three-dimensional indexing and buffer swaps.
Our graph preserves the original host code's download of the previous buffer;
it does not assume that the last executed kernel produced the downloaded data.

### 4. Gaussian Elimination (`gaussian`)

Solves a linear system by eliminating variables in successive matrix stages,
followed by back substitution. Work within a stage can run in parallel, but
later stages depend on earlier matrix updates.
[Upstream description](https://rodinia.cs.virginia.edu/gaussian_elimination.html).

**Graph-analysis relevance:** shrinking active matrix regions, strided accesses,
and in-place read/write hazards. Our graph boundary is the configured
`ForwardSub` GPU phase, not the entire numerical solution process.

### 5. Pathfinder (`pathfinder`)

Uses dynamic programming to find a minimum-cost path through a weighted grid.
Each new row combines a cell's cost with the best reachable cost from neighboring
positions in the preceding row.
[Upstream description](https://rodinia.cs.virginia.edu/pathfinder.html).

**Graph-analysis relevance:** dependencies between successive row windows,
boundary handling, and tiled iterations that advance multiple rows per launch.

### 6. Needleman–Wunsch (`nw`)

Computes a global alignment between biological sequences using a scoring matrix.
A matrix entry depends on neighboring entries, allowing computation to advance
as a wavefront; traceback determines the alignment.
[Upstream description](https://rodinia.cs.virginia.edu/needleman-wunsch.html).

**Graph-analysis relevance:** wavefront dependencies and different matrix
regions becoming available at different stages. Our configured case uses a
small sequence dimension.

### 7. LU Decomposition (`lud`)

Factors a matrix into lower- and upper-triangular matrices, supporting the
solution of linear systems. The CUDA implementation divides work into diagonal,
perimeter, and interior matrix updates.
[Upstream description](https://rodinia.cs.virginia.edu/lu_decomposition.html).

**Graph-analysis relevance:** distinct producer/consumer relationships between
tiles and dependencies created by in-place matrix updates.

### 8. Backpropagation (`backprop`)

Trains a layered neural network by computing activations, propagating output
error backward, and adjusting weights. Rodinia includes an implementation of
the network-training computation.
[Upstream description](https://rodinia.cs.virginia.edu/back_propagation.html).

**Graph-analysis relevance:** input/weight reads, intermediate results, and
weight overwrites. Our bounded case is a small network, not a modern large-model
training workload.

### 9. Speckle Reducing Anisotropic Diffusion (`srad`)

Reduces speckle noise in images while preserving useful features. Its iterative
pipeline includes image statistics, diffusion-coefficient calculation, and
image updates.
[Upstream description](https://rodinia.cs.virginia.edu/srad.html).

**Graph-analysis relevance:** reduction outputs feeding later stages, repeated
image-buffer use, and dependencies across a multi-kernel iteration. We select
SRAD v1 with a small image and bounded iteration count.

### 10. Computational Fluid Dynamics (`cfd`)

Simulates compressible fluid flow using an unstructured-grid finite-volume
solver for the three-dimensional Euler equations. Updates use mesh geometry
and information from neighboring cells.
[Upstream description](https://rodinia.cs.virginia.edu/cfd_solver.html).

**Graph-analysis relevance:** indirect neighbor access and iterative solution
updates on an irregular mesh. Our case uses a documented synthetic mesh and
bounded iteration configuration.

### 11. Breadth-First Search (`bfs`)

Traverses a graph outward from a starting vertex, processing a frontier of
vertices before moving to the next level. Adjacency information determines
which vertices are visited next.
[Upstream description](https://rodinia.cs.virginia.edu/graph_traversal.html).

**Graph-analysis relevance:** irregular addressing and data-dependent termination.
Our four-node chain exercises host feedback from a downloaded stop flag;
launches must follow the source's frontier evolution.

### 12. LavaMD (`lavamd`)

Computes particle interactions for molecular dynamics using spatial boxes.
Particles interact with particles in their home box and relevant neighboring
boxes, restricting the interaction region.
[Upstream description](https://rodinia.cs.virginia.edu/lavamd2.html).

**Graph-analysis relevance:** structured particle records, neighbor-box addressing,
and repeated input reuse. Our bounded case uses one box with 100 particles.

### 13. Particle Filter (`particlefilter`)

Estimates a moving target's position from noisy observations using weighted
candidate states, called particles. Processing progresses through video frames,
updating the estimated state as observations arrive.
[Upstream description](https://rodinia.cs.virginia.edu/particle_filter.html).

**Graph-analysis relevance:** frame-to-frame state and cooperation between
host preparation and GPU likelihood calculations. Our selected implementation
uses a tiny synthetic video and one particle.

### 14. K-means (`kmeans`)

Groups feature vectors into clusters by assigning points to nearby centroids
and updating those centroids. Repeated assignment/update steps continue until
the stopping condition is met.
[Upstream description](https://rodinia.cs.virginia.edu/kmeans.html).

**Graph-analysis relevance:** repeated feature reads, membership outputs, and
host-controlled convergence. Our single-point, single-cluster case does not
establish convergence behavior for arbitrary datasets.

### 15. B+tree (`btree`)

Performs searches over a tree-structured index used for efficient keyed access.
Rodinia's parallel implementation focuses on selected query operations rather
than every database-maintenance command.
[Upstream description](https://rodinia.cs.virginia.edu/b_tree.html).

**Graph-analysis relevance:** serialized node/record layouts and addresses
selected during traversal. Our supported case is a one-key, height-zero lookup;
it does not exercise general multi-level trees.

### 16. Discrete Wavelet Transform (`dwt2d`)

Transforms image data into wavelet components for signal processing and
compression. The GPUDWT implementation provides forward and inverse 5/3 and
9/7 transforms.
[Upstream description](https://rodinia.cs.virginia.edu/gpudwt.html).

**Graph-analysis relevance:** component conversion, separate color-channel
processing, and reuse of temporary buffers. Our scenario is a one-level forward
5/3 transform of a 64×64 RGB image, with reviewed filename-allocation fixes.

### 17. Heart Wall Tracking (`heartwall`)

Tracks sampled locations on heart-wall surfaces through ultrasound images.
The tracking stage compares image regions with templates as the heart changes
shape, introducing dependencies between frames.
[Upstream description](https://rodinia.cs.virginia.edu/heart_wall.html).

**Graph-analysis relevance:** pointer-bearing records and frame-dependent state.
Our completed source scenario executes **first-frame initialization only**;
it does not validate the subsequent tracking computation.

### 18. Huffman Coding (`huffman`)

Performs lossless compression using variable-length codes derived from symbol
frequencies. Our implementation prepares a codebook, encodes symbols, scans
output sizes, and packs the resulting bits. It appears in Rodinia's
[3.1 release notes](https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html).

**Graph-analysis relevance:** histogram/scan stages, shared state, and output
addresses determined by encoded lengths. Our corrected 2 KB low-entropy scenario
passes its reference-vector comparison and uses explicit serial stream projection.

### 19. Hybrid Sort (`hybridsort`)

Sorts values using bucket partitioning followed by parallel merge sorting of
sublists. The algorithm combines several stages rather than using a single
uniform sorting pass.
[Upstream description](https://rodinia.cs.virginia.edu/hybrid_sort.html).

**Graph-analysis relevance:** histogram, prefix, scatter, and merge dependencies,
including shared-memory coordination. Our completed scenario sorts two floats
with reduced workgroups and passes the original comparison check; it does not
establish support for the captured large input/default workgroups.

### 20. Leukocyte Detection and Tracking (`leukocyte`)

Detects white blood cells in microscopy video, then tracks their movement.
Detection scores candidate cell boundaries and dilates the score image;
subsequent tracking uses motion-gradient and contour computations.
[Upstream description](https://rodinia.cs.virginia.edu/leukocyte.html).

**Graph-analysis relevance:** texture-backed gradient reads, neighborhood
operations, and detection-dependent tracking work. Our cropped, first-frame
scenario detects zero cells and requests zero subsequent tracking frames.
It validates bounded detection footprints, not positive-cell behavior or tracking.

### 21. Myocyte (`myocyte`)

Simulates the electrical and biochemical behavior of a cardiac muscle cell.
An adaptive ordinary-differential-equation solver repeatedly evaluates the
cell model and may adjust its time step based on numerical results.
[Upstream description](https://rodinia.cs.virginia.edu/myocyte.html).

**Graph-analysis relevance:** numerical host feedback determining later work.
Our native scenario executes the solver with arguments `1 1 0` and reviewed
communication-pointer fixes. Captured launch counts do not replace solver decisions.

### 22. Streamcluster (`streamcluster`)

Clusters a stream of points around representative centers. Rodinia's version
accelerates the cost/gain calculation used when deciding whether opening a
new center improves the clustering solution.
[Upstream description](https://rodinia.cs.virginia.edu/streamcluster.html).

**Graph-analysis relevance:** irregular point records and host decisions that
consume GPU-computed costs. Our native scenario uses a smaller 32-point input
while retaining the original clustering driver.

### 23. MUMmerGPU (`mummergpu`)

Matches biological query sequences against a reference sequence represented by
a suffix tree. Multiple queries can be processed in parallel, but traversal
paths depend on their contents.
[Upstream description](https://rodinia.cs.virginia.edu/mummergpu.html).

**Graph-analysis relevance:** input-dependent traversal, pointer-rich structures,
and source/build-specific memory representation. Our scenario uses tiny inputs,
reviewed source corrections, and the existing pointer-storage build option;
it does not establish equivalence to the captured default texture build.

## What this collection contributes to our project

The simpler cases make it possible to inspect access volumes and dependencies
by hand. Stencil and matrix applications add region overlap and iterative
buffer updates. Graph, tree, clustering, and compression applications introduce
indirect addresses or data-dependent work. Medical-imaging and biological
simulations add complete host workflows, numerical decisions, and more complex
source structures.

Together they test whether our analyzer follows the program, rather than
recognizing a workload name and selecting a prewritten graph. They do not form
a universal correctness test or establish representative performance at our
small analysis sizes.

For exact configurations, source provenance, corrections, graph artifacts, and
validation limits, use the per-workload guides and
[native analysis documentation](../workloads/rodinia/NATIVE_SOURCE_ANALYSIS.md).
The eight additional result directories also contain archived GPU reference
measurements. Their explicit mismatch labels matter: measurements from a larger
or differently built run do not become timings of our smaller source graphs.

## References and licensing

- [University of Virginia Rodinia project and application catalog](https://rodinia.cs.virginia.edu/).
- S. Che et al., [Rodinia: A Benchmark Suite for Heterogeneous Computing](https://www.cs.virginia.edu/~skadron/Papers/rodinia_iiswc09.pdf), IISWC 2009.
- S. Che et al., [A Characterization of the Rodinia Benchmark Suite with Comparison to Contemporary CMP Workloads](https://www.cs.virginia.edu/~skadron/Papers/rodinia_iiswc10.pdf), IISWC 2010.
- [Official release notes and downloads](https://www.cs.virginia.edu/~skadron/lava/rodinia/downloads.html).
- [Preserved local Rodinia license](../workloads/rodinia/LICENSE). Individual applications and bundled libraries may carry additional license terms; retain their notices.
