# Why we chose Clang for workload graph analysis

We chose Clang because we need to derive **logical data transfers and their
dependencies from CUDA source**, including relationships that an execution trace
alone does not establish. Clang gives us a structured, compiler-parsed view of
that source. Our analyzers use that representation to identify buffers, reads,
writes, launches, and dependencies for explicit, supported configurations.

The decision was about the information our simulator needs: which data an
operation requires, which operation produces it, how much logical data moves,
and which branches can remain independent. Execution timestamps answer a
different question: what happened on a particular GPU during a particular run.

## How we arrived at this approach

The repository records two earlier ways of obtaining graphs. We collected CUDA
execution traces with Nsight and converted trace events to graph JSON. We also
built initial Python models that manually described the original workloads.
Those approaches helped establish the workflow and output format, but each had
limits as the foundation for source-dependent transfer graphs.

The trace exports represented observed events and execution order. The manual
models represented relationships that we had written into Python. We wanted the
workload itself to determine those relationships, so changing a supported input
size, kernel argument, access expression, or pointer swap would change the graph
without requiring us to rewrite a workload-specific graph template.

We therefore replaced the original manually specified models with Clang AST
analysis. We subsequently extended that analysis for configured Rodinia inputs,
host feedback, byte regions, and selected C++ constructs. More complex cases led
to an additional experimental backend that uses Clang to instrument source for
bounded CPU execution.

This progression is documented in the [project README](../README.md), the
[transfer model scope](../workloads/TRANSFER_MODELS.md), and the
[native source analysis guide](../workloads/rodinia/NATIVE_SOURCE_ANALYSIS.md).
The alternatives below explain the engineering tradeoffs; they are not a claim
that every alternative was implemented or benchmarked in this project.

## Why the other approaches were insufficient on their own

### Manually specify a graph for each workload

This is a useful way to prototype the simulator format and construct independent
expected results for tests. It also makes a small example easy to explain.

However, the graph then depends on our handwritten model. A change to the CUDA
program can leave the Python graph unchanged and silently stale. Scaling to more
workloads means maintaining a second description of each program's behavior.
We retained manually derived expectations as validation contracts, while moving
graph construction to source analysis.

### Build graphs directly from Nsight traces

Nsight Systems provides observed launches, explicit copies, timestamps, and
stream information. Nsight Compute provides hardware metrics such as measured
SM cycles. These remain useful evidence and measurement sources.

A trace event chain is not automatically a buffer-dependency graph. Two kernels
can execute sequentially on one stream while reading the same input independently.
Their observed order does not establish that the second consumes the first's
output. A kernel event also does not, by itself, specify every global-buffer
region that its source reads and writes. Missing kernel traffic information
cannot be interpreted as zero-byte access.

Using traces as the only graph source would also make graph generation depend
on GPU access, a successful build, a particular input, and profiling tools. We
wanted supported logical graphs to be generated without requiring a GPU run.
We kept profiling as a separate measurement and validation layer.

### Parse CUDA with string matching or a custom lightweight parser

Searching for `cudaMalloc`, `cudaMemcpy`, and launch syntax can help inventory a
program. It does not resolve the relationships needed for our graphs: which
declaration a name refers to, which function a call selects, what an expression's
type is, or how included code, scopes, macros, templates, and pointer expressions
fit together.

A custom parser would require us to reconstruct an increasing subset of CUDA
and C++ language handling. Clang already supplies the parsing and semantic
structure. We still have to implement the memory and dependency analysis, but
we do not also have to build a language front end.

### Start from LLVM IR, PTX, or lower-level instrumentation

Lower-level representations are useful when the target is executed
instructions, optimized memory operations, or hardware behavior. Our immediate
target is a logical transfer graph connected to application buffers, source
arguments, host control flow, and launch sites.

The AST lets us work directly with those source constructs. Starting lower in
the compilation pipeline would require additional reconstruction to connect
operations back to that model. We did not establish that IR or PTX analysis is
unsuitable in general; it was unnecessary complexity for the initial graph
contract. Such approaches could still complement this work if instruction-level
or physical-traffic modeling becomes a requirement.

### Instrument and execute every application on a GPU

Runtime instrumentation can reveal data-dependent behavior for the executed
input, but it adds GPU, build, and instrumentation requirements. It also changes
the analysis question from supported source reasoning to observations of one
execution. We did not choose that as the prerequisite for every logical graph.

For difficult data-dependent applications, we now use an explicitly bounded CPU
source-execution backend. This preserves source-driven host decisions while
making its CPU arithmetic, ABI, synchronization, and input limitations explicit.
It does not substitute CPU timing for GPU measurements.

## What Clang contributes—and what we implement

Clang parses the source and produces an **abstract syntax tree (AST)** with
structured declarations, expressions, types, references, and calls. Our current
AST paths invoke `clang++` with CUDA host-only parsing and JSON AST output.
Analysis-only CUDA declarations let supported source parse without a CUDA
toolkit; those declarations are not a real CUDA runtime.

Clang does **not** directly emit our simulator graph, determine logical transfer
volumes, or measure GPU performance. Our code performs the remaining work:

1. Evaluate supported sizes, arguments, loops, and launch dimensions.
2. Track allocation identity, pointer offsets, aliases, and buffer swaps.
3. Bind launch arguments to kernel parameters and analyze supported accesses.
4. Construct logical input-read and output-write footprints.
5. Add dependencies for overlapping read/write, write/read, and write/write
   hazards, while preserving independent reads and disjoint branches.
6. Represent supported host feedback and synchronization constraints explicitly.
7. Export simulator JSON and separate explanatory/provenance metadata.

A useful example is two kernels that both read buffer `A` and write different
outputs. A sequential trace records one launch after the other. Source analysis
can retain both reads as consumers of `A` without inventing a dependency from
one branch's output to the other branch. If a later kernel consumes both
outputs, the graph can then express the actual join.

Another example is a host loop that swaps two pointers after each iteration.
The analyzer follows the allocations behind those pointers. This matters for
HotSpot3D: the original source downloads the previous buffer after its swap.
Our graph preserves that source behavior rather than assigning the download to
the last kernel merely because it ran most recently.

## Why we kept Clang as the workloads became more complex

The same source representation supports several analysis strategies:

- The [original source model](../cuda_source_model.py) handles supported affine
  accesses and explicit stream/event examples.
- The [configured model](../cuda_configured_model.py) performs bounded AST
  evaluation for fixed scenarios, with selected known-value and object support.
- The [native source model](../cuda_native_source_model.py) uses Clang
  preprocessing and AST-guided rewriting to instrument original device bodies
  and execute complete application drivers on the CPU.

These paths have different execution models and limits; the native backend is
not simply static analysis. Clang remains useful across them because it provides
the source structure from which our instrumentation and analysis are derived.
GPU timings, observed launch counts, and profiler event order do not supply the
source graph's launches, host decisions, or data dependencies.

## Tradeoffs we accepted

Choosing Clang did not make arbitrary CUDA analysis automatic. We still maintain
a CUDA-specific analysis layer, compatibility declarations, bounded evaluators,
and explicit models or contracts for supported operations. Clang AST differences
across versions also require compatibility handling and regression tests.

Unknown addresses, unsupported control flow, or unresolved memory behavior must
fail within the relevant backend rather than produce a guessed complete graph.
The supported scenarios do not establish general numerical correctness,
CUDA/CPU arithmetic or ABI equivalence, full shared-memory correctness, physical
DRAM traffic, or simulator performance. Experimental checked blocks and serial
stream projection have their own documented limits.

The output counts logical byte footprints, not every executed memory
instruction or cache transaction. Source-level independence does not promise
physical GPU overlap. Matching the simulator's JSON schema also does not prove
that simulator execution or its performance model has been validated.

## The resulting separation of responsibilities

**CUDA source and explicit scenario configuration determine graph structure.**
Clang provides the language representation; our analysis implements transfer
and dependency semantics. Independent source contracts and regression tests
check the supported behavior.

**GPU captures supply measurements and execution evidence.** Hardware cycles
and durations remain tied to their captured sources, inputs, and builds. The
existing attachments for the eight additional workloads are labeled reference
measurements where they do not match the smaller or corrected source scenarios;
they are not silently assigned to logical transfer nodes.

**The simulator supplies the architectural performance model.** It determines
how the logical workload executes on its modeled resources. Clang alone does
not supply compute latency, bandwidth, contention, or end-to-end performance.

This separation is why Clang became the foundation: it lets us derive the graph
from the program while keeping observed GPU behavior and simulated performance
as distinct, auditable layers.
