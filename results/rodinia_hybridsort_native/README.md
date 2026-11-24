# hybridsort: bounded source graph and GPU reference evidence

`source_simulator.json` and `source_metadata.json` describe the configured CPU source execution. `graphs/source_simulator.svg` and `.png` render that logical dependency graph.

`gpu_measurements.json` attaches measured per-launch SM cycles and kernel/copy durations from the original archived GPU scenario. `gpu_capture/` preserves the supporting SQLite, original CSV, capture status, GPU log and build commands.

**These GPU measurements are reference evidence, not matched enrichment of this source graph.** The sidecar lists input/source/build/launch-count differences. No mapping or measurement is assigned to source graph nodes. Systems and Compute observations come from separate profiler executions.

See `workloads/rodinia/NATIVE_SOURCE_ANALYSIS.md` for exact scope and reproduction.
