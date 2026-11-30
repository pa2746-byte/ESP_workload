# Reproduce all 23 final graphs

[Open the complete notebook in Colab](https://colab.research.google.com/github/pa2746-byte/ESP_workload/blob/pa2746-byte-sampleworkloads/notebooks/rodinia_end_to_end.ipynb).
Select a T4 GPU and run all cells. Installation needs internet; no source checkout,
previous result ZIP, authentication, or input upload is required. The notebook
embeds a hash-verified snapshot of the analyzer, source programs, configurations
and bounded inputs. The snapshot hashes identify its actual code; its recorded
Git HEAD is the base revision, not a substitute for those file hashes.

The workflow runs fresh Clang source analyses for all 23 workloads, constructs
GPU recipes from those new outputs, runs/builds each GPU program, captures
Systems traces and Compute SM cycles, checks launch agreement and runtime errors,
and writes a `final graphs` folder. It uses the corrected K-means symbol upload
and the selected T4's 40 SMs for Huffman. It does not reuse saved graphs or GPU
measurements. `tools/build_final_graphs.py` now accepts one complete capture ZIP;
a separate retry ZIP is optional for the earlier two-archive workflow.

The last cell downloads an archive containing `final graphs/`, analyzer logs and
metadata, the source snapshot ZIP, and the raw GPU capture ZIP. Each workload has
simulator JSON, PNG/SVG/DOT and per-kernel measurement sidecars. Run the last cell
manually to recover diagnostics after any failure. Partial captures and failures
are retained; they do not produce a successful final package.

This reproduces the documented small scenarios. Heartwall covers initialization;
Leukocyte covers cropped first-frame detection without tracking. Native source
execution is a CPU analysis backend. Their large original AVI files are replaced
in the embedded snapshot by derived one-frame AVIs; derivation hashes and exact
bounded-fixture equality are recorded. These are explicitly derived inputs, not
claims to include the original full videos. Other host/preparation assumptions
remain in the scenario metadata.

Kernel cycles and Systems durations come from separate profiler runs. Matching
launches does not establish complete source/input equivalence, kernel footprints,
every dependency edge, arbitrary-input numerical correctness, or simulator
performance. Hardware-counter permissions can make collection partial.

## Build or update the notebook

Restore original captured source/input staging using the three November 23
archives and the existing hash-verifying staging tool, then run:

```sh
python3 -B tools/prepare_remaining_source_cases.py --archives /path/to/archives --out-dir /tmp/rodinia-original-staging
python3 -B tools/build_end_to_end_notebook.py --staged-dir /tmp/rodinia-original-staging
```

The builder verifies the original hashes, derives the compact video inputs, and
checks their consumed fixtures against the reviewed final scenarios. The notebook
contains no precomputed simulator graphs. Its runtime source runner can also run
a selected `--cases` subset for CPU debugging; the final notebook requires all 23.

Local validation completed all 23 fresh source analyses and renders from the
embedded snapshot; every DAG matched the reviewed final graph. It also checked
all 23 freshly constructed GPU recipes, notebook syntax, snapshot integrity,
rejection of corrupt/incomplete inputs, and single-capture packaging using
explicitly replayed archived profiler evidence (not a new GPU run). Complete execution of this new notebook on Colab/T4 remains to be
verified; existing GPU evidence was collected by the earlier capture notebooks.
