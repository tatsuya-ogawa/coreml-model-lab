# AGENTS.md

This repository is a shared workspace for converting research models to Core ML `mlprogram` format and validating performance through Swift/Core ML. Before changing conversion scripts, Makefiles, benchmark records, or documentation, read [skills/coreml-conversion-benchmark/SKILL.md](skills/coreml-conversion-benchmark/SKILL.md).

## Scope

- `models/sharp_coreml/`: converts Apple's SHARP Gaussian predictor to Core ML and validates PLY output plus inference performance.
- `models/depthanything_v3_coreml/`: converts Depth Anything 3 depth-only and metric-depth models to Core ML and validates depth previews plus inference performance.
- Add new model workspaces under `models/<model_name>_coreml/`. Keep model-specific conversion code inside each workspace; share only documentation, conventions, and benchmark/reporting workflow at the repository root.
- Each workspace owns its own `.venv`, `.external`, `dist/`, and Swift example.

## Common Rules

- Use `cpu_and_gpu` as the default Core ML compute unit. Use `all` only when explicitly validating Neural Engine compilation because it can spend a long time in `NECompilerS`.
- Convert with `convert_to="mlprogram"` and save `.mlpackage` outputs.
- Avoid Core ML runtime loading during conversion. Python conversion scripts should keep `skip_model_load=True` or the local equivalent.
- Use `float16` as the baseline. Treat `linear-int8`, `linear-int4`, and `palettize-4-uniform` as weight compression, not FP8/FP4 activation compute.
- Treat 4-bit experiments as iOS18 / macOS15+ work. Record conversion success separately from Swift/Core ML inference success.
- Do not put an entire official CLI, visualization pipeline, PLY/GLB export, or postprocessing flow into the Core ML graph. Keep image I/O, resize, normalization, postprocessing, and file output in Python/Swift.
- Record benchmark stages separately: compile, load, preprocess, prediction 1, prediction 2+, resident memory, and physical footprint.
- The standard benchmark input is `coala.jpg` in each workspace. Fetch it from Unsplash with `make download-input`; do not track the downloaded image file.

## Editing Guidance

- Prefer existing `Makefile` targets and Swift examples as entry points. Add a Makefile target before documenting a long one-off command in README files.
- Use `benchmarks/results.jsonl` as the source of truth for cross-model benchmark summaries. Generate `BENCHMARKS.md` with `make benchmark-report`.
- Use root `make benchmark-all` to refresh all standard subdirectory benchmarks. Use `make benchmark-depthanything` or `make benchmark-sharp` for one suite.
- Add new Swift logs with `make benchmark-add LOG=... SUITE=... MODEL_NAME=... VARIANT=...` and include all relevant metadata.
- Treat each workspace's `.external/`, `.venv/`, `.hf/`, `.uv-cache/`, `.swift-build/`, `dist/`, checkpoints, and generated `.mlpackage` outputs as generated artifacts unless the user explicitly asks to edit or track them.
- Benchmark notes such as `runs/benchmark.md` should record commands, model, target, compression, input size, compute unit, measured values, and unmeasured items.
- Keep repository documentation in English. Keep CLI names, feature names, Core ML enums, and file names in their canonical form.
- Use the snake_case workspace names `sharp_coreml` and `depthanything_v3_coreml`. Do not add new documentation with the old hyphenated paths.

## Validation

- For documentation-only changes, check for stale paths, accidental `TODO`, unintended `TBD`, and remaining non-English prose with `rg`.
- For conversion or benchmark changes, run `make swift-build` in the relevant workspace and, when feasible, run `make benchmark ...`. Document any validation that could not be run.
