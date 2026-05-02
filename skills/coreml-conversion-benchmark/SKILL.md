---
name: coreml-conversion-benchmark
description: Use when working in this repository on PyTorch-to-Core ML conversion, Core ML weight compression, Swift/Core ML benchmarking, parity checks, or benchmark documentation for SHARP and Depth Anything 3.
---

# Core ML Conversion Benchmark

This skill defines the shared workflow for this repository. Use it before changing conversion scripts, Makefiles, Swift examples, benchmark records, or README content.

## Repository Map

- `models/sharp_coreml/`: Apple SHARP Gaussian predictor conversion. Input is RGB NCHW plus `disparity_factor`; outputs are Gaussian tensors. Swift example can benchmark or write PLY.
- `models/depthanything_v3_coreml/`: Depth Anything 3 depth conversion. Input is RGB NCHW; optional metric model also takes `focal_pixels`; Swift example writes depth preview PNG and timing stats.

## Core ML Defaults

- Convert to `mlprogram` and save `.mlpackage`.
- Use `float16` unless the task explicitly asks for `float32`.
- Use `cpu_and_gpu` for conversion and Swift benchmark defaults.
- Keep `skip_model_load=True` or equivalent during conversion to avoid runtime compile stalls.
- Treat `linear-int8`, `linear-int4`, and `palettize-4-uniform` as Core ML weight compression, not low-bit activation compute.
- Use iOS17 as the normal target and iOS18/macOS15 for 4-bit experiments.

## Conversion Workflow

1. Keep each model workspace under the top-level `models/` directory.
2. Keep upstream model code in `.external/` and local Python dependencies in `.venv/`.
3. Wrap only the tensor forward pass needed for deployment.
4. Keep image I/O, orientation, resize, normalization, visualization, PLY/GLB export, and report writing outside the Core ML graph.
5. Fix input and output names in documentation whenever they are part of the app contract.
6. Save generated `.mlpackage` outputs under the workspace `dist/` directory and do not assume they are tracked.

## Benchmark Workflow

1. Use the model-specific `Makefile` target before adding new ad hoc commands.
2. Use `coala.jpg` as the standard sample input. Download it with `make download-input`; do not track the downloaded image file.
3. Run Swift/Core ML examples with explicit `MODEL`, `INPUT`, `IMAGE_SIZE`, `PREDICTION_COUNT`, and `COMPUTE_UNIT` when comparing variants.
4. Record compile/load separately from prediction. Record prediction 1 separately from later predictions.
5. Capture resident and physical footprint peaks when the Swift example exposes them.
6. Use root `make benchmark-all` to run the standard benchmark entries for all subprojects and refresh the root report.
7. For one-off runs, capture stdout to a log file, then append it with `make benchmark-add LOG=... SUITE=... MODEL_NAME=... VARIANT=...`.
8. Regenerate the root report with `make benchmark-report`; do not hand-edit `BENCHMARKS.md` except to debug the renderer.
9. For parity, compare against PyTorch or the official CLI baseline and record the method, not just "looks good".

## Model-Specific Notes

SHARP:

- Required Core ML inputs are `image` and `disparity_factor`.
- Preserve SHARP preprocessing in app code: EXIF orientation, focal length estimation, 1536 square resize, and `disparity_factor = focalLengthPixels / originalWidth`.
- Outputs are in SHARP's NDC-space Gaussian convention. Metric PLY output requires unprojection/postprocessing outside the model.
- Prefer `palettize-4-uniform` before linear int4 for 4-bit runtime experiments.

Depth Anything 3:

- Start with `DA3-SMALL` depth-only at `IMAGE_SIZE=504`.
- The metric model uses `DA3METRIC-LARGE`, output name `metric_depth`, and input `focal_pixels`.
- Disable or keep sky postprocess intentionally and document that choice.
- Gaussian/PLY/3DGS paths require larger DA3 variants and should stay separate from the first depth-only Core ML path.

## Documentation Rules

- Put user-facing repo overview in the root `README.md`.
- Put model-specific commands and input/output contracts in each subproject README.
- Put machine-readable summary records in `benchmarks/results.jsonl`.
- Put the generated cross-model report in `BENCHMARKS.md`.
- Put model-specific raw notes in `runs/benchmark.md` or an equivalent benchmark log.
- Use the snake_case workspace paths `models/sharp_coreml` and `models/depthanything_v3_coreml`.
