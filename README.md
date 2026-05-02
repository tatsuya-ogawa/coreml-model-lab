# Core ML Conversion and Benchmark Workspace

This repository collects PyTorch-to-Core ML conversion work and Apple-platform benchmark results for research models. The current model workspaces are SHARP and Depth Anything 3. Shared operating rules live in [AGENTS.md](AGENTS.md) and [skills/coreml-conversion-benchmark/SKILL.md](skills/coreml-conversion-benchmark/SKILL.md).

## Layout

| Path | Purpose | Main outputs |
| --- | --- | --- |
| `models/` | Parent directory for model-specific Core ML conversion and benchmark workspaces. | `models/<name>_coreml/` |
| `models/sharp_coreml/` | Converts Apple `ml-sharp` checkpoints to Core ML and validates Gaussian splat tensors plus PLY output. | `dist/SharpGaussianPredictor*.mlpackage`, `example/out.ply` |
| `models/depthanything_v3_coreml/` | Converts Depth Anything 3 depth-only and metric-depth models to Core ML and validates depth previews plus benchmark performance. | `dist/DA3SmallDepth*.mlpackage`, `dist/DA3MetricLargeDepth*.mlpackage`, `runs/*.png` |
| `skills/coreml-conversion-benchmark/` | Shared Codex skill for this repository. Defines conversion, compression, Swift benchmark, and reporting rules. | `SKILL.md` |

## Common Policy

- Use Core ML `mlprogram` models saved as `.mlpackage`.
- Avoid Core ML runtime compilation during conversion by keeping `skip_model_load=True` or the local equivalent.
- Use `cpu_and_gpu` as the default compute unit. Treat `all` as a separate Neural Engine compilation experiment.
- Treat `linear-int8`, `linear-int4`, and `palettize-4-uniform` as weight compression modes. Do not describe them as FP8/FP4 execution.
- Measure `.mlpackage` / `.mlmodelc` compile, load, prediction, and memory behavior through the Swift examples.
- Keep image loading, resize, normalization, depth preview rendering, PLY/GLB export, and other postprocessing outside the Core ML graph.

## Prerequisites

- macOS with Core ML / Swift toolchain
- Xcode Command Line Tools
- `uv`
- Python 3.12
- Network access for upstream repository clones and model/checkpoint downloads
- Hugging Face auth if the selected model requires it

## Sample Image

The standard benchmark input is a koala photo from Unsplash, downloaded as `coala.jpg` in each model workspace. The source image is [Unsplash photo P3sEj29SHD8](https://unsplash.com/ja/%E5%86%99%E7%9C%9F/%E8%8C%B6%E8%89%B2%E3%81%AE%E6%9C%A8%E3%81%AE%E6%9E%9D%E3%81%AB%E3%81%A8%E3%81%BE%E3%82%8B%E3%82%B3%E3%82%A2%E3%83%A9%E3%81%AE%E3%82%AF%E3%83%9E-P3sEj29SHD8).

```bash
make download-inputs
```

`coala.jpg` is a downloaded artifact and is intentionally not tracked by git.

## Licensing

This repository contains conversion scripts, benchmark utilities, and example apps. It does not grant additional rights to upstream model code, checkpoints, generated Core ML packages, or downloaded sample assets.

Each model workspace follows the license terms of its upstream model and any downloaded weights or checkpoints:

- SHARP follows Apple [ml-sharp](https://github.com/apple/ml-sharp), including its repository `LICENSE` and model-specific `LICENSE_MODEL`.
- Depth Anything 3 follows [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) and the Hugging Face model cards/licenses for the selected `depth-anything/*` weights.

Generated `.mlpackage` and `.mlmodelc` files are derived artifacts and should be used or redistributed only when the corresponding upstream model license permits it. The standard `coala.jpg` sample remains subject to Unsplash's terms.

## SHARP Quick Start

```bash
cd models/sharp_coreml
make setup
make
make benchmark PREDICTION_COUNT=2
make example-ply
```

Compression checks:

```bash
make convert-int8
make convert-palettize4
make benchmark MODEL=dist/SharpGaussianPredictor-palettize4.mlpackage PREDICTION_COUNT=2
```

See [models/sharp_coreml/README.md](models/sharp_coreml/README.md) for details.

For a minimal iPhone tryout app, open [models/sharp_coreml/ios_app/SharpCoreMLiOS.xcodeproj](models/sharp_coreml/ios_app/SharpCoreMLiOS.xcodeproj) after generating the model packages. The app lets you choose a SHARP variant, compute unit, image, and run inference from a button.

## Depth Anything 3 Quick Start

```bash
cd models/depthanything_v3_coreml
make setup
make build
make benchmark
```

Metric-depth checks:

```bash
make build-metric
make benchmark-metric FOCAL_PIXELS=300
make benchmark-metric FOCAL_PIXELS=600
```

See [models/depthanything_v3_coreml/README.md](models/depthanything_v3_coreml/README.md) for details. Historical measurements are in [models/depthanything_v3_coreml/runs/benchmark.md](models/depthanything_v3_coreml/runs/benchmark.md).

For a minimal iPhone tryout app, open [models/depthanything_v3_coreml/ios_app/DepthAnythingCoreMLiOS.xcodeproj](models/depthanything_v3_coreml/ios_app/DepthAnythingCoreMLiOS.xcodeproj) after generating the model packages. The app lets you choose the depth model, compute unit, image, and run inference from a button.

## Benchmark Notes

Compare variants with the same input image, `IMAGE_SIZE`, and `COMPUTE_UNIT`. The first prediction often includes compile/cache effects, so use `PREDICTION_COUNT=2` or higher and evaluate prediction 1 separately from steady-state predictions.

The cross-model summary is generated into [BENCHMARKS.md](BENCHMARKS.md). The source data is [benchmarks/results.jsonl](benchmarks/results.jsonl).

```bash
make benchmark-report
```

Run all standard subproject benchmarks and refresh both `benchmarks/results.jsonl` and `BENCHMARKS.md` with:

```bash
make benchmark-all
```

`benchmark-all` downloads each workspace's `coala.jpg` first if it is missing.

Run one suite at a time with:

```bash
make benchmark-depthanything
make benchmark-sharp
```

After saving Swift stdout, append it to the JSONL benchmark records with metadata:

```bash
make benchmark-add \
  LOG=models/depthanything_v3_coreml/runs/latest.log \
  SUITE=depthanything_v3_coreml \
  MODEL_NAME='DA3 Small Depth' \
  VARIANT=fp16 \
  TARGET=iOS17 \
  PRECISION=float16 \
  COMPRESSION=none \
  STATUS=pass
```

Benchmark records should include at least:

- model path / model id
- Core ML target
- precision
- compression
- compute unit
- image size
- compile time
- load time
- prediction times
- resident peak
- footprint peak
- parity notes against a PyTorch or official CLI baseline
