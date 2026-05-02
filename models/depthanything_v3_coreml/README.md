# Depth Anything 3 Core ML

This workspace converts Depth Anything 3 models to Core ML `mlprogram` format and validates depth inference through Swift/Core ML. It uses the same benchmark granularity as SHARP: conversion, compression, load time, prediction time, memory, and parity against PyTorch or the official CLI.

## Targets

| Target | Default output | Notes |
| --- | --- | --- |
| `depth-anything/DA3-SMALL` | `dist/DA3SmallDepth.mlpackage` | First depth-only validation target. Input is RGB NCHW; output is `depth`. |
| `depth-anything/DA3METRIC-LARGE` | `dist/DA3MetricLargeDepth.mlpackage` | Metric-depth validation target. Inputs are RGB NCHW and `focal_pixels`; output is `metric_depth`. |

Gaussian/PLY/3DGS paths often require Giant/Nested variants, so this workspace establishes the depth-only path first.

## Setup

```bash
make setup
```

This target:

- clones `ByteDance-Seed/Depth-Anything-3` into `.external/Depth-Anything-3`
- creates `.venv` with Python 3.12
- installs Python packages needed for Core ML conversion and official API execution
- installs the upstream Depth Anything 3 package in editable mode

If Hugging Face authentication is required:

```bash
make hf-login
```

## Build

Small depth model:

```bash
make build
```

Metric depth model:

```bash
make build-metric
```

Common overrides:

```bash
make build IMAGE_SIZE=504 TARGET=iOS17 PRECISION=float16 COMPUTE_UNIT=cpu_and_gpu
make build MODEL=dist/DA3SmallDepth.mlpackage
make build-metric METRIC_MODEL=dist/DA3MetricLargeDepth.mlpackage
```

The conversion script wraps only the tensor forward pass, not the full official CLI. Image I/O, resize, normalization, and preview generation remain in Swift or Python.

## Benchmark

Small depth:

```bash
make download-input
make benchmark
make MODEL=dist/DA3SmallDepth.mlpackage benchmark PREDICTION_COUNT=2
```

Metric depth:

```bash
make benchmark-metric FOCAL_PIXELS=300
make benchmark-metric FOCAL_PIXELS=600
```

The Swift example prints:

- compile time
- load time
- preprocess time
- prediction time for each run
- depth min/max/mean
- resident memory peak
- physical footprint peak
- normalized depth preview PNG

Historical measurements are in [runs/benchmark.md](runs/benchmark.md).

The cross-model benchmark report is generated at [../../BENCHMARKS.md](../../BENCHMARKS.md). To add a new run, capture stdout and append it from the repository root:

```bash
mkdir -p runs
make benchmark > runs/latest.log
cd ../..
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

The standard input `coala.jpg` is downloaded by `make download-input` from [Unsplash photo P3sEj29SHD8](https://unsplash.com/ja/%E5%86%99%E7%9C%9F/%E8%8C%B6%E8%89%B2%E3%81%AE%E6%9C%A8%E3%81%AE%E6%9E%9D%E3%81%AB%E3%81%A8%E3%81%BE%E3%82%8B%E3%82%B3%E3%82%A2%E3%83%A9%E3%81%AE%E3%82%AF%E3%83%9E-P3sEj29SHD8). The image file is intentionally not tracked.

## Licensing

This workspace follows the upstream licensing for [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) and the Hugging Face model cards/licenses for the selected `depth-anything/*` weights.

Generated Core ML packages such as `dist/DA3SmallDepth*.mlpackage` and `dist/DA3MetricLargeDepth*.mlpackage` are derived from the selected upstream Depth Anything 3 weights and should be used or redistributed only under the terms allowed by the corresponding upstream model license. This repository does not grant additional model, weight, or redistribution rights.

## Compression

Small depth:

```bash
make convert-int8
make convert-int4
make convert-palettize4
make MODEL=dist/DA3SmallDepth-int8.mlpackage benchmark
make MODEL=dist/DA3SmallDepth-palettize4.mlpackage benchmark
```

Metric depth:

```bash
make convert-metric-int8
make convert-metric-palettize4
make METRIC_MODEL=dist/DA3MetricLargeDepth-int8.mlpackage benchmark-metric FOCAL_PIXELS=300
make METRIC_MODEL=dist/DA3MetricLargeDepth-palettize4.mlpackage benchmark-metric FOCAL_PIXELS=300
```

`linear-int8`, `linear-int4`, and `palettize-4-uniform` are Core ML weight compression modes. They are not FP8/FP4 activation compute. Treat 4-bit experiments as iOS18 / macOS15+ work, and record conversion success separately from Swift/Core ML inference success.

## Input and Output Contract

Small depth model:

- input `image`: RGB NCHW `float32`, shape `[1, 3, IMAGE_SIZE, IMAGE_SIZE]`
- output `depth`: `float32` or Core ML runtime dtype, shape equivalent to `[IMAGE_SIZE, IMAGE_SIZE]`

Metric depth model:

- input `image`: RGB NCHW `float32`
- input `focal_pixels`: `float32`, shape `[1]`
- output `metric_depth`: `raw_depth * focal_pixels / 300`

## Useful Commands

```bash
make baseline-small
make api-shape
make metric-api-shape
make swift-build
```

Use `baseline-small` and `api-shape` to confirm PyTorch or official API baselines. When recording parity, include which baseline was used.

## iOS Tryout App

A minimal SwiftUI iOS app is available in [ios_app/](ios_app/). It lets a tester choose the DA3 model, compute unit, image, and run inference from a button.

Prepare the generated resources first:

```bash
make build
make build-metric
```

Then open [ios_app/DepthAnythingCoreMLiOS.xcodeproj](ios_app/DepthAnythingCoreMLiOS.xcodeproj) in Xcode, set a signing team, select an iPhone, and run.
