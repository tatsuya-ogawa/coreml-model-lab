# SHARP Core ML

This workspace converts the PyTorch checkpoint from Apple [ml-sharp](https://github.com/apple/ml-sharp) to a Core ML `mlprogram`, then validates Gaussian tensor inference, PLY output, and compression-specific benchmark behavior through Swift/Core ML.

## Setup and Build

```bash
make setup
make
```

The default `make` target:

- clones `apple/ml-sharp` into `.external/ml-sharp`
- creates `.venv` with Python 3.12
- installs only the dependencies needed for conversion, avoiding SHARP renderer dependencies
- downloads `checkpoints/sharp_2572gikvuh.pt`
- writes `dist/SharpGaussianPredictor.mlpackage`

Conversion uses `cpu_and_gpu` and skips Core ML runtime loading. This avoids pushing the large SHARP graph into Neural Engine compilation during conversion, where it can stall in `NECompilerS`.

## Useful Commands

```bash
make download-input
make TARGET=macOS14 OUTPUT=/path/to/Sharp.mlpackage
make COMPUTE_UNIT=cpu_and_gpu PRECISION=float16
make convert-cpu
make convert-int8
make convert-int4
make convert-palettize4
make compress-int8 MODEL=dist/SharpGaussianPredictor.mlpackage
make compress-palettize4 MODEL=dist/SharpGaussianPredictor.mlpackage
make benchmark PREDICTION_COUNT=2
make example-ply
```

`convert-*` reruns PyTorch-to-Core ML conversion before applying compression. `compress-*` reuses an existing `.mlpackage` and only applies weight compression.

## Input and Output Contract

The generated Core ML model is a tensor forward pass, not an image-preprocessing pipeline.

- input `image`: RGB NCHW `float32`, shape `[1, 3, 1536, 1536]`, values in `[0, 1]`
- input `disparity_factor`: `float32`, shape `[1]`, value `focal_length_px / original_image_width`

outputs:

- `mean_vectors`
- `singular_values`
- `quaternions`
- `colors`
- `opacities`

Keep official-CLI-equivalent image loading, EXIF orientation handling, focal length estimation, 1536 square resize, and NDC-to-metric unprojection outside the Core ML model. Use the Swift/Python postprocessing path when metric Gaussian splats or `.ply` output are required.

## PLY and Benchmark

```bash
make example-ply
```

By default this uses `coala.jpg` as input and writes `example/out.ply`. The Swift implementation in `example/swift` runs Core ML inference, applies SHARP-compatible NDC-to-metric unprojection, and serializes PLY output.

Prediction-only benchmark runs:

```bash
make benchmark
make benchmark PREDICTION_COUNT=2
make benchmark MODEL=dist/SharpGaussianPredictor-palettize4.mlpackage PREDICTION_COUNT=2
```

The Swift example prints stage timing and memory footprint. See [example/README.md](example/README.md) for details.

The cross-model benchmark report is generated at [../../BENCHMARKS.md](../../BENCHMARKS.md). To add a new run, capture stdout and append it from the repository root:

```bash
mkdir -p runs
make benchmark PREDICTION_COUNT=2 > runs/latest.log
cd ../..
make benchmark-add \
  LOG=models/sharp_coreml/runs/latest.log \
  SUITE=sharp_coreml \
  MODEL_NAME='SHARP Gaussian Predictor' \
  VARIANT=fp16 \
  TARGET=iOS17 \
  PRECISION=float16 \
  COMPRESSION=none \
  STATUS=pass
```

The standard input `coala.jpg` is downloaded by `make download-input` from [Unsplash photo P3sEj29SHD8](https://unsplash.com/ja/%E5%86%99%E7%9C%9F/%E8%8C%B6%E8%89%B2%E3%81%AE%E6%9C%A8%E3%81%AE%E6%9E%9D%E3%81%AB%E3%81%A8%E3%81%BE%E3%82%8B%E3%82%B3%E3%82%A2%E3%83%A9%E3%81%AE%E3%82%AF%E3%83%9E-P3sEj29SHD8). The image file is intentionally not tracked.

## Licensing

This workspace follows the upstream licensing for Apple [ml-sharp](https://github.com/apple/ml-sharp). The upstream clone downloaded into `.external/ml-sharp` includes both `LICENSE` for the repository code and `LICENSE_MODEL` for the released model checkpoints.

Generated Core ML packages such as `dist/SharpGaussianPredictor*.mlpackage` are derived from the upstream SHARP checkpoint and should be used or redistributed only under the terms allowed by the upstream SHARP model license. This repository does not grant additional model, checkpoint, or redistribution rights.

## Compression Notes

```bash
make convert-int8
make convert-int4
make convert-palettize4
```

These commands validate Core ML weight compression. They are not FP8/FP4 activation compute. Runtime ops execute at the precision supported by Core ML, and weights are decompressed or dequantized as needed.

4-bit weight compression requires an iOS18 / macOS15+ deployment target. On macOS 15 with `cpu_and_gpu`, a linear int4 model can convert successfully but abort during MPS inference, so prefer `convert-palettize4` as the first 4-bit runtime experiment.

## Swift Notes

Use CPU/GPU unless the explicit goal is Neural Engine validation.

```swift
let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU
let model = try MLModel(contentsOf: modelURL, configuration: config)
```

- When adding `.mlpackage` to Xcode, let the build compile it to `.mlmodelc`. For manual loading, run `MLModel.compileModel(at:)` once and load the compiled URL.
- Do not default to `.all`; initial load can enter `NECompilerS` and take a long time.
- Build `MLMultiArray` inputs as RGB channel order, `Float32`, `[1, 3, 1536, 1536]`, normalized to `[0, 1]`.
- Preserve `disparity_factor = focalLengthPixels / originalWidth`.
- Do not run inference on the main thread. Initial load and first prediction are heavy even on CPU/GPU.

## iOS Tryout App

A minimal SwiftUI iOS app is available in [ios_app/](ios_app/). It lets a tester choose the SHARP model variant, compute unit, image, and run inference from a button.

Prepare the generated resources first:

```bash
make
make convert-palettize4
```

Optional variants:

```bash
make convert-int8
make convert-int4
```

Then open [ios_app/SharpCoreMLiOS.xcodeproj](ios_app/SharpCoreMLiOS.xcodeproj) in Xcode, set a signing team, select an iOS 18+ iPhone, and run. After inference succeeds, the app writes a temporary `.ply` and exposes a `Render PLY` screen backed by [MetalSplatter](https://github.com/scier/MetalSplatter). SHARP is memory-heavy; a device-side failure is still useful compatibility data.
