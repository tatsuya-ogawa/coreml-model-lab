# SHARP Core ML PLY Example

This example runs the generated Core ML model from Swift on one image and writes a
SHARP-compatible `.ply`.

Build the model first:

```bash
make
```

Then run:

```bash
make example-ply
```

The default output is:

```text
example/out.ply
```

You can override paths:

```bash
make example-ply \
  MODEL=/path/to/SharpGaussianPredictor.mlpackage \
  INPUT=/path/to/image.jpg \
  PLY=/path/to/output.ply
```

The default output is `example/out.ply`.

The Swift code lives in `example/swift` and covers:

- loading `.mlpackage` / `.mlmodelc` with `MLModelConfiguration.computeUnits = .cpuAndGPU`
- preparing RGB NCHW `MLMultiArray` input
- computing `disparity_factor`
- running `MLModel.prediction(from:)`
- unprojecting SHARP's NDC-space Gaussians
- writing binary little-endian `.ply`
- printing stage timings plus resident/physical footprint memory

The example intentionally uses `cpu_and_gpu` by default, matching the converter. Using `all` can
trigger Neural Engine compilation and may spend a long time in `NECompilerS`.

The metrics are printed like:

```text
[metrics] compile/load model: 3.942 s | resident 1.53 GiB | footprint 1.47 GiB
[metrics] prediction: 2.992 s | resident 1.60 GiB | footprint 4.59 GiB
[metrics] peak resident 1.89 GiB | peak footprint 4.59 GiB
```

For prediction-only measurements without PLY postprocessing:

```bash
make benchmark
make benchmark PREDICTION_COUNT=2
make benchmark MODEL=dist/SharpGaussianPredictor-palettize4.mlpackage PREDICTION_COUNT=2
```

Mac metrics are useful for spotting obvious problems, but they are not a substitute for running on
the iPhone target. Use the same `Metrics` / `task_vm_info` helper in the app, and validate with
Xcode Instruments because GPU/ANE memory pressure can differ from macOS.

For 4-bit experiments, prefer the palettized model first:

```bash
make convert-palettize4
make benchmark MODEL=dist/SharpGaussianPredictor-palettize4.mlpackage PREDICTION_COUNT=2
```

Core ML does not expose true FP8/FP4 activation compute through this converter path. The int8/int4
targets here are weight compression modes, so runtime behavior depends heavily on Core ML's
dequantization path for each op.

The old Python validation path is still available:

```bash
make example-python-ply
```

The default input is `coala.jpg`, downloaded from [Unsplash photo P3sEj29SHD8](https://unsplash.com/ja/%E5%86%99%E7%9C%9F/%E8%8C%B6%E8%89%B2%E3%81%AE%E6%9C%A8%E3%81%AE%E6%9E%9D%E3%81%AB%E3%81%A8%E3%81%BE%E3%82%8B%E3%82%B3%E3%82%A2%E3%83%A9%E3%81%AE%E3%82%AF%E3%83%9E-P3sEj29SHD8) by `make download-input`. The image file is intentionally not tracked.
