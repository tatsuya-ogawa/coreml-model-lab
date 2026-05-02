# Depth Anything 3 Core ML Benchmark

Input: legacy sample image. New benchmark runs should use `coala.jpg`.

Image size: `504`

Prediction count: `2`

Compute unit: `cpu_and_gpu`

| Model | Target | Compression | Size | Compile | Load | Pred 1 | Pred 2 | Resident Peak | Footprint Peak | Parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fp16 | iOS17 | none | 66M | 154.963 ms | 463.441 ms | 3120.795 ms | 35.226 ms | 235.7 MiB | 258.6 MiB | TBD |
| int8 | iOS17 | linear-int8 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| int4 | iOS18 | linear-int4 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| palettize4 | iOS18 | palettize-4-uniform | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Commands

```bash
make setup
make hf-download
make build
make benchmark
make convert-int8
make MODEL=dist/DA3SmallDepth-int8.mlpackage benchmark
make convert-palettize4
make MODEL=dist/DA3SmallDepth-palettize4.mlpackage benchmark
```

## Metric Commands

`DA3METRIC-LARGE` is exported as a separate Core ML model with two inputs:

- `image`: normalized RGB NCHW tensor.
- `focal_pixels`: average focal length in processed-image pixels.

The Core ML graph returns `metric_depth = raw_depth * focal_pixels / 300`.

```bash
make hf-download-metric
make build-metric
make benchmark-metric FOCAL_PIXELS=300
make convert-metric-int8
make METRIC_MODEL=dist/DA3MetricLargeDepth-int8.mlpackage benchmark-metric FOCAL_PIXELS=300
make convert-metric-palettize4
make METRIC_MODEL=dist/DA3MetricLargeDepth-palettize4.mlpackage benchmark-metric FOCAL_PIXELS=300
```

| Model | Target | Compression | Focal Pixels | Size | Compile | Load | Pred 1 | Pred 2 | Resident Peak | Footprint Peak | Metric Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| metric-large fp16 | iOS17 | none | 300 | 638M | 154.388 ms | 1651.898 ms | 632.722 ms | 197.031 ms | 1433.7 MiB | 929.3 MiB | meters via `focal_pixels / 300`; focal 600 output was exactly 2x |
| metric-large int8 | iOS17 | linear-int8 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| metric-large palettize4 | iOS18 | palettize-4-uniform | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Parity Notes

Record these against the Python API or official CLI baseline:

```text
mean_abs_error(depth_coreml, depth_torch): TBD
max_abs_error(depth_coreml, depth_torch): TBD
relative_mean_abs_error: TBD
preview_visual_match: TBD
```

## Latest fp16 Run

```text
model: dist/DA3SmallDepth.mlpackage
compute_unit: cpu_and_gpu
image_size: 504
compile_ms: 154.963
load_ms: 463.441
preprocess_ms: 81.062
prediction_1_ms: 3120.795
prediction_2_ms: 35.226
depth_shape: 504x504
depth_min: 0.000000
depth_max: 3.736328
depth_mean: 1.199216
resident_peak_kernel: 247169024 bytes (235.7 MiB)
footprint_peak_sampled: 271172448 bytes (258.6 MiB)
```

## Latest Metric fp16 Run

```text
model: dist/DA3MetricLargeDepth.mlpackage
compute_unit: cpu_and_gpu
image_size: 504
compile_ms: 154.388
load_ms: 1651.898
preprocess_ms: 21.577
focal_pixels: 300.000000
prediction_1_ms: 632.722
prediction_2_ms: 197.031
depth_shape: 504x504
depth_min: 0.000000
depth_max: 4.554688
depth_mean: 1.012091
resident_peak_kernel: 1503363072 bytes (1433.7 MiB)
footprint_peak_sampled: 974406976 bytes (929.3 MiB)
```

## Metric Scale Check

```text
focal_pixels=300 depth_max=4.554688 depth_mean=1.012091
focal_pixels=600 depth_max=9.109375 depth_mean=2.024182
```
