# Benchmark Summary

This file is generated from `benchmarks/results.jsonl`.

Current standard input image is `coala.jpg`, downloaded from Unsplash photo P3sEj29SHD8 by `make download-inputs`.

Regenerate it with:

```bash
make benchmark-report
```

Run the standard benchmarks for all subprojects and refresh this report with:

```bash
make benchmark-all
```

## Headline

| Project | Model | Variant | Status | Target | Compression | Compute | Size | Pred 1 | Steady Pred | Footprint | Notes |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| depthanything_v3_coreml | DA3 Metric Large | fp16 metric | pass | iOS17 | none | cpu_and_gpu | 638M | 281.1 ms | 183.7 ms | 915.4 MiB | N/A |
| depthanything_v3_coreml | DA3 Metric Large | fp16 metric | pass | iOS17 | none | cpu_and_gpu | 638M | 301.1 ms | 194.5 ms | 879.7 MiB | N/A |
| depthanything_v3_coreml | DA3 Small Depth | fp16 | pass | iOS17 | none | cpu_and_gpu | 66M | 132.9 ms | 25.8 ms | 231.6 MiB | N/A |
| depthanything_v3_coreml | DA3 Small Depth | fp16 | pass | iOS17 | none | cpu_and_gpu | 66M | 132.3 ms | 24.6 ms | 225.2 MiB | N/A |
| sharp_coreml | SHARP Gaussian Predictor | fp16 | pass | iOS17 | none | cpu_and_gpu | N/A | 3.708 s | 3.708 s | 4.46 GiB | N/A |
| sharp_coreml | SHARP Gaussian Predictor | fp16 | pass | iOS17 | none | cpu_and_gpu | N/A | 2.896 s | 2.695 s | 4.90 GiB | N/A |

## Latest Detail

| Project | Model | Variant | Hardware | Image | Compile | Load | Preprocess | Predictions | Resident | Footprint | Parity |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| depthanything_v3_coreml | DA3 Metric Large | fp16 metric | N/A | 504, focal 300, legacy sample | 152.1 ms | 1.867 s | 18.7 ms | 281.1 ms, 185.5 ms, 181.9 ms | 1.41 GiB | 915.4 MiB | N/A |
| depthanything_v3_coreml | DA3 Metric Large | fp16 metric | Apple M1 Max / macOS | 504, focal 300, coala.jpg | 149.4 ms | 1.697 s | 9.226 s | 301.1 ms, 194.5 ms | 1.37 GiB | 879.7 MiB | N/A |
| depthanything_v3_coreml | DA3 Small Depth | fp16 | N/A | 504, legacy sample | 150.0 ms | 456.2 ms | 23.0 ms | 132.9 ms, 26.0 ms, 25.7 ms | 214.6 MiB | 231.6 MiB | N/A |
| depthanything_v3_coreml | DA3 Small Depth | fp16 | Apple M1 Max / macOS | 504, coala.jpg | 148.1 ms | 447.3 ms | 9.253 s | 132.3 ms, 24.6 ms | 392.2 MiB | 225.2 MiB | N/A |
| sharp_coreml | SHARP Gaussian Predictor | fp16 | N/A | 1536, legacy sample | N/A | 3.545 s | 126.0 ms | 3.708 s | 1.47 GiB | 4.46 GiB | N/A |
| sharp_coreml | SHARP Gaussian Predictor | fp16 | Apple M1 Max / macOS | 1536, coala.jpg | N/A | 3.685 s | 9.136 s | 2.896 s, 2.695 s | 1.82 GiB | 4.90 GiB | N/A |

## depthanything_v3_coreml

| Model | Variant | Target | Hardware | Precision | Compression | Image Size | Pred 1 | Steady Pred | Memory | Status |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| DA3 Metric Large | fp16 metric | iOS17 | N/A | float16 | none | 504 | 281.1 ms | 183.7 ms | resident 1.41 GiB / footprint 915.4 MiB | pass |
| DA3 Metric Large | fp16 metric | iOS17 | Apple M1 Max / macOS | float16 | none | 504 | 301.1 ms | 194.5 ms | resident 1.37 GiB / footprint 879.7 MiB | pass |
| DA3 Small Depth | fp16 | iOS17 | N/A | float16 | none | 504 | 132.9 ms | 25.8 ms | resident 214.6 MiB / footprint 231.6 MiB | pass |
| DA3 Small Depth | fp16 | iOS17 | Apple M1 Max / macOS | float16 | none | 504 | 132.3 ms | 24.6 ms | resident 392.2 MiB / footprint 225.2 MiB | pass |

## sharp_coreml

| Model | Variant | Target | Hardware | Precision | Compression | Image Size | Pred 1 | Steady Pred | Memory | Status |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| SHARP Gaussian Predictor | fp16 | iOS17 | N/A | float16 | none | 1536 | 3.708 s | 3.708 s | resident 1.47 GiB / footprint 4.46 GiB | pass |
| SHARP Gaussian Predictor | fp16 | iOS17 | Apple M1 Max / macOS | float16 | none | 1536 | 2.896 s | 2.695 s | resident 1.82 GiB / footprint 4.90 GiB | pass |

## Recording A Run

Capture Swift stdout, then append it with metadata:

```bash
mkdir -p models/depthanything_v3_coreml/runs
cd models/depthanything_v3_coreml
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

Use `status` values such as `pass`, `fails_prediction`, `converts_only`, `not_measured`, or `blocked`.
