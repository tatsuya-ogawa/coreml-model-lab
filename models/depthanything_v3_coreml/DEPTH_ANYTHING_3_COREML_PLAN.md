# Depth Anything 3 Core ML Validation Plan

Created: 2026-05-01

Reference repositories and docs:

- [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [CLI docs](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/CLI.md)
- [API docs](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/API.md)
- [Benchmark docs](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/BENCHMARK.md)

## Goal

Validate whether Depth Anything 3 can be converted to Core ML with the same level of evidence used for SHARP.

Items to validate:

- PyTorch or official CLI baseline output
- Core ML `mlprogram` conversion
- Swift/Core ML load time, prediction time, and memory
- `cpu_and_gpu` as the default compute-unit policy
- `fp16`, `int8`, `int4`, and `palettize4` variants
- Practical viability on iPhone hardware

The first target is depth output only. DA3 Gaussian/PLY paths often require Giant/Nested variants, which are too heavy for the initial iPhone-oriented validation pass.

## Assumptions

Model scale and initial suitability from the official README:

| Model | Size | License | Initial candidate |
| --- | ---: | --- | --- |
| `depth-anything/DA3-SMALL` | 0.08B | Apache 2.0 | Yes |
| `depth-anything/DA3-BASE` | 0.12B | Apache 2.0 | Yes |
| `depth-anything/DA3-LARGE-1.1` | 0.35B | CC BY-NC 4.0 | Later |
| `depth-anything/DA3-GIANT-1.1` | 1.15B | CC BY-NC 4.0 | No for the first iPhone pass |
| `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | 1.40B | CC BY-NC 4.0 | No for the first iPhone pass |

The official API docs expose Gaussian Splatting export through `infer_gs=True`, requiring `da3-giant` or `da3nested-giant-large`. Even if PLY/3DGS is the final goal, first establish the Core ML conversion path with Small/Base.

Core ML constraints:

- Use `convert_to="mlprogram"`.
- Save `.mlpackage`; `mlprogram` is the internal Core ML representation.
- Use `skip_model_load=True` during conversion to avoid entering `NECompilerS`.
- Default to `ct.ComputeUnit.CPU_AND_GPU`.
- Do not start with `.all`; Neural Engine compilation can stall.
- Do not expect Core ML FP8/FP4 activation execution from this path. The practical low-bit checks are weight compression modes: int8, int4, and palettization.
- Treat 4-bit variants as iOS18 / macOS15+ experiments.

## Phase 1: Bootstrap The Workspace

```bash
mkdir -p ./da3-coreml
cd ./da3-coreml

git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git .external/Depth-Anything-3

uv venv --python 3.12
uv pip install -U pip setuptools wheel
uv pip install torch torchvision coremltools numpy pillow psutil huggingface_hub
uv pip install -e .external/Depth-Anything-3
```

On Apple Silicon, do not install `xformers` at the start. The official README is CUDA-oriented, but this validation prioritizes whether the model can load and run on CPU/MPS for Core ML conversion. Defer `gsplat` until the Gaussian head phase.

## Phase 2: Build An Official CLI Baseline

Use the repository standard input `coala.jpg`.

```bash
make download-input
cp coala.jpg ./input.jpg
mkdir -p runs/baseline-small
```

Run Small on CPU first:

```bash
/usr/bin/time -l uv run da3 image ./input.jpg \
  --model-dir depth-anything/DA3-SMALL \
  --device cpu \
  --process-res 504 \
  --export-format mini_npz-depth_vis-glb \
  --export-dir runs/baseline-small
```

Then check whether MPS works:

```bash
/usr/bin/time -l uv run da3 image ./input.jpg \
  --model-dir depth-anything/DA3-SMALL \
  --device mps \
  --process-res 504 \
  --export-format mini_npz-depth_vis-glb \
  --export-dir runs/baseline-small-mps
```

Record:

- whether the command completes
- output file list
- whether `scene.glb` opens
- `mini_npz` shape and dtype
- wall time
- maximum resident set size
- depth visualization quality

## Phase 3: Fix API Shapes

Do not convert the full official CLI to Core ML. Keep image loading, resize, and export logic in Swift or Python, and convert only the Torch model path required for inference.

First inspect the model object:

```bash
uv run python - <<'PY'
from depth_anything_3.api import DepthAnything3

model = DepthAnything3.from_pretrained("depth-anything/DA3-SMALL")
print(model)
print(type(model))
PY
```

Then inspect one-image API output shape:

```bash
uv run python - <<'PY'
from depth_anything_3.api import DepthAnything3

model = DepthAnything3.from_pretrained("depth-anything/DA3-SMALL")
prediction = model.inference(
    ["./input.jpg"],
    export_dir="runs/api-shape",
    export_format="mini_npz-depth_vis",
    process_res=504,
)
print(type(prediction))
if isinstance(prediction, dict):
    print(prediction.keys())
    for key, value in prediction.items():
        if hasattr(value, "shape"):
            print(key, value.shape, getattr(value, "dtype", None))
        else:
            print(key, type(value))
else:
    print(prediction)
PY
```

Initial Core ML output scope:

- `depth`: `[1, H, W]` or `[H, W]`
- `conf`: include only if it can be extracted cleanly as `[1, H, W]`

Do not include `extrinsics`, `intrinsics`, GLB, or PLY-equivalent postprocessing in the first Core ML model.

## Phase 4: Create The Core ML Conversion Script

Create:

```text
scripts/export_da3_coreml.py
```

Conversion script policy:

```python
import coremltools as ct

mlmodel = ct.convert(
    traced_or_exported_model,
    convert_to="mlprogram",
    inputs=[
        ct.TensorType(
            name="image",
            shape=(1, 3, image_size, image_size),
            dtype=np.float32,
        )
    ],
    outputs=[ct.TensorType(name="depth")],
    minimum_deployment_target=ct.target.iOS17,
    compute_units=ct.ComputeUnit.CPU_AND_GPU,
    skip_model_load=True,
)
mlmodel.save(output_path)
```

Important details:

- Start from `process_res=504`. Raise resolution only after Core ML conversion works.
- Defer multi-view and video. Start with fixed `N=1` monocular depth.
- If TorchScript tracing fails, evaluate `torch.export`, ONNX, or splitting internal submodules.
- Do not trace the full `DepthAnything3.inference()` method.

## Phase 5: Makefile Targets

Keep target names aligned with the SHARP workspace:

```make
MODEL_ID ?= depth-anything/DA3-SMALL
IMAGE_SIZE ?= 504
TARGET ?= iOS17
PRECISION ?= float16
COMPUTE_UNIT ?= cpu_and_gpu
MODEL ?= dist/DA3SmallDepth.mlpackage

setup:
	git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git .external/Depth-Anything-3 || true
	uv venv --python 3.12
	uv pip install -U pip setuptools wheel
	uv pip install torch torchvision coremltools numpy pillow psutil huggingface_hub
	uv pip install -e .external/Depth-Anything-3

baseline-small:
	uv run da3 image ./input.jpg --model-dir "$(MODEL_ID)" --device cpu --process-res "$(IMAGE_SIZE)" --export-format mini_npz-depth_vis-glb --export-dir runs/baseline-small

api-shape:
	uv run python scripts/inspect_da3_api.py --model-id "$(MODEL_ID)" --input ./input.jpg --image-size "$(IMAGE_SIZE)"

build:
	uv run python scripts/export_da3_coreml.py --model-id "$(MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output "$(MODEL)" --target "$(TARGET)" --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)"

benchmark:
	swift run --package-path example/swift -c release DA3CoreMLExample --model "$(MODEL)" --input ./input.jpg --prediction-count 2 --compute-unit "$(COMPUTE_UNIT)" --image-size "$(IMAGE_SIZE)"
```

## Phase 6: Swift Validation

Swift example responsibilities:

- load `.mlpackage` or `.mlmodelc`
- set `MLModelConfiguration.computeUnits = .cpuAndGPU`
- load images with orientation via Core Image
- resize to `504 x 504`
- build RGB NCHW `MLMultiArray<Float32>`
- call `MLModel.prediction(from:)` for `PREDICTION_COUNT` runs
- print min/max/mean for the depth output
- optionally save a depth preview PNG
- report resident, footprint, and peak memory with `task_vm_info`

Do not include these in the first Swift pass:

- DA3 full export pipeline
- GLB export
- camera estimation
- Gaussian splatting
- PLY export

Adding those early would mix Core ML conversion risk with postprocessing bugs. Start with only the depth map.

## Phase 7: Compression Matrix

Compare variants with the same input and `PREDICTION_COUNT=2`.

| Model | target | compression | size | load | pred1 | pred2 | resident peak | footprint peak | parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| fp16 | iOS17 | none | TBD | TBD | TBD | TBD | TBD | TBD | vs PyTorch |
| int8 | iOS17 | linear-int8 | TBD | TBD | TBD | TBD | TBD | TBD | vs PyTorch |
| int4 | iOS18 | linear-int4 | TBD | TBD | TBD | TBD | TBD | TBD | vs PyTorch |
| palettize4 | iOS18 | palettize-4-uniform | TBD | TBD | TBD | TBD | TBD | TBD | vs PyTorch |

SHARP showed that linear int4 could abort during MPS inference while palettize4 completed. For DA3, record conversion success separately from runtime success.

Parity metrics:

```text
mean_abs_error(depth_coreml, depth_torch)
max_abs_error(depth_coreml, depth_torch)
relative_mean_abs_error
```

Also record visual differences in the depth preview.

## Phase 8: iPhone Decision Criteria

First satisfy these on macOS:

- `.mlpackage` conversion completes
- Swift example completes two consecutive predictions
- second prediction time does not regress sharply
- footprint peak is within an acceptable range
- depth output broadly matches the PyTorch baseline

Then validate on iPhone:

- include `.mlmodelc` in the Xcode build to avoid first-launch compilation
- confirm startup, load, and prediction with `.cpuAndGPU`
- inspect Memory and Metal System Trace in Instruments
- run at least three consecutive predictions to observe thermal throttling
- try `.all` only as a final separate experiment

## Phase 9: Gaussian / PLY Follow-Up

Only attempt DA3 3DGS/PLY paths after depth-only validation is complete.

Validation order:

1. Generate official CLI `gs_ply` output from `DA3-GIANT-1.1` or `DA3NESTED-GIANT-LARGE-1.1`.
2. Inspect output format and required tensors.
3. Check whether the Core ML scope can be split into encoder, depth/ray head, and GS head.
4. Re-check model size and license constraints for iPhone use.

Expected command:

```bash
uv run da3 image ./input.jpg \
  --model-dir depth-anything/DA3-GIANT-1.1 \
  --device cpu \
  --process-res 504 \
  --export-format mini_npz-gs_ply \
  --export-dir runs/giant-gs
```

Treat this phase as an official-output compatibility check first, not an immediate iPhone deployment path.

## Initial Implementation Order

1. Create the official CLI baseline for `DA3-SMALL`.
2. Fix `depth` shape and preprocessing conditions through the Python API.
3. Wrap and trace only the Torch model path.
4. Save an `fp16 mlprogram` with `skip_model_load=True`.
5. Build the Swift depth-only benchmark.
6. Add `int8` and `palettize4`.
7. Measure `.cpuAndGPU` on real iPhone hardware.
8. If time allows, expand to `DA3-BASE`, `DA3-LARGE-1.1`, and Gaussian/PLY paths.

## Deliverables

Target outputs:

```text
models/depthanything_v3_coreml/
  README.md
  Makefile
  scripts/export_da3_coreml.py
  scripts/inspect_da3_api.py
  example/swift/
  dist/DA3SmallDepth.mlpackage
  runs/benchmark.md
```

`runs/benchmark.md` should record model size, load time, prediction time, resident memory, footprint, and depth error against the PyTorch baseline.
