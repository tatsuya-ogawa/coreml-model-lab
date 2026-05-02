HF_MODEL_ID ?= depth-anything/DA3-SMALL
HF_LOCAL_DIR ?= .hf/$(notdir $(HF_MODEL_ID))
HF_MAX_WORKERS ?= 8
MODEL_ID ?= $(HF_LOCAL_DIR)
METRIC_HF_MODEL_ID ?= depth-anything/DA3METRIC-LARGE
METRIC_HF_LOCAL_DIR ?= .hf/$(notdir $(METRIC_HF_MODEL_ID))
METRIC_MODEL_ID ?= $(METRIC_HF_LOCAL_DIR)
IMAGE_SIZE ?= 504
COMPUTE_UNIT ?= cpu_and_gpu
PRECISION ?= float16
TARGET ?= iOS17
MODEL ?= dist/DA3SmallDepth.mlpackage
METRIC_MODEL ?= dist/DA3MetricLargeDepth.mlpackage
SAMPLE_IMAGE ?= coala.jpg
SAMPLE_IMAGE_URL ?= https://unsplash.com/photos/P3sEj29SHD8/download?force=true
INPUT ?= $(SAMPLE_IMAGE)
PREDICTION_COUNT ?= 2
SWIFT_PACKAGE ?= example/swift
FOCAL_PIXELS ?= 300
SWIFT_SCRATCH_PATH ?= $(CURDIR)/.swift-build-current
SWIFT_CLANG_MODULE_CACHE_PATH ?= $(SWIFT_SCRATCH_PATH)/clang-module-cache
SWIFT_TMPDIR ?= $(CURDIR)/.tmp/

.PHONY: clone-da3 setup download-input hf-login hf-download hf-download-metric baseline-small api-shape metric-api-shape build build-metric convert-int8 convert-int4 convert-palettize4 convert-metric-int8 convert-metric-palettize4 compress-int8 compress-int4 compress-palettize4 swift-build benchmark benchmark-metric

clone-da3:
	mkdir -p .external
	test -d .external/Depth-Anything-3 || git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git .external/Depth-Anything-3

download-input:
	@if [ ! -e "$(SAMPLE_IMAGE)" ]; then curl -L --fail --output "$(SAMPLE_IMAGE)" "$(SAMPLE_IMAGE_URL)"; fi

setup: clone-da3
	test -d .venv || uv venv --python 3.12
	uv pip install -U pip setuptools wheel
	uv pip install torch torchvision coremltools "numpy<2" pillow psutil huggingface_hub opencv-python addict safetensors omegaconf einops imageio tqdm matplotlib trimesh typer requests
	uv pip install --no-deps -e .external/Depth-Anything-3

hf-login:
	test -x .venv/bin/hf || (echo "Run 'make setup' first"; exit 1)
	.venv/bin/hf auth login

hf-download:
	test -x .venv/bin/hf || (echo "Run 'make setup' first"; exit 1)
	mkdir -p "$(HF_LOCAL_DIR)"
	.venv/bin/hf download "$(HF_MODEL_ID)" --local-dir "$(HF_LOCAL_DIR)" --max-workers "$(HF_MAX_WORKERS)"

hf-download-metric:
	test -x .venv/bin/hf || (echo "Run 'make setup' first"; exit 1)
	mkdir -p "$(METRIC_HF_LOCAL_DIR)"
	.venv/bin/hf download "$(METRIC_HF_MODEL_ID)" --local-dir "$(METRIC_HF_LOCAL_DIR)" --max-workers "$(HF_MAX_WORKERS)"

baseline-small: hf-download
	mkdir -p runs/baseline-small
	/usr/bin/time -l uv run da3 image "$(INPUT)" --model-dir "$(MODEL_ID)" --device cpu --process-res "$(IMAGE_SIZE)" --export-format mini_npz-depth_vis-glb --export-dir runs/baseline-small

api-shape: hf-download
	uv run python scripts/inspect_da3_api.py --model-id "$(MODEL_ID)" --input "$(INPUT)" --image-size "$(IMAGE_SIZE)"

metric-api-shape: hf-download-metric
	uv run python scripts/inspect_da3_api.py --model-id "$(METRIC_MODEL_ID)" --input "$(INPUT)" --image-size "$(IMAGE_SIZE)" --export-format mini_npz-depth_vis

build: hf-download
	uv run python scripts/export_da3_coreml.py --model-id "$(MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output "$(MODEL)" --target "$(TARGET)" --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)"

build-metric: hf-download-metric
	uv run python scripts/export_da3_coreml.py --model-id "$(METRIC_MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output "$(METRIC_MODEL)" --target "$(TARGET)" --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --metric-depth --disable-sky-postprocess

convert-int8: hf-download
	uv run python scripts/export_da3_coreml.py --model-id "$(MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output dist/DA3SmallDepth-int8.mlpackage --target "$(TARGET)" --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --compression linear-int8

convert-int4: hf-download
	uv run python scripts/export_da3_coreml.py --model-id "$(MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output dist/DA3SmallDepth-int4.mlpackage --target iOS18 --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --compression linear-int4

convert-palettize4: hf-download
	uv run python scripts/export_da3_coreml.py --model-id "$(MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output dist/DA3SmallDepth-palettize4.mlpackage --target iOS18 --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --compression palettize-4-uniform

convert-metric-int8: hf-download-metric
	uv run python scripts/export_da3_coreml.py --model-id "$(METRIC_MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output dist/DA3MetricLargeDepth-int8.mlpackage --target "$(TARGET)" --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --metric-depth --disable-sky-postprocess --compression linear-int8

convert-metric-palettize4: hf-download-metric
	uv run python scripts/export_da3_coreml.py --model-id "$(METRIC_MODEL_ID)" --image-size "$(IMAGE_SIZE)" --output dist/DA3MetricLargeDepth-palettize4.mlpackage --target iOS18 --precision "$(PRECISION)" --compute-unit "$(COMPUTE_UNIT)" --metric-depth --disable-sky-postprocess --compression palettize-4-uniform

compress-int8:
	uv run python scripts/compress_coreml_model.py --input "$(MODEL)" --output dist/DA3SmallDepth-int8.mlpackage --compression linear-int8

compress-int4:
	uv run python scripts/compress_coreml_model.py --input "$(MODEL)" --output dist/DA3SmallDepth-int4.mlpackage --compression linear-int4

compress-palettize4:
	uv run python scripts/compress_coreml_model.py --input "$(MODEL)" --output dist/DA3SmallDepth-palettize4.mlpackage --compression palettize-4-uniform

swift-build:
	@mkdir -p "$(SWIFT_CLANG_MODULE_CACHE_PATH)" "$(SWIFT_TMPDIR)"
	CLANG_MODULE_CACHE_PATH="$(SWIFT_CLANG_MODULE_CACHE_PATH)" TMPDIR="$(SWIFT_TMPDIR)" swift build --package-path "$(SWIFT_PACKAGE)" --scratch-path "$(SWIFT_SCRATCH_PATH)" -c release

benchmark: download-input
	@mkdir -p "$(SWIFT_CLANG_MODULE_CACHE_PATH)" "$(SWIFT_TMPDIR)"
	CLANG_MODULE_CACHE_PATH="$(SWIFT_CLANG_MODULE_CACHE_PATH)" TMPDIR="$(SWIFT_TMPDIR)" swift run --disable-sandbox --package-path "$(SWIFT_PACKAGE)" --scratch-path "$(SWIFT_SCRATCH_PATH)" -c release DA3CoreMLExample --model "$(MODEL)" --input "$(INPUT)" --prediction-count "$(PREDICTION_COUNT)" --compute-unit "$(COMPUTE_UNIT)" --image-size "$(IMAGE_SIZE)" --preview runs/depth_preview.png

benchmark-metric: download-input
	@mkdir -p "$(SWIFT_CLANG_MODULE_CACHE_PATH)" "$(SWIFT_TMPDIR)"
	CLANG_MODULE_CACHE_PATH="$(SWIFT_CLANG_MODULE_CACHE_PATH)" TMPDIR="$(SWIFT_TMPDIR)" swift run --disable-sandbox --package-path "$(SWIFT_PACKAGE)" --scratch-path "$(SWIFT_SCRATCH_PATH)" -c release DA3CoreMLExample --model "$(METRIC_MODEL)" --input "$(INPUT)" --prediction-count "$(PREDICTION_COUNT)" --compute-unit "$(COMPUTE_UNIT)" --image-size "$(IMAGE_SIZE)" --output-name metric_depth --focal-name focal_pixels --focal-pixels "$(FOCAL_PIXELS)" --preview runs/metric_depth_preview.png
