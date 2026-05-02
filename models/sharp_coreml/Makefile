.DEFAULT_GOAL := build

ROOT_DIR := $(CURDIR)

OUTPUT ?= $(ROOT_DIR)/dist/SharpGaussianPredictor.mlpackage
CHECKPOINT ?= $(ROOT_DIR)/checkpoints/sharp_2572gikvuh.pt
TARGET ?= iOS17
PRECISION ?= float16
COMPUTE_UNIT ?= cpu_and_gpu
TRACE_DEVICE ?= cpu
IMAGE_SIZE ?= 1536
DISPARITY_FACTOR ?= 1.0
COMPRESSION ?= none
PYTHON_VERSION ?= 3.12
VENV ?= $(ROOT_DIR)/.venv
REPO_DIR ?= $(ROOT_DIR)/.external/ml-sharp
SAMPLE_IMAGE ?= coala.jpg
SAMPLE_IMAGE_URL ?= https://unsplash.com/photos/P3sEj29SHD8/download?force=true

COMMON_ENV = \
	PYTHON_VERSION="$(PYTHON_VERSION)" \
	VENV_DIR="$(VENV)" \
	SHARP_REPO_DIR="$(REPO_DIR)" \
	CHECKPOINT_PATH="$(CHECKPOINT)" \
	OUTPUT_PATH="$(OUTPUT)" \
	MINIMUM_DEPLOYMENT_TARGET="$(TARGET)" \
	PRECISION="$(PRECISION)" \
	COMPUTE_UNIT="$(COMPUTE_UNIT)" \
	TRACE_DEVICE="$(TRACE_DEVICE)" \
	IMAGE_SIZE="$(IMAGE_SIZE)" \
	DISPARITY_FACTOR="$(DISPARITY_FACTOR)" \
	COMPRESSION="$(COMPRESSION)"

.PHONY: build all setup download-input convert convert-cpu convert-ane convert-int8 convert-int4 convert-palettize4 compress-int8 compress-int4 compress-palettize4 benchmark example-ply example-python-ply help

build all convert:
	$(COMMON_ENV) scripts/build_sharp_coreml.sh

download-input:
	@if [ ! -e "$(SAMPLE_IMAGE)" ]; then curl -L --fail --output "$(SAMPLE_IMAGE)" "$(SAMPLE_IMAGE_URL)"; fi

setup:
	$(COMMON_ENV) scripts/build_sharp_coreml.sh --setup-only

convert-cpu:
	$(COMMON_ENV) COMPUTE_UNIT="cpu_only" scripts/build_sharp_coreml.sh --skip-download

convert-ane:
	$(COMMON_ENV) COMPUTE_UNIT="all" scripts/build_sharp_coreml.sh --skip-download

convert-int8:
	$(COMMON_ENV) COMPRESSION="linear-int8" OUTPUT_PATH="$(ROOT_DIR)/dist/SharpGaussianPredictor-int8.mlpackage" scripts/build_sharp_coreml.sh --skip-download

convert-int4:
	$(COMMON_ENV) MINIMUM_DEPLOYMENT_TARGET="iOS18" COMPRESSION="linear-int4" OUTPUT_PATH="$(ROOT_DIR)/dist/SharpGaussianPredictor-int4.mlpackage" scripts/build_sharp_coreml.sh --skip-download

convert-palettize4:
	$(COMMON_ENV) MINIMUM_DEPLOYMENT_TARGET="iOS18" COMPRESSION="palettize-4-uniform" OUTPUT_PATH="$(ROOT_DIR)/dist/SharpGaussianPredictor-palettize4.mlpackage" scripts/build_sharp_coreml.sh --skip-download

compress-int8:
	@if [ ! -x "$(VENV)/bin/python" ]; then echo 'Missing venv: run make setup first'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	"$(VENV)/bin/python" scripts/compress_coreml_model.py \
		--input "$(MODEL)" \
		--output "$(ROOT_DIR)/dist/SharpGaussianPredictor-int8.mlpackage" \
		--compression linear-int8 \
		--compute-unit "$(COMPUTE_UNIT)"

compress-int4:
	@if [ ! -x "$(VENV)/bin/python" ]; then echo 'Missing venv: run make setup first'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	"$(VENV)/bin/python" scripts/compress_coreml_model.py \
		--input "$(MODEL)" \
		--output "$(ROOT_DIR)/dist/SharpGaussianPredictor-int4.mlpackage" \
		--compression linear-int4 \
		--compute-unit "$(COMPUTE_UNIT)"

compress-palettize4:
	@if [ ! -x "$(VENV)/bin/python" ]; then echo 'Missing venv: run make setup first'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	"$(VENV)/bin/python" scripts/compress_coreml_model.py \
		--input "$(MODEL)" \
		--output "$(ROOT_DIR)/dist/SharpGaussianPredictor-palettize4.mlpackage" \
		--compression palettize-4-uniform \
		--compute-unit "$(COMPUTE_UNIT)"

MODEL ?= $(OUTPUT)
INPUT ?= $(SAMPLE_IMAGE)
PLY ?= $(ROOT_DIR)/example/out.ply
PREDICTION_COUNT ?= 1
SWIFT_SCRATCH_PATH ?= $(ROOT_DIR)/.swift-build-current
SWIFT_CLANG_MODULE_CACHE_PATH ?= $(SWIFT_SCRATCH_PATH)/clang-module-cache
SWIFT_TMPDIR ?= $(ROOT_DIR)/.tmp/

benchmark: download-input
	@if [ -z "$(INPUT)" ]; then echo 'Usage: make benchmark INPUT=/path/to/image.jpg'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	@mkdir -p "$(SWIFT_CLANG_MODULE_CACHE_PATH)" "$(SWIFT_TMPDIR)"
	CLANG_MODULE_CACHE_PATH="$(SWIFT_CLANG_MODULE_CACHE_PATH)" TMPDIR="$(SWIFT_TMPDIR)" swift run --disable-sandbox --package-path example/swift --scratch-path "$(SWIFT_SCRATCH_PATH)" -c release SharpCoreMLExample \
		--model "$(MODEL)" \
		--input "$(INPUT)" \
		--benchmark-only \
		--prediction-count "$(PREDICTION_COUNT)" \
		--compute-unit "$(COMPUTE_UNIT)" \
		--image-size "$(IMAGE_SIZE)"

example-ply: download-input
	@if [ -z "$(INPUT)" ]; then echo 'Usage: make example-ply INPUT=/path/to/image.jpg'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	@mkdir -p "$(SWIFT_CLANG_MODULE_CACHE_PATH)" "$(SWIFT_TMPDIR)"
	CLANG_MODULE_CACHE_PATH="$(SWIFT_CLANG_MODULE_CACHE_PATH)" TMPDIR="$(SWIFT_TMPDIR)" swift run --disable-sandbox --package-path example/swift --scratch-path "$(SWIFT_SCRATCH_PATH)" -c release SharpCoreMLExample \
		--model "$(MODEL)" \
		--input "$(INPUT)" \
		--output "$(PLY)" \
		--prediction-count "$(PREDICTION_COUNT)" \
		--compute-unit "$(COMPUTE_UNIT)" \
		--image-size "$(IMAGE_SIZE)"

example-python-ply: download-input
	@if [ -z "$(INPUT)" ]; then echo 'Usage: make example-python-ply INPUT=/path/to/image.jpg'; exit 2; fi
	@if [ ! -e "$(MODEL)" ]; then echo 'Missing model: $(MODEL). Run make first, or pass MODEL=/path/to/model.mlpackage'; exit 2; fi
	$(MAKE) setup
	$(COMMON_ENV) "$(VENV)/bin/python" example/predict_ply.py \
		--model "$(MODEL)" \
		--input "$(INPUT)" \
		--output "$(PLY)" \
		--repo-dir "$(REPO_DIR)" \
		--compute-unit "$(COMPUTE_UNIT)" \
		--image-size "$(IMAGE_SIZE)"

help:
	@printf '%s\n' \
		'Targets:' \
		'  make              Build dist/SharpGaussianPredictor.mlpackage using cpu_and_gpu.' \
		'  make setup        Install uv/Python dependencies only.' \
		'  make download-input  Download the standard Unsplash sample to coala.jpg.' \
		'  make convert      Same as make build.' \
		'  make convert-cpu  Convert with Core ML compute unit cpu_only.' \
		'  make convert-ane  Convert with Core ML compute unit all; may trigger NECompilerS.' \
		'  make convert-int8  Convert with linear int8 weight compression.' \
		'  make convert-int4  Convert with linear int4 weight compression; requires iOS18 target.' \
		'  make convert-palettize4  Convert with 4-bit uniform palettization; requires iOS18 target.' \
		'  make compress-int8  Compress existing MODEL to models/*-int8.mlpackage.' \
		'  make compress-int4  Compress existing iOS18+ MODEL to models/*-int4.mlpackage.' \
		'  make compress-palettize4  Compress existing iOS18+ MODEL to models/*-palettize4.mlpackage.' \
		'  make benchmark    Run Swift/Core ML prediction only, no PLY write.' \
		'  make example-ply  Run Swift/Core ML on coala.jpg and write example/out.ply.' \
		'  make example-python-ply  Run the Python validation example.' \
		'' \
		'Common overrides:' \
		'  make TARGET=macOS14 OUTPUT=/tmp/Sharp.mlpackage' \
		'  make COMPUTE_UNIT=cpu_and_gpu PRECISION=float16' \
		'  make IMAGE_SIZE=1536 TRACE_DEVICE=cpu' \
		'  make benchmark PREDICTION_COUNT=2' \
		'  make benchmark INPUT=/tmp/image.jpg PREDICTION_COUNT=2' \
		'  make benchmark INPUT=/tmp/image.jpg MODEL=dist/SharpGaussianPredictor-palettize4.mlpackage' \
		'  make example-ply INPUT=/tmp/image.jpg PLY=/tmp/out.ply'
