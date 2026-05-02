PYTHON ?= python3
BENCHMARK_RESULTS ?= benchmarks/results.jsonl
BENCHMARK_REPORT ?= BENCHMARKS.md
STATUS ?= pass
COMPRESSION ?= none
BENCHMARK_PREDICTION_COUNT ?= 2
BENCHMARK_COMPUTE_UNIT ?= cpu_and_gpu
BENCHMARK_PRECISION ?= float16

DA3_IMAGE_SIZE ?= 504
DA3_INPUT ?= coala.jpg
DA3_FOCAL_PIXELS ?= 300
DA3_SMALL_MODEL ?= dist/DA3SmallDepth.mlpackage
DA3_METRIC_MODEL ?= dist/DA3MetricLargeDepth.mlpackage

SHARP_INPUT ?= coala.jpg
SHARP_IMAGE_SIZE ?= 1536
SHARP_MODEL ?= dist/SharpGaussianPredictor.mlpackage
SHARP_SWIFT_SCRATCH_PATH ?= .swift-build-current

.PHONY: download-inputs benchmark-report benchmark-add benchmark-all benchmark-depthanything benchmark-sharp

download-inputs:
	$(MAKE) -C models/depthanything_v3_coreml download-input
	$(MAKE) -C models/sharp_coreml download-input

benchmark-report:
	$(PYTHON) scripts/benchmark_report.py render \
		--results "$(BENCHMARK_RESULTS)" \
		--output "$(BENCHMARK_REPORT)"

benchmark-add:
	$(PYTHON) scripts/benchmark_report.py add \
		--results "$(BENCHMARK_RESULTS)" \
		--log "$(LOG)" \
		--suite "$(SUITE)" \
		--model-name "$(MODEL_NAME)" \
		--variant "$(VARIANT)" \
		--target "$(TARGET)" \
		--precision "$(PRECISION)" \
		--compression "$(COMPRESSION)" \
		--status "$(STATUS)" \
		--size "$(SIZE)" \
		--parity "$(PARITY)" \
		--notes "$(NOTES)" \
		--command-line "$(COMMAND_LINE)" \
		--model-path "$(MODEL_PATH)" \
		--input "$(INPUT)" \
		--image-size "$(IMAGE_SIZE)" \
		--compute-unit "$(COMPUTE_UNIT)" \
		--focal-pixels "$(FOCAL_PIXELS)" \
		--render-output "$(BENCHMARK_REPORT)"

benchmark-all:
	$(MAKE) benchmark-depthanything
	$(MAKE) benchmark-sharp
	$(MAKE) benchmark-report

benchmark-depthanything:
	mkdir -p models/depthanything_v3_coreml/runs
	$(MAKE) -C models/depthanything_v3_coreml download-input
	$(MAKE) -C models/depthanything_v3_coreml benchmark \
		MODEL="$(DA3_SMALL_MODEL)" \
		INPUT="$(DA3_INPUT)" \
		IMAGE_SIZE="$(DA3_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		PREDICTION_COUNT="$(BENCHMARK_PREDICTION_COUNT)" \
		> models/depthanything_v3_coreml/runs/latest-small-fp16.log 2>&1
	$(MAKE) benchmark-add \
		LOG=models/depthanything_v3_coreml/runs/latest-small-fp16.log \
		SUITE=depthanything_v3_coreml \
		MODEL_NAME="DA3 Small Depth" \
		VARIANT=fp16 \
		TARGET=iOS17 \
		PRECISION="$(BENCHMARK_PRECISION)" \
		COMPRESSION=none \
		STATUS=pass \
		SIZE=66M \
		MODEL_PATH="$(DA3_SMALL_MODEL)" \
		INPUT="$(DA3_INPUT)" \
		IMAGE_SIZE="$(DA3_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		COMMAND_LINE="make -C models/depthanything_v3_coreml benchmark MODEL=$(DA3_SMALL_MODEL) INPUT=$(DA3_INPUT) IMAGE_SIZE=$(DA3_IMAGE_SIZE) COMPUTE_UNIT=$(BENCHMARK_COMPUTE_UNIT) PREDICTION_COUNT=$(BENCHMARK_PREDICTION_COUNT)"
	$(MAKE) -C models/depthanything_v3_coreml benchmark-metric \
		METRIC_MODEL="$(DA3_METRIC_MODEL)" \
		INPUT="$(DA3_INPUT)" \
		IMAGE_SIZE="$(DA3_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		PREDICTION_COUNT="$(BENCHMARK_PREDICTION_COUNT)" \
		FOCAL_PIXELS="$(DA3_FOCAL_PIXELS)" \
		> models/depthanything_v3_coreml/runs/latest-metric-fp16.log 2>&1
	$(MAKE) benchmark-add \
		LOG=models/depthanything_v3_coreml/runs/latest-metric-fp16.log \
		SUITE=depthanything_v3_coreml \
		MODEL_NAME="DA3 Metric Large" \
		VARIANT="fp16 metric" \
		TARGET=iOS17 \
		PRECISION="$(BENCHMARK_PRECISION)" \
		COMPRESSION=none \
		STATUS=pass \
		SIZE=638M \
		MODEL_PATH="$(DA3_METRIC_MODEL)" \
		INPUT="$(DA3_INPUT)" \
		IMAGE_SIZE="$(DA3_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		FOCAL_PIXELS="$(DA3_FOCAL_PIXELS)" \
		COMMAND_LINE="make -C models/depthanything_v3_coreml benchmark-metric METRIC_MODEL=$(DA3_METRIC_MODEL) INPUT=$(DA3_INPUT) IMAGE_SIZE=$(DA3_IMAGE_SIZE) COMPUTE_UNIT=$(BENCHMARK_COMPUTE_UNIT) PREDICTION_COUNT=$(BENCHMARK_PREDICTION_COUNT) FOCAL_PIXELS=$(DA3_FOCAL_PIXELS)"

benchmark-sharp:
	mkdir -p models/sharp_coreml/runs
	$(MAKE) -C models/sharp_coreml download-input
	$(MAKE) -C models/sharp_coreml benchmark \
		MODEL="$(SHARP_MODEL)" \
		INPUT="$(SHARP_INPUT)" \
		IMAGE_SIZE="$(SHARP_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		PREDICTION_COUNT="$(BENCHMARK_PREDICTION_COUNT)" \
		SWIFT_SCRATCH_PATH="$(SHARP_SWIFT_SCRATCH_PATH)" \
		> models/sharp_coreml/runs/latest-sharp-fp16.log 2>&1
	$(MAKE) benchmark-add \
		LOG=models/sharp_coreml/runs/latest-sharp-fp16.log \
		SUITE=sharp_coreml \
		MODEL_NAME="SHARP Gaussian Predictor" \
		VARIANT=fp16 \
		TARGET=iOS17 \
		PRECISION="$(BENCHMARK_PRECISION)" \
		COMPRESSION=none \
		STATUS=pass \
		MODEL_PATH="$(SHARP_MODEL)" \
		INPUT="$(SHARP_INPUT)" \
		IMAGE_SIZE="$(SHARP_IMAGE_SIZE)" \
		COMPUTE_UNIT="$(BENCHMARK_COMPUTE_UNIT)" \
		COMMAND_LINE="make -C models/sharp_coreml benchmark MODEL=$(SHARP_MODEL) INPUT=$(SHARP_INPUT) IMAGE_SIZE=$(SHARP_IMAGE_SIZE) COMPUTE_UNIT=$(BENCHMARK_COMPUTE_UNIT) PREDICTION_COUNT=$(BENCHMARK_PREDICTION_COUNT) SWIFT_SCRATCH_PATH=$(SHARP_SWIFT_SCRATCH_PATH)"
