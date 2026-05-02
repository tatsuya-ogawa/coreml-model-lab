#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REPO_URL="${REPO_URL:-https://github.com/apple/ml-sharp.git}"
CHECKPOINT_URL="${CHECKPOINT_URL:-https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT_DIR/.uv-cache}"

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
SHARP_REPO_DIR="${SHARP_REPO_DIR:-$ROOT_DIR/.external/ml-sharp}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$ROOT_DIR/checkpoints/sharp_2572gikvuh.pt}"
OUTPUT_PATH="${OUTPUT_PATH:-$ROOT_DIR/dist/SharpGaussianPredictor.mlpackage}"
MINIMUM_DEPLOYMENT_TARGET="${MINIMUM_DEPLOYMENT_TARGET:-iOS17}"
PRECISION="${PRECISION:-float16}"
COMPUTE_UNIT="${COMPUTE_UNIT:-cpu_and_gpu}"
TRACE_DEVICE="${TRACE_DEVICE:-cpu}"
IMAGE_SIZE="${IMAGE_SIZE:-1536}"
DISPARITY_FACTOR="${DISPARITY_FACTOR:-1.0}"
COMPRESSION="${COMPRESSION:-none}"
COREMLTOOLS_SPEC="${COREMLTOOLS_SPEC:-coremltools>=8.3,<10}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.8.0}"
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.23.0}"
TIMM_SPEC="${TIMM_SPEC:-timm==1.0.20}"
NUMPY_SPEC="${NUMPY_SPEC:-numpy>=1.26,<2}"
SCIPY_SPEC="${SCIPY_SPEC:-scipy==1.16.2}"
PLYFILE_SPEC="${PLYFILE_SPEC:-plyfile==1.1.2}"
PILLOW_HEIF_SPEC="${PILLOW_HEIF_SPEC:-pillow-heif==1.1.1}"
SETUPTOOLS_SCM_SPEC="${SETUPTOOLS_SCM_SPEC:-setuptools-scm>=8,<10}"
SETUP_ONLY=0
SKIP_DOWNLOAD=0
RECREATE_VENV=0
SKIP_MODEL_LOAD=1

usage() {
  cat <<'USAGE'
Build a Core ML package from Apple's SHARP PyTorch checkpoint.

Usage:
  scripts/build_sharp_coreml.sh [options]

Options:
  -o, --output PATH          Output .mlpackage path.
  -c, --checkpoint PATH      Existing or target SHARP .pt checkpoint path.
      --repo-dir PATH        Existing or target apple/ml-sharp checkout path.
      --venv PATH            uv virtualenv path.
      --python VERSION       Python version for uv venv. Default: 3.12.
      --target TARGET        Core ML minimum target, e.g. iOS17, macOS14.
      --precision VALUE      float16 or float32. Default: float16.
      --compute-unit VALUE   all, cpu_only, cpu_and_gpu, or cpu_and_ne. Default: cpu_and_gpu.
      --trace-device VALUE   cpu or mps. Default: cpu.
      --image-size INT       SHARP internal square input size. Default: 1536.
      --disparity-factor F   Example trace disparity factor. Runtime input remains dynamic.
      --compression VALUE    none, linear-int8, linear-int4, palettize-8, palettize-4,
                             or palettize-4-uniform. Default: none.
      --load-model           Load the converted model with Core ML runtime after conversion.
      --skip-download        Do not download the checkpoint if missing.
      --recreate-venv        Recreate the uv virtualenv with --clear.
      --setup-only           Create venv and install Python packages, then stop.
  -h, --help                 Show this help.

Environment overrides:
  UV_CACHE_DIR, PYTHON_VERSION, VENV_DIR, SHARP_REPO_DIR, CHECKPOINT_PATH,
  OUTPUT_PATH, MINIMUM_DEPLOYMENT_TARGET, PRECISION, COMPUTE_UNIT, TRACE_DEVICE,
  COREMLTOOLS_SPEC, TORCH_SPEC, TORCHVISION_SPEC, TIMM_SPEC, NUMPY_SPEC, PILLOW_HEIF_SPEC.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output)
      OUTPUT_PATH="$2"
      shift 2
      ;;
    -c|--checkpoint)
      CHECKPOINT_PATH="$2"
      shift 2
      ;;
    --repo-dir)
      SHARP_REPO_DIR="$2"
      shift 2
      ;;
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --python)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --target)
      MINIMUM_DEPLOYMENT_TARGET="$2"
      shift 2
      ;;
    --precision)
      PRECISION="$2"
      shift 2
      ;;
    --compute-unit)
      COMPUTE_UNIT="$2"
      shift 2
      ;;
    --trace-device)
      TRACE_DEVICE="$2"
      shift 2
      ;;
    --image-size)
      IMAGE_SIZE="$2"
      shift 2
      ;;
    --disparity-factor)
      DISPARITY_FACTOR="$2"
      shift 2
      ;;
    --compression)
      COMPRESSION="$2"
      shift 2
      ;;
    --load-model)
      SKIP_MODEL_LOAD=0
      shift
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --recreate-venv)
      RECREATE_VENV=1
      shift
      ;;
    --setup-only)
      SETUP_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$PRECISION" in
  float16|float32) ;;
  *)
    echo "--precision must be float16 or float32" >&2
    exit 2
    ;;
esac

case "$COMPRESSION" in
  none|linear-int8|linear-int4|palettize-8|palettize-4|palettize-4-uniform) ;;
  *)
    echo "--compression must be none, linear-int8, linear-int4, palettize-8, palettize-4, or palettize-4-uniform" >&2
    exit 2
    ;;
esac

case "$COMPUTE_UNIT" in
  all|cpu_only|cpu_and_gpu|cpu_and_ne) ;;
  *)
    echo "--compute-unit must be all, cpu_only, cpu_and_gpu, or cpu_and_ne" >&2
    exit 2
    ;;
esac

case "$TRACE_DEVICE" in
  cpu|mps) ;;
  *)
    echo "--trace-device must be cpu or mps" >&2
    exit 2
    ;;
esac

echo "[sharp-coreml] root: $ROOT_DIR"
echo "[sharp-coreml] uv cache: $UV_CACHE_DIR"

if [[ ! -d "$SHARP_REPO_DIR/.git" ]]; then
  echo "[sharp-coreml] cloning apple/ml-sharp into $SHARP_REPO_DIR"
  mkdir -p "$(dirname "$SHARP_REPO_DIR")"
  git clone --depth 1 "$REPO_URL" "$SHARP_REPO_DIR"
else
  echo "[sharp-coreml] using existing apple/ml-sharp checkout: $SHARP_REPO_DIR"
fi

if [[ -x "$VENV_DIR/bin/python" && "$RECREATE_VENV" != "1" ]]; then
  echo "[sharp-coreml] using existing uv environment: $VENV_DIR"
else
  echo "[sharp-coreml] creating uv environment: $VENV_DIR"
  if [[ "$RECREATE_VENV" == "1" ]]; then
    uv venv --clear --python "$PYTHON_VERSION" "$VENV_DIR"
  else
    uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
  fi
fi
PYTHON_BIN="$VENV_DIR/bin/python"

echo "[sharp-coreml] installing conversion dependencies"
uv pip install --python "$PYTHON_BIN" \
  "$COREMLTOOLS_SPEC" \
  "$TORCH_SPEC" \
  "$TORCHVISION_SPEC" \
  "$TIMM_SPEC" \
  "$NUMPY_SPEC" \
  "$SCIPY_SPEC" \
  "$PLYFILE_SPEC" \
  "$PILLOW_HEIF_SPEC" \
  "$SETUPTOOLS_SCM_SPEC"

echo "[sharp-coreml] installing apple/ml-sharp source without renderer dependencies"
uv pip install --python "$PYTHON_BIN" --no-build-isolation --no-deps -e "$SHARP_REPO_DIR"

if [[ "$SETUP_ONLY" == "1" ]]; then
  echo "[sharp-coreml] setup complete"
  exit 0
fi

if [[ ! -s "$CHECKPOINT_PATH" ]]; then
  if [[ "$SKIP_DOWNLOAD" == "1" ]]; then
    echo "Checkpoint is missing and --skip-download was set: $CHECKPOINT_PATH" >&2
    exit 1
  fi
  echo "[sharp-coreml] downloading checkpoint to $CHECKPOINT_PATH"
  mkdir -p "$(dirname "$CHECKPOINT_PATH")"
  curl -L --fail --continue-at - --output "$CHECKPOINT_PATH" "$CHECKPOINT_URL"
else
  echo "[sharp-coreml] using checkpoint: $CHECKPOINT_PATH"
fi

mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "[sharp-coreml] converting to Core ML: $OUTPUT_PATH"
"$PYTHON_BIN" "$ROOT_DIR/scripts/convert_sharp_to_coreml.py" \
  --repo-dir "$SHARP_REPO_DIR" \
  --checkpoint "$CHECKPOINT_PATH" \
  --output "$OUTPUT_PATH" \
  --minimum-deployment-target "$MINIMUM_DEPLOYMENT_TARGET" \
  --precision "$PRECISION" \
  --compute-unit "$COMPUTE_UNIT" \
  --trace-device "$TRACE_DEVICE" \
  --image-size "$IMAGE_SIZE" \
  --disparity-factor "$DISPARITY_FACTOR" \
  --compression "$COMPRESSION" \
  --skip-model-load "$SKIP_MODEL_LOAD"

echo "[sharp-coreml] done: $OUTPUT_PATH"
