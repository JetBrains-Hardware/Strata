#!/usr/bin/env bash
# Download a DFlash2 drafter from Hugging Face, pack it into a verified Strata DF2P .pack,
# and write dist/<name>.<format>.pack (+ .sha256).
#
# Usage:
#   ./prepare-dflash2-model.sh
#   ./prepare-dflash2-model.sh https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2
#   ./prepare-dflash2-model.sh --hf incoai/Qwen4-35B-A3B-DFlash2 --format q4_0-selq4
#   ./prepare-dflash2-model.sh --local-dir incoai-dflash2
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${REPO_ROOT}/tools/junie/package_dflash2_hf.py"
DEFAULT_HF="https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2"

show_usage() {
  cat <<EOF
Usage:
  $0 [HF_URL_OR_REPO] [options]
  $0 --hf <HF_URL_OR_REPO> [options]
  $0 --local-dir <DIR> [options]
  $0 --verify <PACK_PATH>

Examples:
  $0
  $0 https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2
  $0 incoai/Qwen4-35B-A3B-DFlash2 --dry-run
  $0 --hf incoai/Qwen4-35B-A3B-DFlash2 --zip --keep-work

Default source:
  ${DEFAULT_HF} (format: q4_0-selq4)

Output:
  dist/<name>.<format>.pack and dist/<name>.<format>.pack.sha256 (downloads cached in build/hf-cache).
EOF
}

FORWARD=()
HAS_HF=0
HAS_LOCAL=0
HAS_VERIFY=0
HAS_OUT=0
HAS_CACHE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      show_usage
      exit 0
      ;;
    --hf|--model)
      shift
      if [ "$#" -gt 0 ] && { [ "$1" = "--hf" ] || [ "$1" = "--model" ]; }; then
        shift
      fi
      FORWARD+=(--hf "$1")
      HAS_HF=1
      shift
      ;;
    --local-dir)
      FORWARD+=(--local-dir "$2")
      HAS_LOCAL=1
      shift 2
      ;;
    --verify)
      FORWARD+=(--verify "$2")
      HAS_VERIFY=1
      shift 2
      ;;
    --out|--out-dir)
      FORWARD+=("$1" "$2")
      HAS_OUT=1
      shift 2
      ;;
    --cache-dir)
      FORWARD+=("$1" "$2")
      HAS_CACHE=1
      shift 2
      ;;
    --format|--revision|--name|--model-name|--safetensors-file|--config-file|--zip-root|--token)
      FORWARD+=("$1" "$2")
      shift 2
      ;;
    -*)
      FORWARD+=("$1")
      shift
      ;;
    *)
      if [ "$HAS_HF" -eq 0 ] && [ "$HAS_LOCAL" -eq 0 ] && [ "$HAS_VERIFY" -eq 0 ]; then
        FORWARD+=(--hf "$1")
        HAS_HF=1
      else
        FORWARD+=("$1")
      fi
      shift
      ;;
  esac
done

if [ "$HAS_VERIFY" -eq 0 ]; then
  [ "$HAS_HF" -eq 0 ] && [ "$HAS_LOCAL" -eq 0 ] && FORWARD+=(--hf "$DEFAULT_HF")
  [ "$HAS_OUT" -eq 0 ] && FORWARD+=(--out-dir "${REPO_ROOT}/dist")
  [ "$HAS_CACHE" -eq 0 ] && [ "$HAS_LOCAL" -eq 0 ] && FORWARD+=(--cache-dir "${REPO_ROOT}/build/hf-cache")
fi

if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy python "$PY_SCRIPT" "${FORWARD[@]}"
elif [ -x "${HOME}/.local/share/junie-local/tools/uv" ]; then
  exec "${HOME}/.local/share/junie-local/tools/uv" run --no-project --with numpy python "$PY_SCRIPT" "${FORWARD[@]}"
fi

PYTHON_BIN="$(command -v python3 || command -v python)"
if "$PYTHON_BIN" -c "import numpy" >/dev/null 2>&1; then
  exec "$PYTHON_BIN" "$PY_SCRIPT" "${FORWARD[@]}"
fi

VENV_DIR="${REPO_ROOT}/build/prepare-venv"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"${VENV_DIR}/bin/python" -c "import numpy" >/dev/null 2>&1 || \
  "${VENV_DIR}/bin/python" -m pip install --quiet numpy
exec "${VENV_DIR}/bin/python" "$PY_SCRIPT" "${FORWARD[@]}"
