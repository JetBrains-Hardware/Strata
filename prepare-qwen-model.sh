#!/usr/bin/env bash
# Download a Qwen4-35B-A3B GGUF from Hugging Face, prepare a Strata bundle, and write dist/<model>.zip.
#
# Usage:
#   ./prepare-qwen-model.sh https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL
#   ./prepare-qwen-model.sh --hf unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q3_K_XL
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${REPO_ROOT}/tools/junie/package_qwen4_hf.py"

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <HF_URL_OR_REPO> [options]" >&2
  exit 2
fi

FORWARD=()
HAS_HF=0
HAS_OUT=0
HAS_CACHE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --hf|--model)
      shift
      if [ "$#" -gt 0 ] && { [ "$1" = "--hf" ] || [ "$1" = "--model" ]; }; then
        shift
      fi
      FORWARD+=(--hf "$1")
      HAS_HF=1
      shift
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
    -*)
      FORWARD+=("$1")
      shift
      ;;
    *)
      if [ "$HAS_HF" -eq 0 ]; then
        FORWARD+=(--hf "$1")
        HAS_HF=1
      else
        FORWARD+=("$1")
      fi
      shift
      ;;
  esac
done

[ "$HAS_OUT" -eq 0 ] && FORWARD+=(--out-dir "${REPO_ROOT}/dist")
[ "$HAS_CACHE" -eq 0 ] && FORWARD+=(--cache-dir "${REPO_ROOT}/build/hf-cache")

if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --with numpy --with regex python "$PY_SCRIPT" "${FORWARD[@]}"
elif [ -x "${HOME}/.local/share/junie-local/tools/uv" ]; then
  exec "${HOME}/.local/share/junie-local/tools/uv" run --no-project --with numpy --with regex python "$PY_SCRIPT" "${FORWARD[@]}"
fi

PYTHON_BIN="$(command -v python3 || command -v python)"
if "$PYTHON_BIN" -c "import numpy, regex" >/dev/null 2>&1; then
  exec "$PYTHON_BIN" "$PY_SCRIPT" "${FORWARD[@]}"
fi

VENV_DIR="${REPO_ROOT}/build/prepare-venv"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"${VENV_DIR}/bin/python" -c "import numpy, regex" >/dev/null 2>&1 || \
  "${VENV_DIR}/bin/python" -m pip install --quiet numpy regex
exec "${VENV_DIR}/bin/python" "$PY_SCRIPT" "${FORWARD[@]}"
