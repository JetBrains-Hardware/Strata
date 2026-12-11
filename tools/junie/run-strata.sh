#!/usr/bin/env bash
# One-command Strata launcher — pass your GGUF file(s) (or model folder) and go.
#
# Uses the bundled ./python/bin/python3 automatically, detects GPU VRAM (12/16/24-32 GB)
# for recommended defaults, and auto-prepares raw Qwen4-35B-A3B GGUFs once on first run.
#
# Examples:
#   ./run-strata.sh /models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
#   ./run-strata.sh /models/UD-Q3_K_XL --dflash2
#   ./run-strata.sh /models/Inkling-2-Mini-UD-Q3_K_XL.gguf
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLED_PY="${ROOT_DIR}/python/bin/python3"

if [ -f "${ROOT_DIR}/server/strata_server.py" ]; then
  SERVER_SCRIPT="${ROOT_DIR}/server/strata_server.py"
  DFLASH2_SCRIPT="${ROOT_DIR}/server/package_dflash2_hf.py"
elif [ -f "${ROOT_DIR}/strata_server.py" ]; then
  SERVER_SCRIPT="${ROOT_DIR}/strata_server.py"
  DFLASH2_SCRIPT="${ROOT_DIR}/package_dflash2_hf.py"
else
  echo "strata_server.py not found under ${ROOT_DIR}" >&2
  exit 1
fi

show_usage() {
  cat <<EOF
Usage:
  $0 <GGUF_OR_MODEL_DIR> [extra GGUF / .pack files...] [options]

Examples:
  $0 /models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
  $0 /models/UD-Q3_K_XL --dflash2
  $0 /models/shard1.gguf /models/shard2.gguf /models/mmproj-BF16.gguf
  $0 /models/Inkling-2-Mini-UD-Q3_K_XL.gguf

Options:
  --dflash2                   Download & pack incoai/Qwen4-35B-A3B-DFlash2 once (cached in models/dflash2/)
  --draft-model PATH          Path to a DFlash2 .pack file (or folder with model.safetensors + config.json)
  --preset, --tier TIER       VRAM preset: auto (default), 12gb, 16gb, 24gb, 32gb, or off
  --port PORT                 Bind port (default: 19238)
  --host HOST                 Bind host (default: 127.0.0.1)
  --prepare-dir DIR           Custom cache directory for auto-prepared Qwen4 bundles
  --dry-run, --print-config   Print resolved config / auto-prepare plan without starting the server
  -h, --help                  Show this help message
EOF
}

if [ "$#" -eq 0 ]; then
  show_usage >&2
  exit 2
fi

MODEL_PATH=""
PLE_PATH=""
MMPROJ_PATH=""
DRAFT_PATH=""
PRESET="auto"
WANT_DFLASH2=0
DRAFTING_OFF=0
IS_VERSION=0
HAS_CONFIG=0
EXTRA=()

is_dflash2_dir() {
  [ -d "$1" ] && [ -f "$1/model.safetensors" ] && [ -f "$1/config.json" ]
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      show_usage
      exit 0
      ;;
    --version)
      IS_VERSION=1
      EXTRA+=(--version)
      shift
      ;;
    --config)
      HAS_CONFIG=1
      EXTRA+=(--config "$2")
      shift 2
      ;;
    --model)
      MODEL_PATH="$2"
      shift 2
      ;;
    --ple-gguf)
      PLE_PATH="$2"
      shift 2
      ;;
    --mmproj)
      MMPROJ_PATH="$2"
      shift 2
      ;;
    --draft-model)
      DRAFT_PATH="$2"
      shift 2
      ;;
    --dflash2)
      WANT_DFLASH2=1
      shift
      ;;
    --preset|--tier)
      PRESET="$2"
      shift 2
      ;;
    --dry-run|--print-config)
      EXTRA+=(--print-config)
      shift
      ;;
    --drafting)
      if [ "${2,,}" = "off" ]; then
        DRAFTING_OFF=1
      fi
      EXTRA+=(--drafting "$2")
      shift 2
      ;;
    --bin-dir|--family|--tokenizer|--alias|--ctx-size|--kv-cache|--vram-reserve-mib|--chunk|\
    --kvq-rcap|--kvq-lead2|--kvq-score-m|--kvq-phase-sep|--kvq-exact|--kvq-prof|\
    --dspark-kv-cap|--emulate-vram-mib|--tier-shadow-mb|--tier-bg-d2h|--kv-resident|\
    --kv-early-pf|--kv-early-lead|--kv-early-max-miss|--kv-early-rows|--kv-early-hc|\
    --exchange-rotate|--resident-shadow-mb|--shadow-bg-d2h|--ple-io|--adapt-every|\
    --adapt-decay|--adapt-nowait|--draft-vocab|--spec|--parallel|--reasoning|--host|\
    --port|--gpu|--slot-save-path|--api-key|--extra-engine-arg|--prepare-dir)
      EXTRA+=("$1" "$2")
      shift 2
      ;;
    -*)
      EXTRA+=("$1")
      shift
      ;;
    *)
      LEAF="$(basename "$1")"
      LOW="${LEAF,,}"
      if [[ "$LOW" == mmproj*.gguf ]]; then
        MMPROJ_PATH="$1"
      elif [[ "$LOW" == *-00002-of-00002.gguf ]] || { [[ "$LOW" == *.gguf ]] && { [[ "$LOW" == *ple* ]] || [[ "$LOW" == *ngram* ]]; }; }; then
        PLE_PATH="$1"
      elif [[ "$LOW" == *.pack ]] || { [[ "$LOW" == *.safetensors ]] && [[ "$LOW" == *dflash2* ]]; } || is_dflash2_dir "$1"; then
        DRAFT_PATH="$1"
      elif [ -z "$MODEL_PATH" ]; then
        MODEL_PATH="$1"
      else
        echo "Unexpected extra positional argument: $1 (model is already ${MODEL_PATH})" >&2
        exit 2
      fi
      shift
      ;;
  esac
done

if [ -x "$BUNDLED_PY" ]; then
  PY_CMD=("$BUNDLED_PY" -I -B)
else
  PY_BIN="$(command -v python3 || command -v python)"
  PY_CMD=("$PY_BIN")
fi

if [ "$IS_VERSION" -eq 1 ] || [ "$HAS_CONFIG" -eq 1 ]; then
  exec "${PY_CMD[@]}" "$SERVER_SCRIPT" "${EXTRA[@]}"
fi

if [ -z "$MODEL_PATH" ]; then
  show_usage >&2
  exit 2
fi

DFLASH2_CACHE_DIR="${ROOT_DIR}/models/dflash2"
DEFAULT_DFLASH2_PACK="${DFLASH2_CACHE_DIR}/qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack"

if [ "$WANT_DFLASH2" -eq 1 ] && [ "$DRAFTING_OFF" -eq 0 ] && [ -z "$DRAFT_PATH" ]; then
  if [ ! -f "$DEFAULT_DFLASH2_PACK" ]; then
    echo "[run-strata] Preparing recommended DFlash2 drafter (incoai/Qwen4-35B-A3B-DFlash2) -> ${DEFAULT_DFLASH2_PACK}"
    "${PY_CMD[@]}" "$DFLASH2_SCRIPT" \
      --hf "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2" \
      --format "q4_0-selq4" \
      --out-dir "$DFLASH2_CACHE_DIR" \
      --cache-dir "${DFLASH2_CACHE_DIR}/hf-cache"
  fi
  DRAFT_PATH="$DEFAULT_DFLASH2_PACK"
fi

if [ "$DRAFTING_OFF" -eq 0 ] && [ -z "$DRAFT_PATH" ]; then
  MODEL_LEAF="$(basename "$MODEL_PATH")"
  if [[ "${MODEL_LEAF,,}" != *inkling* ]]; then
    SEARCH_DIRS=()
    if [ -d "$MODEL_PATH" ]; then
      SEARCH_DIRS+=("$MODEL_PATH" "$(dirname "$MODEL_PATH")")
    elif [ -f "$MODEL_PATH" ]; then
      PDIR="$(dirname "$MODEL_PATH")"
      SEARCH_DIRS+=("$PDIR" "$(dirname "$PDIR")")
    fi
    SEARCH_DIRS+=("$DFLASH2_CACHE_DIR" "$ROOT_DIR")
    for D in "${SEARCH_DIRS[@]}"; do
      [ -d "$D" ] || continue
      for NAME in \
        "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack" \
        "qwen4-35b-a3b-dflash2.q4_0-selq4.pack" \
        "qwen4-35b-a3b-dflash2.q4_0.pack"; do
        if [ -f "${D}/${NAME}" ]; then
          DRAFT_PATH="${D}/${NAME}"
          break 2
        fi
      done
    done
  fi
fi

FORWARD=(--model "$MODEL_PATH" --auto-prepare --preset "$PRESET")
[ -n "$PLE_PATH" ] && FORWARD+=(--ple-gguf "$PLE_PATH")
[ -n "$MMPROJ_PATH" ] && FORWARD+=(--mmproj "$MMPROJ_PATH")
[ -n "$DRAFT_PATH" ] && FORWARD+=(--draft-model "$DRAFT_PATH")
FORWARD+=("${EXTRA[@]}")

exec "${PY_CMD[@]}" "$SERVER_SCRIPT" "${FORWARD[@]}"
