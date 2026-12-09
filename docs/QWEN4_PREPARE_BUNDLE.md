# Prepare a Qwen4-35B-A3B Bundle Ahead of Time

Prepare a self-contained, publish-ready **Qwen4-35B-A3B** GGUF bundle (and optional `.zip` archive) ahead of time for Strata and Junie Local.

Raw published Qwen4-35B-A3B GGUFs use 41 blocks (40 trunk + in-file `blk.40` MTP) and merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`). Strata loads a prepared bundle containing the 40-layer split trunk (`trunk40.gguf`), native pack + tokenizer (`pack/`), uniform 40×256 expert profile (`expert-profile-40x256.bin`), PLE n-gram shard (`ple.gguf`), optional vision projector (`mmproj-*.gguf`) and optional MTP runtime (`mtp-rt/`), indexed by `qwen4-bundle.json` with relative POSIX paths.

Preparation is **CPU-only** (Python 3.10+, `numpy`, and `regex`; no GPU and no compiled Strata binaries required) and produces a **path-, OS-, and GPU-independent** bundle.

Install prerequisites once (or run via `uv run --no-project --with numpy --with regex`):

```bash
pip install numpy regex
```

---

## 1. Quick Start: One Command to `dist/<model>.zip`

Run the wrapper script at the repository root — it handles Python, `numpy`, and `regex` automatically (via `uv` if installed, otherwise a local venv in `build/prepare-venv`), downloads with resume and LFS SHA-256 verification into `build/hf-cache`, prepares and verifies the bundle, and writes `dist/<model_name>.zip` plus `dist/<model_name>.zip.sha256`.

**Windows (PowerShell):**

```powershell
.\prepare-qwen-model.ps1 https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL
```

**Linux / macOS:**

```bash
./prepare-qwen-model.sh https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL
```

Equivalent forms (`--hf`, `--model`, or repo ID + `--quant`):

```powershell
.\prepare-qwen-model.ps1 --hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL
.\prepare-qwen-model.ps1 --hf unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q3_K_XL
```

Preview what will be downloaded and packaged without touching disk:

```powershell
.\prepare-qwen-model.ps1 https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL --dry-run
```

Under the hood, the wrappers invoke `tools/junie/package_qwen4_hf.py` (all flags below are forwarded directly):

```bash
python tools/junie/package_qwen4_hf.py \
  --hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL \
  --out dist/Qwen4-35B-A3B-UD-Q3_K_XL.zip \
  --cache-dir build/hf-cache
```

Optional additions:
- **Keep the unpacked prepared directory** alongside the ZIP: add `--keep-work` (or `--work-dir <dir> --keep-work`).
- **Include MTP drafting**: add `--mtp-from-shard1` (extracts `blk.40` from shard 1 with no extra download) or `--mtp-file MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
- **Skip vision projector**: add `--no-mmproj` (or choose another projector with `--mmproj-file mmproj-F16.gguf`).
- **Private/gated Hugging Face repos**: set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) in the environment or pass `--token`.

---

## 2. Preparing from Local GGUF Files

If you already downloaded the GGUF shards locally, call `tools/junie/prepare_qwen4_gguf.py` directly:

```bash
python tools/junie/prepare_qwen4_gguf.py \
  --gguf path/to/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  --mmproj path/to/mmproj-BF16.gguf \
  --out dist/Qwen4-35B-A3B-UD-Q3_K_XL
```

`--ple-gguf` is auto-detected from `*-00002-of-00002.gguf` beside shard 1 (pass `--ple-gguf PATH` explicitly if it lives elsewhere, such as ISTA-DASLab's shared `ngram/` file).

Verify any prepared directory at any time (manifest schema, relative-path safety, file sizes, SHA-256 digests, and `tools/junie/strata_server.py` compatibility):

```bash
python tools/junie/prepare_qwen4_gguf.py --verify dist/Qwen4-35B-A3B-UD-Q3_K_XL
```

For fast local iteration where you do not need SHA-256 verification or a second copy of the 11.5 GB PLE shard, pass `--link-ple --no-sha256` (avoid `--link-ple` if copying/publishing the directory directly across filesystems; `package_qwen4_hf.py` always dereferences into real bytes inside the `.zip`).

---

## 3. Bundle Layout and `qwen4-bundle.json`

```text
Qwen4-35B-A3B-UD-Q3_K_XL/
├── qwen4-bundle.json          # Manifest (schema_version=1, relative POSIX paths, sizes, optional sha256)
├── trunk40.gguf               # 40-layer trunk split by terminal/tools/qwen4_split_gguf.py
├── ple.gguf                   # Shard 2 / per-layer token embedding (PLE n-gram) GGUF
├── expert-profile-40x256.bin  # STRP v1 neutral 40x256 profile (terminal/tools/qwen4_neutral_profile.py)
├── mmproj-BF16.gguf           # Optional vision projector GGUF
├── mtp-rt/                    # Optional MTP runtime (dense.bin, dense.txt, experts.bin, experts.txt, draft_vocab.bin)
└── pack/
    ├── compat-bf16.json       # Sanitized relative "source": "trunk40.gguf"
    ├── conversions.json
    ├── dense.bin
    ├── index.txt
    ├── native_experts.txt
    └── tokenizer/
        ├── chat_template.jinja
        ├── merges.txt
        ├── token_type.json
        ├── tokenizer.json
        └── vocab.json
```

**Portability guarantees:**
- Every path in `qwen4-bundle.json` and `pack/compat-bf16.json` is a clean relative POSIX path (verified by `--verify`).
- Output ZIPs from `package_qwen4_hf.py` use `ZIP_STORED` by default (quantized GGUF weights are effectively incompressible, so `ZIP_STORED` avoids spending ~15 minutes deflating ~31 GiB for <1% reduction) and enable Zip64 automatically.

---

## 4. Running the Prepared Bundle

Pass the unpacked bundle directory directly to `tools/junie/strata_server.py`:

```bash
# 24–32 GB GPU (all-VRAM int8 KV):
python tools/junie/strata_server.py \
  --model dist/Qwen4-35B-A3B-UD-Q3_K_XL \
  --kv-cache int8 --ctx-size 262144 --kv-resident 0

# 12–16 GB GPU (streamed host KV + early speculative KV prefetch):
python tools/junie/strata_server.py \
  --model dist/Qwen4-35B-A3B-UD-Q3_K_XL \
  --kv-cache int8 --ctx-size 262144 \
  --kv-resident 16384 --kv-early-pf on --kv-early-lead 1 \
  --kv-early-max-miss 512 --kv-early-rows 0 --kv-early-hc on
```

See [KVQ and Early KV Prefetch](KVQ_AND_EARLY_KV_PREFETCH.md) for full 12 / 16 / 24 / 32 GB runtime recipes and benchmarks, and [Qwen4-35B-A3B](QWEN4_35B.md) for engine architecture details.

---

## 5. CLI Reference

### `tools/junie/package_qwen4_hf.py`

| Flag | Default | Effect |
|---|---|---|
| `--hf REPO_OR_URL` | *(required)* | HF repo ID (`owner/repo`), `owner/repo/SUBDIR`, or tree/blob URL |
| `--quant SUBDIR` | From `--hf` | Quant subdirectory inside the HF repo (e.g. `UD-Q3_K_XL`, `UD-Q4_K_XL`) |
| `--revision REV` | URL rev or `main` | HF branch, tag, or commit |
| `--out ZIP_PATH` | `<out-dir>/<model_name>.zip` | Output `.zip` path (`<out>.sha256` written beside it when `--sha256`) |
| `--out-dir DIR` | `./dist` | Output directory when `--out` is omitted |
| `--zip-root DIRNAME` | `<model_name>` | Top-level directory inside the ZIP (pass `""` for flat archive root) |
| `--cache-dir DIR` | Temp dir | Persistent cache directory for downloaded HF GGUFs (reused across runs) |
| `--work-dir DIR` | Temp dir | Staging directory for the unpacked prepared bundle |
| `--keep-work` | Off | Keep the unpacked prepared bundle after zipping |
| `--ple-file REPO_PATH` | Auto-detected | Explicit repo-relative path to shard 2 / PLE GGUF |
| `--mmproj-file REPO_PATH` | Auto (`mmproj-BF16.gguf`) | Explicit repo-relative path to vision projector GGUF |
| `--no-mmproj` | Off | Skip downloading and bundling a vision projector |
| `--mtp-file REPO_PATH` | Off | Download and pack a standalone MTP GGUF (e.g. `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) |
| `--mtp-from-shard1` | Off | Extract in-file `blk.40` MTP from shard 1 (no extra download) |
| `--mtp-experts FMT` | `native` / `iq4_nl` | Routed-expert format for MTP (`native`, `iq4_nl`, `q4_0`, `q8_0`) |
| `--mtp-spec INT` | `3` | Speculative draft count `K` recorded in `qwen4-bundle.json` |
| `--draft-vocab NAME` | `cjk` | Draft vocabulary (`cjk`, `en`, `cyrillic`, `fr`, `latin`, `arabic`, `none`) |
| `--model-name NAME` | `Qwen4-35B-A3B-<quant>` | Override `model_name` in manifest and default archive name |
| `--[no-]compat-bf16` | `--compat-bf16` | Pass `--compat-bf16` to `iq_pack.py` |
| `--iq1s-as-iq1m` | Off | Rewrite IQ1_S routed experts as bit-exact IQ1_M |
| `--[no-]sha256` | `--sha256` | Verify HF LFS SHA-256, record bundle file digests, and write `<out>.sha256` |
| `--compress` | Off (`ZIP_STORED`) | Use `ZIP_DEFLATED` instead of `ZIP_STORED` |
| `--force` | Off | Overwrite an existing output ZIP or non-empty `--work-dir` |
| `--dry-run` | Off | Resolve HF files and print the plan without downloading or writing |
| `--token TOKEN` | `$HF_TOKEN` | Optional Hugging Face access token |

### `tools/junie/prepare_qwen4_gguf.py`

| Flag | Default | Effect |
|---|---|---|
| `--gguf PATH` | *(required unless `--verify`)* | Local Qwen4-35B-A3B shard 1 GGUF |
| `--out DIR` | *(required unless `--verify`)* | Output bundle directory |
| `--verify DIR` | Off | Validate manifest, relative paths, sizes, optional SHA-256, and `strata_server.py` |
| `--ple-gguf PATH` | Auto-detected | Local shard 2 / PLE n-gram GGUF |
| `--copy-ple` / `--link-ple` | `--copy-ple` | Copy vs hardlink/symlink `ple.gguf` into `<out>/` |
| `--mmproj PATH` | Off | Local vision projector GGUF to copy into `<out>/` |
| `--mtp-gguf PATH` / `--mtp-from-shard1` | Off | Pack standalone MTP GGUF or extract `blk.40` from shard 1 |
| `--mtp-experts`, `--mtp-spec`, `--draft-vocab` | `native`/`iq4_nl`, `3`, `cjk` | MTP packing options |
| `--model-name NAME`, `--quant NAME` | Auto-inferred | Override manifest `model_name` and `quant` |
| `--[no-]compat-bf16`, `--iq1s-as-iq1m` | `--compat-bf16`, Off | Passed to `iq_pack.py` / `qwen4_split_gguf.py` |
| `--[no-]sha256` | `--sha256` | Record / verify SHA-256 digests in `qwen4-bundle.json` |
| `--force`, `--dry-run`, `--tools-dir DIR` | Off, Off, `terminal/tools` | Overwrite output, preview commands, or override tool path |
