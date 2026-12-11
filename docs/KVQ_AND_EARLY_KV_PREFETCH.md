# Manual Parameters & Benchmarks: KVQ (Inkling-2-Mini) and Early KV Prefetch (Qwen4-35B-A3B)

Reference guide for manually configuring two-tier KVQ on **Inkling-2-Mini** (`strata-inkling`) and early speculative KV prefetch on **Qwen4-35B-A3B** (`strata`, `q4_lite`), both directly on the engine binaries and via `tools/junie/strata_server.py`.

All parameters are unbundled and explicitly controllable via CLI flags (which override the matching environment variables) so individual levers can be swept independently in future experiments.

---

## 1. Quick-Start Manual Recipes (Recommended Configurations)

### 1.1 Inkling-2-Mini (`UD-Q3_K_XL.gguf`, CUDA single-slot)

Default `--kv auto` remains all-VRAM FP8 (stock behavior). Pass `--kv kvq` (or `--kv-cache kvq` in `strata_server.py`) explicitly to enable two-tier KVQ.

- **16 GB GPU (3,072/3,072 = 100% GPU experts up to 300k, `14.6-15.3 GiB` VRAM, `2.8 GiB` load / `4.8-4.9 GiB` steady RAM @80k):**
  ```bash
  # Direct strata-inkling (no draft: ~114.5 t/s steady over 4k tok):
  strata-inkling --serve --native Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv kvq --chunk 2048 --kvq-rcap 4096 --kvq-lead2 on --kvq-score-m 2 --kvq-phase-sep on \
    --dspark-kv-cap 8192 --draft off --max-context 131072

  # Direct strata-inkling + Ninnix96 DSpark (~152.6 t/s steady over 4k tok, 15.25 GiB VRAM):
  STRATA_INK_DRAFTER=dspark strata-inkling --serve --native Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv kvq --chunk 2048 --kvq-rcap 4096 --kvq-lead2 on --kvq-score-m 2 --kvq-phase-sep on \
    --dspark-kv-cap 8192 --dspark Ninnix96_333M.gguf --draft on --max-context 131072

  # Via tools/junie/strata_server.py:
  python tools/junie/strata_server.py --model Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv-cache kvq --chunk 2048 --kvq-rcap 4096 --kvq-lead2 on --kvq-score-m 2 \
    --kvq-phase-sep on --dspark-kv-cap 8192 --ctx-size 131072
  # Add STRATA_INK_DRAFTER=dspark and --draft-model Ninnix96_333M.gguf --drafting on for DSpark (~152.6 t/s @80k).
  ```

- **12 GB GPU (~1,815/3,072 GPU experts, 0 eviction up to 300k, `10.0-10.6 GiB` VRAM, `8.1 GiB` load / `10.1 GiB` @80k / `14.9 GiB` @300k host RAM, `71.3 t/s` steady over 4k tok):**
  ```bash
  # Direct strata-inkling:
  strata-inkling --serve --native Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv kvq --chunk 1024 --kvq-rcap 4096 --kvq-lead2 on --kvq-score-m 2 --kvq-phase-sep on \
    --tier-shadow-mb 1024 --tier-bg-d2h 6 --draft off --max-context 131072

  # Via tools/junie/strata_server.py:
  python tools/junie/strata_server.py --model Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv-cache kvq --chunk 1024 --kvq-rcap 4096 --kvq-lead2 on --kvq-score-m 2 \
    --kvq-phase-sep on --tier-shadow-mb 1024 --tier-bg-d2h 6 --drafting off --ctx-size 131072
  ```
  *(Note: `--tier-shadow-mb 1024 --tier-bg-d2h 6` are the defaults for hybrid runs; explicit flags shown for reproducibility. On 12 GB, this cuts `-6.08 GiB` host RAM vs full-dup while running `+4.1%` faster over 4,096-token steady decode (`71.3` vs `68.5 t/s`) with `0` sync D2H stalls. On very tight host RAM at 300k, `--tier-shadow-mb 512` trims another `~512 MiB`.)*

- **32 GB GPU (all-VRAM FP8, zero KVQ overhead):**
  ```bash
  python tools/junie/strata_server.py --model Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --kv-cache fp8 --chunk 4096 --ctx-size 131072
  ```

- **Emulating 16 GB / 12 GB on a 32 GB card (testing only):**
  Add `--emulate-vram-mib 16303` (RTX 5070 Ti 16 GB) or `--emulate-vram-mib 12227` (12 GB).

---

### 1.2 Qwen4-35B-A3B (`UD-Q3_K_XL` / `UD-Q4_K_XL`, `q4_lite`, CUDA)

To prepare a self-contained Qwen4-35B-A3B bundle (or `.zip`) from Hugging Face ahead of time, see [QWEN4_PREPARE_BUNDLE.md](QWEN4_PREPARE_BUNDLE.md).

Default `--kv-resident 0` keeps full KV in VRAM (early prefetch stays inactive with zero overhead). Passing `--kv-resident N` enables streamed KV with early speculative KV prefetch active by default (`--kv-early-pf on|off` toggles it explicitly).

- **16 GB / 12 GB GPU (recommended low-RAM recipe -- rolling 1 GiB shadow pool + `--ple-io direct` + `--adapt-every 1 --adapt-decay 0.85 --adapt-nowait on` + Tier-1 VRAM recovery + P0-P3 + P4a + P8 + P10 CUDA/prefill/adapt stack + `incoai/Qwen4-35B-A3B-DFlash2` `q4_0-selq4` + `--draft-vocab en`; `UD-Q3_K_XL`: `7,362` GPU experts / `14.44 GiB` VRAM / `9.41 GiB` RAM / `6.88-7.17 ms/win` (`544.7 t/s` T5, `13.3-13.9k t/s` T1 PP) on 16 GB with `--spec 8`, `4,637` GPU experts / `10.44 GiB` VRAM / `13.41 GiB` RAM / `8.48-9.01 ms/win` (`366.2-371.5 t/s` T5, `13.4-13.5k t/s` T1 PP) on 12 GB with `--spec 6`):**
  ```bash
  # One-time pack of incoai/Qwen4-35B-A3B-DFlash2 (Apache-2.0, long-context fine-tuned DFlash2, 222.7 MB):
  python terminal/tools/dflash2_pack.py incoai-dflash2/model.safetensors incoai-dflash2/config.json \
    qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack --q4_0 --q4_0-selector

  # Direct strata (q4_lite; use --spec 8 on 16 GB, --spec 6 on 12 GB):
  strata --serve --pack <pack> --native trunk40.gguf --native-dense-gguf trunk40.gguf \
    --ple-gguf <ple.gguf> --expert-profile expert-profile-40x256.bin \
    --expert-cache auto --prefill 4096 --kv int8 --max-context 311296 \
    --kv-resident 16384 --kv-early-pf on --kv-early-lead 1 --kv-early-max-miss 512 \
    --kv-early-rows 0 --kv-early-hc on \
    --resident-experts --exchange-rotate on --resident-shadow-mb 1024 --shadow-bg-d2h 32 \
    --adapt-every 1 --adapt-decay 0.85 --adapt-nowait on --ple-io direct \
    --draft dflash2 --draft-model qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack \
    --draft-tap block-input --draft-fallback none --spec 8 --draft-conf 0.35 \
    --mtp-draft-vocab terminal/data/draft_vocab_en.bin

  # Via tools/junie/strata_server.py (add --spec 8 on 16 GB or --spec 6 on 12 GB):
  python tools/junie/strata_server.py --model <qwen4-bundle-dir> \
    --kv-cache int8 --ctx-size 311296 \
    --kv-resident 16384 --kv-early-pf on --kv-early-lead 1 --kv-early-max-miss 512 \
    --kv-early-rows 0 --kv-early-hc on \
    --resident-experts --exchange-rotate on --resident-shadow-mb 1024 --shadow-bg-d2h 32 \
    --adapt-every 1 --adapt-decay 0.85 --adapt-nowait on --ple-io direct \
    --draft-model qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack --draft-vocab en
  # Notes:
  # - Built-in default-on CUDA VRAM recovery (~+445 GPU experts / ~670 MiB on UD-Q3_K_XL):
  #   * single-slab NativeDense VRAM allocation (STRATA_DENSE_SLAB=0 disables),
  #   * indexed DFlash2 draft head sharing the target LM head (STRATA_DF2_INDEXED_HEAD=0 disables),
  #   * host-mapped full selector codebooks with 41.5k pruned listed rows cached in VRAM (12.4 MiB VRAM;
  #     STRATA_DF2_CB_PRUNED_VRAM=0 disables VRAM cache, STRATA_DF2_CB_HOST=0 keeps full 68.2 MiB in VRAM),
  #   * --draft-vocab en (40k English+code) + 1,024 dynamic prompt-context rows (STRATA_DF2_CTX_ROWS=1024).
  # - Built-in default-on CUDA decode/verify/prefill/adapt speed stack (sm_90+/sm_120):
  #   * P0: pruned 41.5k DFlash2 selector codebook VRAM cache (-0.11 ms/win, 0-ULP),
  #   * P1: q4_lite 16-lane sub-warp MoE (#7993), STRATA_IQ3_SH9 (-0.23 ms/win), STRATA_GDN_PIPE_T8,
  #     STRATA_KV_STREAM_FAST, STRATA_DF2_SM120_GEMM (-0.04 ms/win), Free-Half QSA prefill (#9160),
  #     0-ULP router parity (#9187), state-only GDN commit (#9204) -- all strictly 0-ULP,
  #   * P2: verify-graph PDL (STRATA_VERIFY_PDL=1 default, auto-fallback on capture error, 0-ULP),
  #   * P3: persistent GDN mid_chain + fused dec_gdn_rec + INT8 TC dense_tc (STRATA_GDN_MID_CHAIN=1,
  #     STRATA_DENSE_TC=1, STRATA_GDN_FUSED_REC=1; -0.20 to -0.42 ms/win, 0 spills, KL 0.00035 at T=8),
  #   * P4a: 3-branch parallel QSA + qsa_qproj_half + fused qsa_dec_q_post/kv_post + gated merge+q8_1 +
  #     STRATA_GRAPH_PRIO=1 (STRATA_QSA_PAR3=1 default on sm_90+, 0-ULP bit-exact, -0.28 to -0.44 ms/win),
  #   * P8: early persistent AdaptWorker + batched H2D + post-draft batched D2H shadows + async res_patch
  #     (STRATA_ADAPT_EARLY=1 default, 0-ULP bit-exact, cuts adapt wait/join to 0.00/0.00 ms/win),
  #   * P10: fused IQ3_S/Q4_K TC MoE prefill (STRATA_PF_FUSED_IQ3S_Q4K=1, strictly better exact-FP16 KL),
  #     dynamic large-chunk borrow up to 10.5-11.8k tok (STRATA_PREFILL_DYNAMIC_CHUNK=1), cross-segment
  #     PLE carry (STRATA_PREFILL_PLE_CARRY=1), and async loan return (STRATA_ASYNC_LOAN_RETURN=1, 0 windows
  #     before full publication) -- +28-40% prefill throughput on 12/16/32 GB.
  #     For strict 0-ULP bit-exactness vs stock GDN/MMVQ/dp4a prefill, set:
  #     STRATA_GDN_MID_CHAIN=0 STRATA_DENSE_TC=0 STRATA_GDN_FUSED_REC=0 STRATA_PF_FUSED_IQ3S_Q4K=0
  # - Keep q4_0-selq4 (222.7 MB) on 12/16 GB: Q8_0+BF16 (539 MB) costs ~205 GPU experts and is slower on 12/16 GB.
  # - --adapt-every 1 --adapt-decay 0.85 --adapt-nowait on eliminates blocking sync-D2H and adapt_wait stalls.
  ```

- **32 GB GPU (up to ~300k context, full-VRAM KV + 10,240/10,240 GPU experts -- duplicate 19.92 GiB host arena auto-skipped on CUDA):**
  ```bash
  python tools/junie/strata_server.py --model <qwen4-bundle-dir> \
    --kv-cache int8 --ctx-size 311296 --kv-resident 0
  ```

- **Emulating 16 GB / 12 GB on a 32 GB card (testing only):**
  Pass `--vram-reserve-mib 16735` (16 GB) or `--vram-reserve-mib 20831` (12 GB) on a 32,607 MiB RTX 5090.

---

## 2. Explicit CLI Flags and Environment Variables

CLI flags override their matching environment variables. `strata_server.py` validates model-family flags and rejects cross-family flags (e.g., passing `--kv-resident` to Inkling or `--kvq-rcap` to Qwen4) with a clear `ConfigError`.

### 2.1 Qwen4-35B-A3B (`strata` & `strata_server.py`)

| CLI Flag (`strata` / `strata_server.py`) | Env Var | Default | Values / Effect | Experiment Notes |
|---|---|---|---|---|
| `--kv-resident N` | *(CLI only)* | `0` | `0` = all KV in VRAM; `N >= 4096` = resident cells/layer in VRAM, full KV in pinned RAM | `16384` frees `~3.0 GiB` (~1,500 expert slots) at 300k vs full VRAM; `8192` saves more VRAM but can overflow on `T=12` lookup windows |
| `--kv-early-pf on\|off` | `STRATA_KV_EARLY_PF` | `on` (when `kv_mode == 1`) | `on`/`1` enables CUDA-graph early speculative KV prefetch; `off`/`0` disables | Zero allocation/overhead when `--kv-resident 0` (`kv_mode == 0`). Use `off` for clean A/B baseline runs |
| `--kv-early-lead N` | `STRATA_KV_EARLY_LEAD` | `1` | `1..3` (layers ahead of each QSA layer, clamped to `< qsa_interval`) | `1` gives highest KV hit rate (`93-99.4%`) and best 300k/12GB/16GB speed on PCIe 5.0; test `2` on slower PCIe 3.0/4.0 links where longer overlap helps |
| `--kv-early-max-miss N` | `STRATA_KV_EARLY_MAX_MISS` | `512` | Max blocks (slots) prefetched per QSA call (`0` = up to `n_slots / 2`, always clamped to `<= n_slots / 2`) | `512` is the sweet spot; `1024` raises hit rate (`94.5-97%`) at slightly higher PCIe traffic; `256` lowers host DDR5 contention when CPU experts dominate |
| `--kv-early-rows N` | `STRATA_KV_EARLY_ROWS` | `0` | `0` = score/prefetch all rows in verify window; `N > 0` = cap to first `N` rows | Try `1` or `2` to cut speculative `qsa_block_scores` / `topk` work on long verify batches (`T = 4..12`) |
| `--kv-early-hc on\|off` | `STRATA_KV_EARLY_HC` | `on` | `on`/`1` applies target QSA layer's `hc_attn` read-only (`apply=false`) before indexer; `off`/`0` reuses current `mixed_` | Keep `on`; `off` degrades hit rate and adds false-positive fetches |
| `--resident-experts` | *(CLI only)* | Off *(auto-on for 100%-VRAM CUDA)* | Keep only non-VRAM expert complement (+ prefill lent slots) in pinned RAM instead of full `19.92 GiB` arena | Saves `10.5 GiB` WS on 16 GB, `6.5 GiB` on 12 GB, `22.7 GiB` on 32 GB; `set_pinned_share` refreshed after pinning for full prefill speed |
| `--exchange-rotate on\|off` | `STRATA_EXCHANGE_ROTATE` | `off` | Zero-memcpy `ExchangeStorage` pointer rotation in `--resident-experts` mode | Eliminates host commit `memcpy` and enables the `1 GiB` rolling shadow pool by default |
| `--resident-shadow-mb N` | `STRATA_RESIDENT_SHADOW_MB` | `1024` *(with rotation)* | Total exchange + rolling quiet-PCIe shadow RAM pool in MiB (`0` = stock rotation without shadow, `> 0` implies rotation) | Cuts blocking sync-D2H swaps by `82-97%` (`4,408 -> ~960` on 16 GB, `3,046 -> 384` on 12 GB) within `1.00 GiB` total |
| `--shadow-bg-d2h N` | `STRATA_SHADOW_BG_D2H` | `32` | Max quiet-PCIe async D2H pre-shadows batched per adaptive round on non-blocking `shadow_stream` (`0` = off) | Single O(N) pass per round, GPU-ordered after `adapt_stream`, zero CPU sync |
| `--ple-io direct\|mmap\|ram` | `STRATA_PLE_AUTO_RAM` | omitted *(auto: `ram` if free RAM suffices, else `direct`)* | Per-Layer Embedding table (`10.7 GiB`): `direct` = unbuffered NVMe + 95 MB row cache, `mmap` = OS page cache, `ram` = lock `10.7 GiB` in RAM | `--ple-io direct` works on **all VRAM tiers (12/16/32 GB)** and cuts `10.7 GiB` RAM at `< 1.2%` decode overhead on NVMe |
| `--vram-reserve-mib N` | *(CLI only)* | `512` | VRAM kept free after expert cache allocation | Also useful to emulate 16 GB (`16735`) / 12 GB (`20831`) on a 32 GB card |

**Qwen4 CUDA decode / VRAM kernel switches (default ON unless noted):**

| Env Var | Default | Parity | Effect / Notes |
|---|---|---|---|
| `STRATA_HC8_NV` | `1` (`sm_90+`) | 0-ULP | Repacked int8+fp16 hyper-connection read with PDL (`-0.25 to -0.37 ms/win`) |
| `STRATA_DENSE_SLAB` | `1` (CUDA) | 0-ULP | Pack dense + `hc_q8` weights into one contiguous VRAM slab (`+~570 MiB` on WDDM) |
| `STRATA_DF2_INDEXED_HEAD` | `1` (CUDA) | 0-ULP | Zero-copy indexed DFlash2 draft head over target LM head (`0 MiB` draft head VRAM) |
| `STRATA_DF2_CB_HOST` | `1` (CUDA) | 0-ULP | Host-mapped full 248k DFlash2 selector codebooks (`68.2 MiB` pinned RAM, `0 MiB` VRAM) |
| `STRATA_DF2_CB_PRUNED_VRAM` | `1` (CUDA) | 0-ULP | Cache only the `41.5k` pruned listed-token codebook rows in VRAM (`12.4 MiB`, `-0.11 ms/win` draft) |
| `STRATA_IQ3_SH9` | `1` (CUDA) | 0-ULP | Fused `q4_lite` shared expert + MoE path (`-0.23 ms/win`, `-6 MiB` VRAM) |
| `STRATA_GDN_PIPE_T8` | `1` (CUDA) | 0-ULP | Zero-spill GDN recurrence pipeline for `T <= 8` (`-0.03 ms/win`) |
| `STRATA_KV_STREAM_FAST` | `1` (CUDA) | 0-ULP | Fast streamed KV resolve/prefetch kernels (`-0.03 ms/win`) |
| `STRATA_DF2_SM120_GEMM` | `1` (`sm_120`) | 0-ULP | Tuned Blackwell DFlash2 Q4_0 GEMM (`-0.04 ms/win` draft) |
| `STRATA_VERIFY_PDL` | `1` (`sm_90+`) | 0-ULP | Verify-graph Programmatic Dependent Launch (`821-1,100` PDL edges, auto-fallback, `-0.09 ms/win`) |
| `STRATA_GDN_MID_CHAIN` | `1` (`sm_90+`) | KL `0.00035` | Persistent 1-launch cooperative GDN middle (`qkv+z + conv + ab + rec + norm + q8_1 + out_proj`, `0` spills, `+4 MiB` scratch, `-0.20 to -0.42 ms/win`) |
| `STRATA_DENSE_TC` | `1` (`sm_90+`) | KL `0.00035` | Persistent `cp.async` + PDL INT8 Tensor Core `dense_tc` / `dense_tc_pair` (`Q8_0` + K-quants + IQ3_S/IQ4_XS) |
| `STRATA_GDN_FUSED_REC` | `1` (`sm_90+`) | KL `0.00035` | 1-launch cluster fused `dec_gdn_rec` (used on layers where early KV prefetch side stream is open) |
| `STRATA_QSA_PAR3` | `1` (`sm_90+`) | 0-ULP | 3-branch priority-stream QSA + `qsa_qproj_half` + fused QSA pre/post + gated merge+`q8_1` (`-0.28 to -0.44 ms/win`, `-20.7%` QSA) |
| `STRATA_GRAPH_PRIO` | `1` (with `QSA_PAR3`) | 0-ULP | Priority CUDA-graph side streams during verify (`=0` disables) |
| `STRATA_ADAPT_EARLY` | `1` | 0-ULP | Persistent `AdaptWorker` woken after layer 39 doorbell (`set_served_hook`), batched H2D, post-draft D2H shadows, deferred `res_patch` (`adapt wait/join -> 0.00/0.00 ms/win`) |
| `STRATA_PF_FUSED_IQ3S_Q4K` | `1` (CUDA) | Better vs FP16 | Fused INT8 TC MoE prefill for `(IQ3_S, Q4_K)` layers (24/40 on `UD-Q3_K_XL`, `2.34x` MoE prefill speedup, `100/100` top-1 & KL `0.00203 < 0.00220` vs exact FP16) |
| `STRATA_PREFILL_DYNAMIC_CHUNK` | `1` (`--serve`) | 0-ULP | Dynamic large prompt chunks up to `10.5-11.8k` tok within `<=85%` cache and `<=2,350 MiB` lend RAM cap (`-52% to -65%` `experts_streamed`) |
| `STRATA_PREFILL_PLE_CARRY` | `1` (`--serve`) | 0-ULP | Overlaps next prompt segment's chunk-0 SSD PLE read with current segment's final chunk GPU compute |
| `STRATA_ASYNC_LOAN_RETURN` | `1` (`--serve`) | 0-ULP | Background 64-slot batched DMA restoration of lent GPU expert slots ordered hottest-first (`0` windows before full publication) |
| `STRATA_SELECT_LONG` | `0` (opt-in) | 0-ULP | Multi-CTA QSA top-k + `block_scores_dx` (`#8516+#8527`, compiled on all CUDA builds; useful past `150k` ctx or on smaller GPUs) |
| `STRATA_IQ512_DOWN` | `0` (opt-in) | 0-ULP | AVX-512 multi-token IQ down dispatch (`#9292`, `=1` `iq512x_rows`, `=2` `iq512_rows`) |

**How Qwen4 early KV prefetch executes:**
- Forks a lowest-priority side stream (`kv_pf_stream_`) inside the verify CUDA graph at layer `l_target - lead`.
- Runs target `hc_attn` (read-only), `indexer.q_proj` + norm/RoPE, `qsa_block_scores[_long]`, `qsa_block_topk[_long]`, and `kv_stream_prefetch` (24-CTA copy).
- Skips incomplete tail blocks (`b >= pos0_block`), protects `slot_block >= pos0_block` from eviction (race-free with `kv_append`), marks prefetched slots `slot_ref = 0` (false positives evicted first, never sets overflow), and supports both `G == 1` (`T <= 8`) and `G == 2` (`T = 9..12`).
- Two-stage join: `kv_pf_idx_done_` before `idx_append` (no `idx_pooled` race) and `kv_pf_join_` right before `qsa_kv_resolve` (overlaps PCIe transfer across `l_target - 1` and `l_target`'s projections + exact indexer).

---

### 2.2 Inkling-2-Mini (`strata-inkling` & `strata_server.py`)

| CLI Flag (`strata-inkling` / `strata_server.py`) | Env Var | Default | Values / Effect | Experiment Notes |
|---|---|---|---|---|
| `--kv kvq` / `--kv-cache kvq` | `STRATA_INK_KVQ` | `auto` (FP8) | `auto`, `kvq`, `fp8`, `fp16`, `k8v8`, `k8v4` | Enables two-tier KVQ (`0 B/tok` PP KV, `3.27 KiB/tok` TG K2V1 codes+tables + pinned FP8 host + LRU) on single-slot CUDA |
| `--chunk N` | `STRATA_INK_CHUNK_AUTO` | Auto | Prefill chunk size (e.g. `512`, `1024`, `2048`, `4096`) | With `--kv kvq --kvq-phase-sep on`: use `2048` on 16 GB, `1024` on 12 GB |
| `--kvq-rcap N` | `STRATA_INK_KVQ_RCAP` | `4096` | Exact FP8 resident LRU rows per global visit (`+4` pinned sinks) | Raise (e.g. `8192`) for tighter KL when extra VRAM is free; lower (`2048`) to save ~16 MiB |
| `--kvq-lead2 on\|off` | `STRATA_INK_KVQ_LEAD2` | `on` | `on`/`1` enables Lead-2 async lookahead prefetch + background CPU worker; `off`/`0` uses exact `q` synchronously | Toggle `off` to isolate Lead-2 lookahead recall/latency impact |
| `--kvq-score-m N` | `STRATA_INK_KVQ_SCORE_M` | `2` | Cap lookahead `score_topk` + `earlyQ` batch rows on verify trees (`0` = all `M`) | `2` cuts verify scoring ~3-4x at 76k-300k with negligible recall loss |
| `--kvq-phase-sep on\|off` | `STRATA_INK_KVQ_PHASE_SEP` | `on` | `on`/`1` shrinks act/MoE/SWA slabs during decode and aliases lifetime with KVQ codes+res; `off`/`0` keeps permanent full slabs | Required to fit `--chunk 2048` + 100% GPU experts on 16 GB (and `--chunk 1024` on 12 GB) |
| `--kvq-exact on\|off` | `STRATA_INK_KVQ_EXACT` | `off` | `on`/`1` bypasses K2V1 codes and attends over host-exact FP8 KV | Diagnostic mode to separate K2V1 quantization KL from engine differences |
| `--kvq-prof on\|off` | `STRATA_INK_KVQ_PROF` | `off` | `on`/`1` enables per-op KVQ CUDA-event profiler (works with CUDA graphs active) | Reports `score`, `scat`, `aRes`, `aCode`, `stats` ms/step |
| `--dspark-kv-cap N` | `STRATA_INK_DSPARK_KV_CAP` | `8192` on `<= 20 GiB`, else `0` | Sliding-ring token cap for DSpark global KV layer (`0` = uncapped) | Fixes DSpark KV at `34 MiB` (`-160 MiB` @76k, `-1,170 MiB` @300k) |
| `--tier-shadow-mb N` | `STRATA_INK_TIER_SHADOW_MB` | `1024` | Adaptive expert tier shadow RAM buffer in MiB (`0` = zero-shadow sync-D2H complement, `-1` = legacy 100% RAM duplication) | Replaces `12.20 GB` full RAM duplication with complement + bounded shadow (`5.67 GB` on 12 GB, `1.47 GB` on 16 GB hybrid); `0` sync D2H stalls |
| `--tier-bg-d2h N` | `STRATA_INK_TIER_BG_D2H` | `6` | Max quiet-PCIe async D2H pre-shadows batched per tier round on non-blocking `shadow_st` (`0` = disable background D2H) | Keeps the coldest VRAM experts pre-shadowed in RAM between swap rounds with zero CPU sync and zero per-token WDDM flush |
| `--emulate-vram-mib N` | `STRATA_INK_EMULATE_VRAM_MIB` | Unset (off) | Caps reported VRAM to `N` MiB and disables DXGI guard bypass (`0` = off) | Use `16303` (16 GB) or `12227` (12 GB) to benchmark smaller cards on a 32 GB GPU |
| `--vram-reserve-mib N` | *(CLI only)* | Auto | Minimum VRAM reserve in MiB held back from expert placement | Useful for leaving extra headroom for other processes or testing tight budgets |

Additional low-level Inkling diagnostic env vars (default ON unless noted):
- `STRATA_INK_TIER=0` (default `1`): disable adaptive expert tiering (falls back to static core-first VRAM fill + 256 MiB promotion ring).
- `STRATA_INK_TIER_CORE_BONUS=F` (default `1.0`): keep-bonus added to 3x-looped core experts (`L6..17`) during decode eviction comparisons, reducing subsequent prefill PCIe streaming.
- `STRATA_INK_TIER_ROWS=N` / `STRATA_INK_TIER_SWAPS=N` (defaults `4` / `16`): token cadence and swap cap per adaptive tier round.
- `STRATA_INK_TIER_LOG=1` (default off): log periodic `[InkTier]` round/swap/D2H counters.
- `STRATA_INK_DSPARK_BF16=1` (default `0`): widen 2D DSpark GGUF weights back to BF16 (`+296 MiB` vs `Q8ROW`).
- `STRATA_INK_SLAB=0` (default `1`): disable contiguous KV + activation slabs on single-GPU runs.
- `STRATA_INK_SM120_PF_ATTN=0` (default `1` on `sm_120`): disable zero-DRAM FlashAttention prefill (`-144 MiB`, `+18-59%` PP when on).
- `STRATA_INK_SM120_TC_ATTN=0` (default `1` on `sm_120`): disable `TC_ATTN` on single-slot verify trees.
- `STRATA_INK_IQ_TC_MASK` (default `0x1FF`): bitmask controlling native GGUF INT8 TC MoE kernels (`NVFP4` type 40, `Q3_K` type 11, etc.).

---

## 3. Baseline Measurements (RTX 5090, PCIe 5.0 x16, Windows WDDM)

### 3.1 Qwen4-35B-A3B (`UD-Q4_K_XL`, `q4_lite`) vs `jetbrains-hw/main` (`705277faa`)

Setup: `--kv int8 --max-context 311296 --prefill 4096 --mtp --spec 4`, 2 reps (run 1 warm shown), prompts: `32k` (`28,828` tok), `76k` (`71,127` tok), `300k` (`288,856` tok, War & Peace).

| Memory Tier / Mode | Prompt | `jetbrains-hw/main` PP / TG (KV hit, sync RAM) | Branch (`lead=1, max_miss=512`) PP / TG (KV hit, sync RAM) | TG Delta / Sync Misses |
|---|---|---:|---:|---|
| **12 GB** (`reserve=20831`, `res16k`) | `32k` | `9,795` / `179.2 t/s` (`96.37%`, `165.9 MiB`) | `9,768` / **`183.2 t/s`** (**`99.41%`**, `37.0 MiB`) | **+2.2%** / **-78% sync RAM** |
| **12 GB** (`reserve=20831`, `res16k`) | `76k` | `10,679` / `234.6 t/s` (`87.58%`, `341.8 MiB`) | `10,680` / **`262.8 t/s`** (**`95.85%`**, `114.2 MiB`) | **+12.0%** / **-67% sync RAM** |
| **12 GB** (`reserve=20831`, `res16k`) | `300k` | `9,872` / `125.6` -> `158.4 t/s` (`85.68%`, `1,389 MiB`) | `9,834` / `128.9` -> `154.6 t/s` (**`92.77%`**, `690 MiB`) | r0 **+2.6%**, r1 -2.4%* / **-50% sync RAM** |
| **16 GB** (`reserve=16735`, `res16k`) | `32k` | `11,548` / `266.8 t/s` (`96.62%`, `221.4 MiB`) | `11,647` / `262.9 t/s` (**`99.36%`**, `44.4 MiB`) | -1.5%* / **-80% sync RAM** |
| **16 GB** (`reserve=16735`, `res16k`) | `76k` | `12,123` / `409.6 t/s` (`87.31%`, `349.2 MiB`) | `12,149` / **`424.5 t/s`** (**`95.82%`**, `108.0 MiB`) | **+3.6%** / **-69% sync RAM** |
| **16 GB** (`reserve=16735`, `res16k`) | `300k` | `10,438` / `209.2 t/s` (`84.58%`, `1,661 MiB`) | `10,452` / **`240.3 t/s`** (**`93.17%`**, `634 MiB`) | **+14.9%** / **-62% sync RAM** |
| **32 GB** (`reserve=512`, `res16k`) | `32k` | `13,490` / `458.2 t/s` (`96.33%`, `188.8 MiB`) | `13,496` / **`458.4 t/s`** (**`99.37%`**, `32.3 MiB`) | **+0.0%** / **-83% sync RAM** |
| **32 GB** (`reserve=512`, `res16k`) | `76k` | `13,474` / `601.8 t/s` (`87.52%`, `302.1 MiB`) | `13,464` / `597.8 t/s` (**`95.99%`**, `97.2 MiB`) | -0.7% / **-68% sync RAM** |
| **32 GB** (`reserve=512`, `res16k`) | `300k` | `11,194` / `280.3 t/s` (`85.14%`, `1,509 MiB`) | `11,184` / `278.1 t/s` (**`93.85%`**, `609 MiB`) | -0.8% / **-60% sync RAM** |
| **32 GB** (`reserve=512`, full-VRAM KV) | `32k / 76k / 300k` | `449.2 / 592.0 / 298.0 t/s` (`31,860 MiB`) | `449.6 / 589.4 / 297.9 t/s` (`31,860 MiB`) | **0.0%** (prefetch off, zero overhead) |

*\*Within adaptive expert-cache / MTP acceptance trajectory variance; per-lookup step latency matched within `0.3%`.*

**Qwen4 parameter sweep notes (32 GB `res16k`):**
- `lead=1, max_miss=512`: `458.4 / 597.8 / 278.1 t/s`, KV hit `99.37% / 95.99% / 93.85%`.
- `lead=2, max_miss=512`: `454.4 / 603.8 / 272.6 t/s`, KV hit `98.96% / 94.23% / 91.21%`.
- `lead=1, max_miss=1024`: `457.2 / 593.2 / 272.4 t/s`, KV hit `99.38% / 97.01% / 94.51%`.

**Qwen4 teacher-forced KL (`N=100`, `V=248,320`, `--kv int8 --kv-resident 16384`):**
- vs `jetbrains-hw/main`: **`100/100 (100.0%)` top-1, `KL = 0.000000`, `max = 0.000000` (bit-exact)** on both `32k` (`T=1`) and `76k` (MTP `T<=6`).
- vs `JetBrains-Hardware/llama.cpp` exact sparse `f16` teacher: `99/100` (`KL = 0.003553`, `ppl = 1.0046`) at `32k`; `100/100` (`KL = 0.000238`, `ppl = 1.0031`) at `76k` MTP.
- Rolling shadow pool `--serve` greedy parity on 16 GB `76k` (`r0` + `r1`): **`100/100` exact token match** vs default `arena_src` across `1,603` zero-D2H swaps + `545` sync-D2H swaps + `635` background D2H pre-shadows.

#### 3.1.1 Qwen4-35B-A3B Host RAM & Rolling Shadow Pool Benchmarks (RTX 5090, `--kv-resident 16384 --mtp --spec 4`, no repeated requests)

**A. Realistic 5-turn growing-prefix agent session with long natural decode (`46.9k -> 54.8k -> 65.0k -> 68.8k` preheat turns + `71.2k` natural-EOS design-doc turn generating `6,070-8,192 tok` over `24-49 s`, `--max-context 131072`, each turn run once):**

| Config (`UD-Q4_K_XL`) | VRAM Cap | Load | Peak RAM WS | T1 (`46.9k`) PP | T5 (`71.2k`->`79k`) Gen Tok (Time) | T5 Steady TG (`ms/step`, MTP `tok/step`) | T5 `exp_hit` | T5 Zero-D2H / Sync-D2H |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Default (`arena_src`, `--ple-io ram`) | 16 GB | `11.9 s` | `35.58 GiB` | `11,935` | `6,070 tok` (`23.6 s`, stop) | **`257.4 t/s`** (`9.74 ms`, `2.51`) | `94.4%` | n/a |
| **Shadow Pool** (`--resident-experts --exchange-rotate on --resident-shadow-mb 1024`) | **16 GB** | `14.1 s` | **`26.58 GiB` (`-9.0 GiB`)** | **`11,985`** | `6,208 tok` (`25.0 s`, stop) | **`248.7 t/s`** (`10.26 ms`, `2.55`, **`96.6%`**) | `94.0%` | **`29,981 / 2,620` (`92.0%`)** |
| **Shadow Pool + `--ple-io direct` (MTP)** | **16 GB** | **`9.1 s`** | **`15.92 GiB` (`-19.7 GiB`!)** | `11,182` | `8,192 tok` (`33.2 s`, cap) | **`246.9 t/s`** (`10.13 ms`, `2.50`, `95.9%`) | `94.4%` | `38,131 / 3,000` (`92.7%`) |
| **Shadow Pool + `--ple-io direct` + DFlash2 RadixArk (`--spec 6`)** | **16 GB** | **`8.0 s`** | **`15.60 GiB` (`-20.0 GiB`!)** | `11,759` | `8,192 tok` (`30.5 s`, cap) | **`268.2 t/s`** (`9.80 ms`, `2.63`, **`104.2%`**) | `93.9%` | `+182` GPU exp (`4,879`) |
| **Shadow Pool + `--ple-io direct` + DFlash2 IncoAI (`--spec 6`)** | **16 GB** | **`9.1 s`** | **`15.60 GiB` (`-20.0 GiB`!)** | `11,366` | `8,192 tok` (`29.9 s`, cap) | **`274.1 t/s`** (`11.21 ms`, `3.07`, `106.5%`) | `93.5%` | `+182` GPU exp (`4,879`) |
| **Same + `--adapt-every 1 --adapt-decay 0.85`** | **16 GB** | **`8.9 s`** | **`15.60 GiB` (`-20.0 GiB`!)** | `11,524` | `8,192 tok` (`27.9 s`, cap) | **`293.4 t/s`** (**`9.81 ms`**, `2.88`, **`114.0%`**) | **`94.6%`** | **`33,422 / 19` (`99.94%`!)** |
| **Strata NVFP4-Q8** (`Avifenesh`, shadow + `ple-direct` + DFlash2 IncoAI + `ae=1`) | **16 GB** | **`7.0 s`** | **`11.96 GiB` (`-23.6 GiB`!)** | `11,186` | `8,192 tok` (`26.3 s`, cap) | **`311.5 t/s`** (**`8.61 ms`**, `2.68`) | **`96.1%`** | **`22,669 / 0` (`100.0%`!)** |
| *Strata NVFP4-Q8 (matched `15,352 MiB` VRAM, `ae=1`)* | *16 GB* | *`7.1 s`* | ***`11.37 GiB`*** | *`11,202`* | *`8,192 tok` (`23.3 s`)* | ***`351.3 t/s`*** (***`8.37 ms`***, *`2.94`*) | ***`96.9%`*** | ***`17,615 / 0` (`100.0%`!)*** |
| **Strata `UD-Q3_K_XL`** (`BEFORE` 3 engine wins: shadow + `ae=1` + DFlash2 IncoAI) | **16 GB** | `7.4 s` | `10.06 GiB` | `10,186` | `8,192 tok` (`22.6 s`, cap) | `362.6 t/s` (`7.88 ms`, `2.86`) | `97.5%` | `6,467` GPU exp (`0` sync) |
| **Strata `UD-Q3_K_XL` (ALL 3 WINS + static `en` vocab)** | **16 GB** | **`7.3 s`** | **`9.40 GiB`** | `10,417` | `4,539 tok` (`11.5 s`, stop) | `394.1 t/s` (**`7.07 ms`**, `2.78`, `55.4%`) | **`98.3%`** | `6,917` GPU exp |
| **+ `1,024` dynamic context rows (`--spec 6` / `--spec 8`)** | **16 GB** | **`7.6 s`** | **`9.40 GiB`** | `10,334` | `3,177` / `8,192 tok` | **`414.1` / `435.1 t/s`** (`7.29`/`7.67 ms`, **`3.02`/`3.34`**) | **`98.1%`** | **`6,917` GPU exp** |
| **+ Tier-1 lossless VRAM recovery (`b69c9fa62`, `--spec 8`)** | **16 GB** | **`6.5 s`** | **`9.12 GiB`** | `10,478` | `8,192 tok` (`17.0 s`, cap) | **`483.3 t/s`** (`8.13 ms`, `3.93`, `draft 0.84`) | **`98.2%`** | **`7,362` GPU exp** (`14,780 MiB`) |
| **+ P0+P1+P2 (`3b501361f`, strict 0-ULP, `--spec 8`)** | **16 GB** | **`6.5 s`** | **`9.16 GiB`** | `10,580` | `8,192 tok` (`16.1 s`, cap) | **`508.5 t/s`** (**`7.44 ms`**, `3.78`, **`draft 0.64`**) | **`98.8%`** | **`7,362` GPU exp** (`14,794 MiB`) |
| **+ P3 GDN `mid_chain` + `dense_tc` (`d5727ed53`, `--spec 8`)** | **16 GB** | **`6.5 s`** | **`9.17 GiB`** | `10,579` | `5,339 tok` (`12.0 s`, stop)* | `445.2 t/s`* (**`7.31 ms`**, `GPU-reach 5.12`, `draft 0.66`) | **`98.7%`** | **`7,362` GPU exp** (`14,796 MiB`) |
| **+ P4a + P8 + P10 (`c9fa95c5b`, `--spec 8`)** | **16 GB** | **`6.5 s`** | **`9.41 GiB`** | **`13,284-13,854`** | `8,192 tok` (`15.0 s`, cap) | **`544.7 t/s`** (**`6.88-7.17 ms`**, `3.91`, `GPU-reach 4.72-4.75`, `adapt 0.00`) | **`98.5-98.6%`** | **`7,362` GPU exp** (`14,782 MiB` clean) |
| *Same with `Q8_0+BF16` DFlash2 (`539 MB`, `--spec 6`)* | *16 GB* | *`7.4 s`* | *`9.70 GiB`* | *`10,420`* | *`8,192 tok` (`19.4 s`)* | *`423.1 t/s` (`7.60 ms`, `3.22`, `62.9%`)* | *`97.6%`* | *`-205` GPU exp* |
| **Strata `UD-Q4_K_XL` (ALL 3 WINS + `1,024` ctx rows)** | **16 GB** | **`8.5 s`** | **`14.94 GiB`** | `11,815` | `6,782 tok` (`21.4 s`, stop) | **`317.3 t/s`** (`8.22 ms`, `2.61`) | **`95.7%`** | **`5,220` (`+341`) GPU exp** |
| *Reference: Basalt v0.7.2 NVFP4 (`15,352 MiB` VRAM, `dflash2`, `6,490` GPU exp)* | *16 GB* | *`10.5 s`* | *`21.16 GiB`* | *`14,201`* | *`8,192 tok` (`16.5 s`)* | *`496.6 t/s` (`7.14-7.28 ms`, `3.54`, `draft 0.97`)* | *`97.8%`* | *n/a* |
| Default (`arena_src`, `--ple-io ram`, MTP) | 12 GB | `13.5 s` | `35.58 GiB` | `10,311` | `7,503 tok` (`43.7 s`, stop) | **`171.7 t/s`** (`14.40 ms`, `2.47`) | `83.7%` | n/a |
| **Shadow Pool** (`--resident-experts --exchange-rotate on --resident-shadow-mb 1024`, MTP) | **12 GB** | `14.1 s` | **`30.56 GiB` (`-5.0 GiB`)** | `10,294` | `8,192 tok` (`48.8 s`, cap) | **`167.8 t/s`** (`15.45 ms`, `2.59`, `97.7%`) | `82.4%` | `72,348 / 96` (`99.87%`!) |
| **Shadow Pool + `--ple-io direct` (MTP)** | **12 GB** | **`9.0 s`** | **`19.92 GiB` (`-15.7 GiB`!)** | `9,697` | `8,192 tok` (`48.8 s`, cap) | **`167.7 t/s`** (`16.40 ms`, `2.75`, `97.7%`) | `81.2%` | `72,059 / 123` (`99.83%`!) |
| **Shadow Pool + `--ple-io direct` + DFlash2 RadixArk (`--spec 6`)** | **12 GB** | **`8.7 s`** | **`19.62 GiB` (`-16.0 GiB`!)** | `10,065` | `8,192 tok` (`45.0 s`, cap) | **`182.2 t/s`** (`14.28 ms`, `2.60`, **`106.1%`**) | `84.3%` | `+185` GPU exp (`2,824`) |
| **Shadow Pool + `--ple-io direct` + DFlash2 IncoAI (`--spec 6`)** | **12 GB** | **`8.7 s`** | **`19.60 GiB` (`-16.0 GiB`!)** | `9,783` | `7,393 tok` (`37.9 s`, stop) | **`194.9 t/s`** (`14.83 ms`, **`2.89`**, **`113.5%`**) | **`84.5%`** | `+185` GPU exp (`2,824`) |
| **Strata `UD-Q3_K_XL`** (`BEFORE` 3 engine wins: shadow + `ae=1` + DFlash2 IncoAI) | **12 GB** | `7.5 s` | `14.06 GiB` | `9,721` | `5,286 tok` (`21.0 s`, stop) | `252.2 t/s` (`10.20 ms`, `2.57`) | `91.4%` | `3,742` GPU exp (`3` sync) |
| **Strata `UD-Q3_K_XL` (ALL 3 WINS + static `en` vocab)** | **12 GB** | **`7.3 s`** | **`13.40 GiB`** | `10,040` | `6,807 tok` (`24.3 s`, stop) | `280.5 t/s` (`9.57 ms`, `2.68`, `55.3%`) | `91.9%` | `4,192` GPU exp |
| **+ `1,024` dynamic context rows (`--spec 6`)** | **12 GB** | **`7.4 s`** | **`13.39 GiB`** | `10,027` | `4,431 tok` (`14.5 s`, stop) | **`304.7 t/s`** (**`9.43 ms`**, **`2.87`**, **`59.6%`**) | **`92.2%`** | **`4,192` GPU exp** |
| **+ Tier-1 lossless VRAM recovery (`b69c9fa62`, `--spec 6`)** | **12 GB** | **`6.4 s`** | **`13.11 GiB`** | `10,050` | `4,230 tok` (`13.0 s`, stop) | **`325.4 t/s`** (`8.94 ms`, `2.91`, `draft 0.88`) | **`93.7%`** | **`4,637` GPU exp** (`10,684 MiB`) |
| **+ P0+P1+P2 (`3b501361f`, strict 0-ULP, `--spec 6`)** | **12 GB** | **`6.4 s`** | **`13.16 GiB`** | `10,170` | `8,042 tok` (`25.3 s`, stop) | `318.5 t/s` (`9.04 ms`, `2.88`, `draft 0.77`) | `93.4%` | **`4,637` GPU exp** (`10,698 MiB`) |
| **+ P3 GDN `mid_chain` + `dense_tc` (`d5727ed53`, `--spec 6`)** | **12 GB** | **`6.4 s`** | **`13.18 GiB`** | `10,172` | `8,192 tok` (`23.4 s`, cap) | **`349.7 t/s`** (**`8.73 ms`**, `3.05`, **`GPU-reach 4.41`**) | **`94.2%`** | **`4,637` GPU exp** (`10,700 MiB`) |
| **+ P4a + P8 + P10 (`c9fa95c5b`, `--spec 6`)** | **12 GB** | **`6.5 s`** | **`13.41 GiB`** | **`13,395-13,543`** | `8,192 tok` (`22.1 s`, cap) | **`371.5 t/s`** (**`8.48-9.01 ms`**, `3.11-3.35`, **`GPU-reach 4.14-4.15`**, `adapt 0.00`) | **`93.4-94.0%`** | **`4,637` GPU exp** (`10,686 MiB` clean) |
| *Reference: Basalt v0.7.2 NVFP4 (`11,256 MiB` VRAM, `--spec 8`, `4,063` GPU exp)* | *12 GB* | *`10.5 s`* | *`21.99 GiB`* | *`13,977`* | *`7,062 tok` (`22.2 s`)* | *`317.7 t/s` (`9.21 ms`, `2.93`)* | *`91.4%`* | *n/a* |
| **Strata `UD-Q3_K_XL` (`c9fa95c5b`, `--kv-resident 0 --spec 8`)** | **32 GB** | **`6.9 s`** | **`5.08 GiB`** | **`13,999`** | `4,949 tok` (`8.9 s`, stop) | **`557.8 t/s`** (**`5.60 ms`**, `3.12`, `draft 0.60`; T1 `4.92 ms`) | **`100%`** | **`10,240` GPU exp** (`21,852 MiB`) |
| *Reference: Basalt v0.7.2 NVFP4 (`24,354 MiB` VRAM, `--spec 8`, `10,240` GPU exp)* | *32 GB* | *`10.0 s`* | *`14.17 GiB`* | *`17,834`* | *`8,192 tok` (`17.1 s`)* | *`478.5 t/s` (`6.05 ms`, `2.89`; T1 `6.19 ms`)* | *`100%`* | *n/a* |
| *Same with `Q8_0+BF16` DFlash2 (`539 MB`, `--spec 6`)* | *12 GB* | *`7.4 s`* | *`13.69 GiB`* | *`9,991`* | *`4,119 tok` (`14.3 s`)* | *`288.6 t/s` (`11.11 ms`, `3.21`, `64.2%`)* | *`89.7%`* | *`-205` GPU exp* |
| **Strata `UD-Q4_K_XL` (ALL 3 WINS + static `en` vocab)** | **12 GB** | **`8.4 s`** | **`18.94 GiB`** | `10,407` | `8,066 tok` (`39.5 s`, stop) | **`204.0 t/s`** (`12.29 ms`, `2.51`) | `87.3%` | **`3,163` (`+339`) GPU exp** |

*\*P0+P1+P2 (`3b501361f`) is strictly 0-ULP bit-identical (`100/100` on `ref_32k`, `512/512` on `ref_76k` T1). P3 (`d5727ed53`) adds `mid_chain`/`dense_tc`/`dec_gdn_rec` (teacher-forced KL `N=100, V=248,320`: `T=8` `100/100` top-1, mean KL `0.000348`; `T=1` `99/100` top-1, mean KL `0.000647`; vs `llama.cpp` exact f16 teacher `T=1` mean KL `0.008541` vs `0.009804` stock). P4a+P8+P10 (`c9fa95c5b`) add 0-ULP 3-branch parallel QSA (`f9461c75b`), 0-ULP early `AdaptWorker` (`c9fa95c5b`), and fused `IQ3_S/Q4_K` TC MoE + dynamic large-chunk borrow + async loan return (`975c2bf1e`, `00d3a34c1`): combined vs P10-only KL is `0.000000` (`100/100` top-1 on `T=1` & `T=8`), combined vs exact FP16 prefill is `100/100` top-1 (`KL 0.002032` at `T=1`, `0.001600` at `T=8`, strictly better than `4cab2da59`'s `99/100`, `0.002195`), and `STRATA_ADAPT_CHECKRES=1` passed with `0` residency mismatches.*

*On 12 GB over 8,192 continuous tokens (48.8 s decode), the 1 GiB rolling shadow pool eliminates `99.83-99.87%` of blocking sync-D2H swaps (`72k` zero-D2H vs `~100` sync-D2H), delivering `97.7%` of full-RAM TG while cutting `15.7 GiB` RAM with `--ple-io direct`. On 16 GB, `Shadow Pool + --ple-io direct` cuts `19.7 GiB` RAM (`35.6 -> 15.9 GiB`) at `95.9%` of full-RAM TG (`246.9` vs `257.4 t/s`).*

**B. Cold single-shot (`r0` only, `--max-context 311296`, natural EOS stop -- note `ref_32k` stops at `114-157 tok` and `ref_76k` at `100 tok`, while `ref_300k` generates full `256 tok`):**

| Config (`UD-Q4_K_XL`) | VRAM Cap | Host RAM WS | 32k PP / TG (`114-157 tok`) | 76k PP / TG (`100 tok`) | 300k PP (`TTFT`) / TG (`256 tok`) |
|---|---|---:|---:|---:|---:|
| Default (`arena_src`, full-dup) | 16 GB | `37.2 GiB` | `10,845` / `158.6` (`119t`) | `12,134` / `266.7` (`100t`) | `10,652` (`27.15 s`) / `197.6` (`256t`) |
| Stock `--resident-experts + ROTATE=1` *(pre-fix)* | 16 GB | `25.9 GiB` | `9,748` / `141.0` | `10,377` / `258.9` (`100t`) | `9,065` (`31.89 s`) / `178.1` (`256t`) |
| **Shadow Pool** (`--resident-experts --exchange-rotate on --resident-shadow-mb 1024`) | **16 GB** | **`26.7 GiB` (`-10.5 GiB`)** | **`11,499` / `161.6`** (`157t`) | **`12,349`** / `220.3` (`100t`) | **`10,642` (`27.17 s`)** / `165.9` (`256t`) |
| Default (`arena_src`, full-dup) | 12 GB | `37.2 GiB` | `9,103` / `118.9` (`119t`) | `10,461` / `199.3` (`100t`) | `9,841` (`29.38 s`) / `131.3` (`256t`) |
| **Shadow Pool** (`--resident-experts --exchange-rotate on --resident-shadow-mb 1024`) | **12 GB** | **`30.7 GiB` (`-6.5 GiB`)** | **`9,637`** / `109.2` (`114t`) | **`10,620`** / `123.8` (`100t`) | **`9,983` (`28.97 s`) / `132.2`** (`256t`) |
| **32 GB auto skip-dup (`STRATA_CUDA_SKIP_DUP_ARENA=1` default)** | **32 GB** | **`14.5 GiB` (`-22.7 GiB`!)** | **`13,087` / `395.3`** (`114t`) | **`13,535` / `588.8`** (`100t`) | *(--)* |

---

### 3.2 Inkling-2-Mini (`UD-Q3_K_XL.gguf`, `strata-inkling`) vs Stock and `llama.cpp --kvq`

Setup: `128k` ctx (`320k` for 300k), greedy, `--emulate-vram-mib 16303` (16 GB) / `12227` (12 GB), prompts: `req_32k` (`32,144` tok), `req_76k` (`75,985` tok), `300k` (`300,069` tok, War & Peace).

| Config | VRAM Cap | 32k PP / TG | 76k PP / TG | 300k PP / TG (Wall) | Peak VRAM (76k / 300k) | Placement |
|---|---|---:|---:|---:|---:|---|
| Stock `strata-inkling` (`--kv fp8`, no draft) | 16 GB | `3,970` / `86.9` | `2,827` / `25.6` | *(evicts 1,297 exp)* | `14.21 GiB` / -- | 2,624 GPU / 448 host; host KV |
| `llama.cpp --kvq` (no draft) | 16 GB | `6,696` / `101.5` | `6,398` / `93.6` | `4,528` / `68.7` (`73.9 s`) | `14.23` / `14.33 GiB` | 3,072/3,072 GPU, KVQ |
| `llama.cpp --kvq` + `Ninnix96` | 16 GB | `6,429` / `188.3` | `6,138` / `127.1` | `4,412` / `74.5` (`75.1 s`) | `14.73` / `14.79 GiB` | 3,072/3,072 GPU + DSpark |
| **This branch (`--kv kvq --chunk 2048`, no draft)** | **16 GB** | **`6,587` / `120.4`** | **`6,457` / `113.8`** | **`4,864` / `87.1` (`67.8 s`)** | **`14.63` / `14.75 GiB`** | **3,072/3,072 (100%) GPU**, KVQ |
| **This branch (`--kv kvq --chunk 2048` + `Ninnix96`)** | **16 GB** | **`6,561` / `172.2`** | **`6,433` / `159.0`** | **`4,846` / `97.3` (`67.4 s`)** | **`15.25` / `15.33 GiB`** | **3,072/3,072 (100%) GPU + DSpark**, KVQ |
| **This branch (`--kv kvq --chunk 1024`, no draft)** | **12 GB** | **`3,508` / `69.0`** | **`3,876` / `64.2`** | **`2,800` / `57.4` (`116.2 s`)** | **`10.02` / `10.62 GiB`** | **1,815-1,826/3,072 GPU (0 eviction)**, KVQ |
| **This branch (`--kv fp8 --chunk 4096`, no draft)** | **32 GB** | **`16,422` / `167.7`** | **`14,832` / `155.0`** | **`6,384` / `114.5` (`51.7 s`)** | `20.21` / `22.26 GiB` | **3,072/3,072 (100%) GPU**, FP8 |

**Inkling teacher-forced KL vs `llama.cpp` exact `q8_0` (`N=100`, `V=200,058`, `--kv kvq`):**
- 16 GB (`--chunk 2048`, 100% GPU experts): `req_32k` mean `KL = 0.006304`, `p95 = 0.0397`, top-1 **`97%`**, top-5 `100%`, `ppl_ratio = 1.0060`; `req_76k` mean `KL = 0.009450`, `p95 = 0.0515`, top-1 **`94%`**, top-5 `100%`, `ppl_ratio = 1.0095`.
- 12 GB (`--chunk 1024 --tier-shadow-mb 1024`, hybrid shadow-complement): `req_32k` mean `KL = 0.006137`, `p95 = 0.0330`, top-1 **`97%`**, top-5 `100%`, `ppl_ratio = 1.0065`; `req_76k` mean `KL = 0.009025`, `p95 = 0.0299`, top-1 **`92%`**, top-5 `100%`, `ppl_ratio = 1.0125`.

#### 3.2.1 Inkling Host RAM & Shadow-Complement `InkTier` Benchmarks (RTX 5090, no repeated requests)

**A. Realistic 5-turn growing-prefix agent session with long natural decode (`req_76k` turns: `46.4k -> 59.1k -> 69.5k -> 73.5k` preheat + `76.1k -> 80.2k` design-doc turn generating `4,096 tok` over `27-72 s`, `--max-context 131072`):**

| Config (`UD-Q3_K_XL.gguf`, `--kv kvq`) | VRAM Cap | Pinned Expert Arena | RAM WS (Load / @80k / Peak) | T1 (`46.4k`) PP | T5 Gen Tok (Time) | T5 Steady TG (`t/s`) |
|---|---|---:|---:|---:|---:|---:|
| Full-dup (`--tier-shadow-mb 12288`, legacy `TIER=1` equiv) | 12 GB | `12.20 GB` | `14.14 / 16.15 / 16.22 GiB` | `3,720` | `4,096 tok` (`59.8 s`) | `68.5 t/s` |
| Static (`STRATA_INK_TIER=0`, no swap) | 12 GB | `4.60 GB` | `7.04 / 9.06 / 9.12 GiB` | `3,983` | `4,096 tok` (`71.7 s`) | `57.1 t/s` (`-16.6%`) |
| Zero-shadow complement (`--tier-shadow-mb 0`, sync D2H) | 12 GB | `4.60 GB` | `7.07 / 9.08 / 9.15 GiB` | `3,706` | `4,096 tok` (`61.2 s`) | `66.9 t/s` (`-2.3%`) |
| **Shadow-Complement (`--tier-shadow-mb 1024 --tier-bg-d2h 6`)** | **12 GB** | **`5.67 GB`** | **`8.06 / 10.07 / 10.14 GiB` (`-6.08 GiB`!)** | **`3,699`** | **`4,096 tok` (`57.2 s`)** | **`71.3 t/s` (`+4.1%` vs full-dup!)** |
| **16 GB `--kv kvq --chunk 2048 --draft off`** | **16 GB** | **`0 GB`** | **`2.78 / 4.81 / 5.32 GiB`** | **`6,747`** | **`4,096 tok` (`35.8 s`)** | **`114.5 t/s`** |
| **16 GB `--kv kvq --chunk 2048` + `Ninnix96` DSpark** | **16 GB** | **`0 GB`** | **`2.78 / 4.89 / 6.32 GiB`** | **`6,655`** | **`4,096 tok` (`26.8 s`)** | **`152.6 t/s` (`+33.3%`)** |

**B. Cold single-shot (`r0` only, `32k / 76k / 300k`, `512 tok` cap per request; `req_76k` stopped at `154-167 tok` on `tool_calls` where noted):**

| Config (`UD-Q3_K_XL.gguf`, `--kv kvq --draft off`) | VRAM Cap | Pinned Expert Arena | Host RAM WS (Load / 300k) | 32k PP / TG (`512t`) | 76k PP / TG (`512t`*) | 300k PP / TG (`512t`) | Sync D2H |
|---|---|---:|---:|---:|---:|---:|---:|
| Legacy `STRATA_INK_TIER=1` (full-dup, pre-release) | 12 GB | `12.20 GB` | `16.24 / 23.01 GiB` | `3,570` / `68.8` | `3,855` / `69.8` | `2,864` / `59.4` | `0` |
| Static `STRATA_INK_TIER=0` (no dup, pre-release) | 12 GB | `4.60 GB` | `9.15 / 15.92 GiB` | `3,941` / `58.8` | `3,829` / `57.4` (`167t`) | `3,027` / `51.7` | `0` |
| Zero-shadow complement (`--tier-shadow-mb 0`) | 12 GB | `4.60 GB` | `7.09 / 13.86 GiB` | `3,664` / `65.3` | `4,063` / `65.4` | `2,933` / `56.7` | `2,422` |
| **Shadow-Complement (`--tier-shadow-mb 1024 --tier-bg-d2h 6`)** | **12 GB** | **`5.67 GB`** | **`8.09 / 14.85 GiB`** | **`3,590` / `66.4`** | **`3,987` / `68.4`** | **`2,963` / `59.3`** | **`0`** |
| 16 GB `--kv kvq --chunk 2048` (0 host experts, post-release) | 16 GB | `0 GB` | **`2.80 / 9.58 GiB`** | `6,606` / `123.3` | `6,572` / `115.0` | `4,969` / `88.7` | `0` |
| 16 GB hybrid (`--kv fp8 --chunk 512 + DSpark`, 111 host exp) | 16 GB | **`1.47 GB`** *(was `12.20 GB`)* | **`4.13 / 4.23 GiB`** *(load/76k)* | `5,256` / `122.0` | `4,848` / `119.5` (`154t`) | *(use `--kv kvq` @300k)* | `0` *(at <=76k)* |

- **12 GB total RAM reduction**: **`-8.15 GiB` (`-50%` at load, `23.01 -> 14.85 GiB` at 300k; `16.22 -> 10.14 GiB` in 80k growing-prefix session)** via `-6.08 GiB` shadow-complement expert arena + `-2.08 GiB` `InkModelFile::release_load_buffers()`, with **0 sync D2H stalls** and **`+4.1%` faster 4,096-token steady decode (`71.3` vs `68.5 t/s`)** vs full-dup.
- **16 GB non-KVQ note**: `--kv fp8` at 300k requires `4.88 GiB` of elastic KV shedding which exceeds a `1 GiB` tail shadow pool; use `--kv kvq` for 300k on 16 GB (0 host experts, `4.81-4.89 GiB` steady RAM @80k, `9.58 GiB` @300k).

---

## 4. Engine Credits & Notices

Engine-side third-party notices for this fork live in `notices/` (model and drafter weight notices are shipped separately with the model distributions):

- **[Strata](https://github.com/Niko1221/Strata)** (`Niko1221` and the Strata contributors, MIT, `LICENSE`): upstream engine base.
- **[Basalt](https://github.com/jesdga95/basalt)** (`Jesús Gulfo` / `jesdga95`, MIT, `notices/BASALT-MIT.txt`): persistent GDN `mid_chain`, INT8 tensor-core `dense_tc`, fused GDN recurrence, parallel QSA kernels (`qsa_dec_fused`, `qsa_mid`, cluster top-k), prefill expert-loan design (`loan_return.hpp`), and the 8-bit hyper-connection read lineage (`hc8`); also guided our independent implementations of dynamic draft-head context rows, pruned selector codebook caching in VRAM, and verify-graph PDL wiring.
- **[strata-nvfp4](https://github.com/sergqwer/strata-nvfp4)** (`sergqwer`, MIT, `notices/STRATA-NVFP4-MIT.txt`; itself crediting Basalt for `hc8`): 8-bit hyper-connection read (`hc8_read.cuh`), single-slab dense allocation (`STRATA_DENSE_SLAB`), and the early persistent adapt worker (`AdaptWorker`, `set_served_hook`, `STRATA_ADAPT_EARLY`).
- **Cherry-picked open upstream Strata PRs** (MIT, `notices/UPSTREAM-PRS-MIT.txt`): `#7993` (`li-yifei`), `#8516` / `#8527` / `#9292` (`osnoser1`), `#9141` / `#9160` (`zacharyblasczyk`), `#9187` (`DevDock-AI`), and `#9204` (`joshuaswarren`).
- **Format compatibility**: mainline DSpark/DFlash GGUF tensor layout defined by `ggml-org/llama.cpp#32218` (`pwilkin`, MIT).

