// engine/src/inkling2/cuda/ink_kvq_attn.cuh - Fused two-tier KVQ attention (K2V1 MMA + resident FP8 + striped radix top-K)
// MIT License - Copyright (c) 2026 Strata contributors
//
// Adapts the code-domain MMA attention and striped top-K scorer from JetBrains-Hardware/llama.cpp
// (ggml/src/ggml-cuda/kvq-attn.cu) for Inkling-2-Mini (D=128, G=8, n_rep=3, n_head=24, C=8192, NO_VGAIN, Strata FP8 exact rows).
//
// Key properties:
//   - Code-domain MMA (m16n8k16 f16->f32) reads 2-bit K (8 words/row) + 1-bit V (4 words/row, NO_VGAIN) with zero per-row F^-1.
//   - Disjoint resident bitmap (resmap) masks resident rows out of coarse blocks; k_kvq_precise_res evaluates them in exact FP8.
//   - Outputs normalized (o_c [M, 24, 128], l_c [M, 24] in natural-log LSE) so ink_kvq_store.cuh merges the trailing exact ring
//     (with relative position bias + optional mode==2 tree ancestors) + attention sinks + sigmoid(gate) in one final pass.
//   - Striped scoring + 4-pass shared-memory radix-select top-K extracts exact top-1024 coarse row indices per KV head.
#pragma once

#include "ink_cuda.cuh"
#include "ink_kvq_codec.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::ink::kvq {

constexpr int   kAttnT        = 64;             // rows per coarse tile
constexpr int   kAttnWarps    = 4;
constexpr int   kAttnNThreads = kAttnWarps * 32; // 128
constexpr int   kAttnLdp      = kAttnT + 8;     // 72 halves per column of P tile
constexpr int   kAttnLdr      = kAttnT + 8;     // 72 uint32 words per word-row of staging
constexpr int   kAttnNBuf     = 2;              // double-buffered cp.async staging
constexpr int   kAttnResRows  = 256;            // resident FP8 rows per block
constexpr int   kTopkBins     = 2048;           // 11-bit coarse histogram bins (bits 30..20)
constexpr int   kTopkMaxCand  = 16384;          // per-head candidate buffer for threshold bucket
constexpr float kAttnLog2E    = 1.4426950408889634f;
constexpr float kAttnScale    = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kAttnScale2   = kAttnScale * kAttnLog2E;

// Kernel arguments for one global visit's coarse + resident attention or scoring pass
struct KvqAttnArgs {
    int cols;         // M * 3 (active query columns per KV head)
    int N;            // cols padded up to multiple of 8
    int M;            // query tokens (1..32)
    int n_coarse;     // total coarse rows [0..n_coarse)
    int n_chunk;      // ceil(n_coarse / kKvqChunkRows)
    int rows_blk;     // coarse rows per block (256, 512, or 1024)
    int n_tiles_blk;  // rows_blk / kAttnT
    int n_cbpc;       // coarse blocks per chunk
    int n_cblk;       // n_chunk * n_cbpc
    int res_cap;      // total resident slots per head (n_sink + lru_cap)
    int n_rblk;       // ceil(res_cap / kAttnResRows)
    int n_part;       // n_cblk + n_rblk
    int nres_words;   // ceil(n_coarse / 32)
    int n_sink;       // leading sink positions masked out during scoring (4)

    // Inputs
    const float*    q;        // [M, 24, 128]
    const uint32_t* kc;       // [n_chunk, 8, kKvqChunkRows, 8] (or strided by kc_chunk_stride)
    const uint32_t* vc;       // [n_chunk, 8, kKvqChunkRows, 4]
    int64_t         kc_chunk_stride; // uint32 elements between chunk pages (8 * C * 8)
    int64_t         vc_chunk_stride; // uint32 elements between chunk pages (8 * C * 4)
    const int8_t*   tinv;     // [n_chunk, 16, 128, 128]
    const float*    taux;     // [n_chunk, 16, 3, 128]

    // Resident exact FP8 cache (per head g in 0..7, slot sl in 0..res_cap-1)
    const uint8_t*  res_k;    // [8, res_cap, 128]
    const uint8_t*  res_v;    // [8, res_cap, 128]
    const float*    res_ks;   // [8, res_cap]
    const float*    res_vs;   // [8, res_cap]
    const int32_t*  ridx;     // [8, res_cap] (< 0 means empty slot)

    // Scratch buffers (allocated inside shared KVQ workspace)
    float*    qtf;    // [n_chunk * 8, N, 128]
    float*    kmax;   // [n_chunk * 8, 4, N]
    float*    kmu;    // [n_chunk * 8, N]
    uint4*    kpair;  // [n_chunk * 8, 64]
    uint2*    vfld;   // [n_chunk * 8, 128]
    int*      nst;    // [n_chunk * 8, 2]
    uint32_t* resmap; // [8, nres_words]

    float*    po;     // [8, n_part, N, 128]
    float*    pm;     // [8, n_part, N]
    float*    pz;     // [8, n_part, N]
    float*    pmc;    // [8, n_cblk, N] (score mode)
    float*    pzc;    // [8, n_cblk, N] (score mode)
    float*    cy;     // [8, n_chunk, N, 128]
    float*    co;     // [8, n_chunk, N, 128]
    float*    cm;     // [8, n_chunk, N]
    float*    cz;     // [8, n_chunk, N]

    // Scoring scratch
    __half*   scp;    // [8, scp_rows, N]
    float*    scm;    // [8, scm_cblk * n_tiles_blk, cols]
    float*    scs;    // [8, 2, N]
    int       scp_rows;
    int       scm_cblk;
    float*    scores; // [8, n_coarse] (max across M of sum across n_rep=3)
    uint32_t* topk_hist;     // [8, kTopkBins]
    uint32_t* topk_meta;     // [8, 4]: thresh_b11, rem_k, out_cnt, cand_cnt
    uint32_t* topk_cand_key; // [8, kTopkMaxCand]
    int32_t*  topk_cand_idx; // [8, kTopkMaxCand]

    // Attention outputs (coarse + resident)
    float*    dst_o;  // [M, 24, 128]
    float*    dst_l;  // [M, 24] natural-log LSE (-INFINITY if empty)
};

// ============================================================================
// Device MMA / cp.async / Bit-Unpack Primitives (sm_80+ / sm_120)
// ============================================================================

static __device__ __forceinline__ float kvq_a_exp2(float x) {
    return (x == -INFINITY) ? 0.0f : exp2f(x);
}

static __device__ __forceinline__ float kvq_a_qscale(const float* kmax, int N) {
    float mx = 0.0f;
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) mx = fmaxf(mx, kmax[sl * N]);
    int e = 0;
    frexpf(mx, &e);
    return (mx > 0.0f) ? ldexpf(1.0f, 15 - e) : 1.0f;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

static __device__ __forceinline__ void kvq_a_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void kvq_a_ldsm_x4(uint32_t* r, const __half* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

static __device__ __forceinline__ void kvq_a_cp4(uint32_t* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
        : : "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}

static __device__ __forceinline__ void kvq_a_cp_wait_all() {
    asm volatile("cp.async.wait_all;" ::);
}

static __device__ __forceinline__ uint32_t kvq_a_to_half2(uint32_t y, uint32_t sub) {
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y), *reinterpret_cast<const __half2*>(&sub));
    return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ uint32_t kvq_a_pair(uint32_t lo, uint32_t hi, uint4 m) {
    const uint32_t x = __funnelshift_r(lo, hi, m.y);
    const uint32_t y = (__byte_perm(x, x >> (m.y >> 8), 0x5410) & m.z) | 0x60016001u;
    return kvq_a_to_half2(y, m.w);
}

static __device__ __forceinline__ uint32_t kvq_a_rows(uint2 lo, uint2 hi, uint32_t sh, uint32_t mk, uint32_t sub) {
    const uint32_t ua = __funnelshift_r(lo.x, hi.x, sh);
    const uint32_t ub = __funnelshift_r(lo.y, hi.y, sh);
    return kvq_a_to_half2((__byte_perm(ua, ub, 0x5410) & mk) | 0x60016001u, sub);
}

template <int NT>
static __device__ __forceinline__ void kvq_a_tile_max(const float (&x)[NT][4], float* s_red, int w, int lane) {
    constexpr int N = NT * 8;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float mx = fmaxf(x[j][c], x[j][c + 2]);
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
            if (lane < 4) s_red[w * N + 8 * j + 2 * lane + c] = mx;
        }
    }
}

template <int NT>
static __device__ __forceinline__ bool kvq_a_tile_update(
    float (&x)[NT][4], float (&m)[NT][2], float (&z)[NT][2], float (&alpha)[NT][2],
    const float* s_red, int lane) {
    constexpr int N = NT * 8;
    const int t4 = lane & 3;
    bool rescale = false;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float mx = m[j][c];
#pragma unroll
            for (int ww = 0; ww < kAttnWarps; ++ww) mx = fmaxf(mx, s_red[ww * N + 8 * j + 2 * t4 + c]);
            alpha[j][c] = (mx == m[j][c]) ? 1.0f : kvq_a_exp2(m[j][c] - mx);
            rescale = rescale || (mx != m[j][c]);
            m[j][c] = mx;
            const float pa = (mx == -INFINITY) ? 0.0f : kvq_a_exp2(x[j][c] - mx);
            const float pb = (mx == -INFINITY) ? 0.0f : kvq_a_exp2(x[j][c + 2] - mx);
            x[j][c]     = pa;
            x[j][c + 2] = pb;
            z[j][c] = z[j][c] * alpha[j][c] + pa + pb;
        }
    }
    return __any_sync(0xFFFFFFFFu, rescale);
}

template <int NT>
static __device__ __forceinline__ void kvq_a_write_mz(
    const float (&m)[NT][2], const float (&z)[NT][2], float* s_red, float* pm, float* pz, int w, int lane) {
    constexpr int N = NT * 8;
    const int t4 = lane & 3;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float s = z[j][c];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane < 4) s_red[w * N + 8 * j + 2 * t4 + c] = s;
        }
    }
    __syncthreads();
    if (w == 0 && lane < 4) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = 8 * j + 2 * t4 + c;
                float s = 0.0f;
#pragma unroll
                for (int ww = 0; ww < kAttnWarps; ++ww) s += s_red[ww * N + n];
                pm[n] = m[j][c];
                pz[n] = s;
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

// ============================================================================
// Kernel 1: kvq_prep (per chunk x kv_head, column groups of NG=8 + final meta block)
// Grid: (n_chunk * 8, N/8 + 1), Block: 128
// ============================================================================

static __global__ void __launch_bounds__(kKvqD) k_kvq_attn_prep(const KvqAttnArgs a, bool attn) {
    constexpr int D = kKvqD;
    constexpr int NG = 8;
    const int tab  = blockIdx.x;
    const int t    = tab / kKvqG;
    const int g    = tab % kKvqG;
    const int grp  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;

    __shared__ float s_q[NG * D]; // 4 KiB (also reused for s_bits/s_off/s_nst in meta block)

    const int8_t* invk = a.tinv + ((int64_t)t * 16 + 2 * g) * (D * D);
    const float*  auxk = a.taux + ((int64_t)t * 16 + 2 * g) * (3 * D);
    const float*  auxv = auxk + (3 * D);

    if (grp < (int)gridDim.y - 1) {
        const int n0 = grp * NG;
        for (int e = tid; e < NG * D; e += D) {
            const int n = n0 + e / D;
            const int i = e % D;
            float qv = 0.0f;
            if (n < a.cols) {
                const int h = g * kKvqRep + (n % kKvqRep);
                const int l = n / kKvqRep;
                qv = a.q[((size_t)l * kKvqHeads + h) * D + i];
            }
            s_q[e] = qv;
        }
        __syncthreads();

        const int c = tid;
        float sa[NG] = {};
        for (int ww = 0; ww < 4; ++ww) {
            float acc[NG] = {};
#pragma unroll
            for (int ii = 0; ii < 32; ++ii) {
                const float x = (float)invk[(ww * 32 + ii) * D + c];
#pragma unroll
                for (int n = 0; n < NG; ++n) acc[n] += x * s_q[n * D + ww * 32 + ii];
            }
#pragma unroll
            for (int n = 0; n < NG; ++n) sa[n] += acc[n];
        }
        const float step = (auxk[2 * D + c] > 0.0f) ? auxk[c] : 0.0f;
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            if (n0 + n < a.N) {
                const float qt = sa[n] * step;
                a.qtf[((int64_t)tab * a.N + n0 + n) * D + c] = qt;
                const float mx = warp_max(fabsf(qt));
                if (lane == 0) a.kmax[((int64_t)tab * 4 + w) * a.N + n0 + n] = mx;
            }
        }
        return;
    }

    // Meta block: kmu, resmap (for t == 0), kpair, vfld, nst
    for (int n = w; n < a.N; n += 4) {
        const int h = g * kKvqRep + (n % kKvqRep);
        const int l = n / kKvqRep;
        float sm = 0.0f;
        for (int i = lane; i < D; i += 32) {
            const float qv = (n < a.cols) ? a.q[((size_t)l * kKvqHeads + h) * D + i] : 0.0f;
            sm += qv * auxk[D + i];
        }
        sm = warp_sum(sm);
        if (lane == 0) a.kmu[(int64_t)tab * a.N + n] = sm;
    }

    if (t == 0 && attn && a.res_cap > 0) {
        uint32_t* rm = a.resmap + (int64_t)g * a.nres_words;
        for (int i = tid; i < a.nres_words; i += D) rm[i] = 0u;
        __syncthreads();
        const int32_t* rg = a.ridx + (int64_t)g * a.res_cap;
        for (int sl = tid; sl < a.res_cap; sl += D) {
            const int32_t idx = rg[sl];
            if (idx >= 0 && idx < a.n_coarse) atomicOr(&rm[idx >> 5], 1u << (idx & 31));
        }
    }

    int* s_bits = reinterpret_cast<int*>(s_q); // [2][128]
    int* s_off  = s_bits + 2 * D;              // [2][128]
    int* s_nst  = s_off + 2 * D;               // [2]
    s_bits[tid]     = (int)auxk[2 * D + tid];
    s_bits[D + tid] = attn ? (int)auxv[2 * D + tid] : 0;
    if (tid < 2) s_nst[tid] = 0;
    __syncthreads();
    if (tid < 2) {
        int o = 0;
        for (int i = 0; i < D; ++i) {
            s_off[tid * D + i] = o;
            o += s_bits[tid * D + i];
        }
    }
    __syncthreads();
    for (int kv = 0; kv < 2; ++kv) {
        if (s_bits[kv * D + tid] > 0) atomicMax(&s_nst[kv], tid + 1);
    }

    auto sub = [](int b) -> float { return (b > 0) ? (512.0f + (float)(1 << (b - 1))) : 512.5f; };
    if (tid < D / 2) {
        const int b0 = s_bits[2 * tid];
        const int b1 = s_bits[2 * tid + 1];
        const int o  = s_off[2 * tid] + 31;
        const __half2 sb = __floats2half2_rn(sub(b0), sub(b1));
        a.kpair[(int64_t)tab * (D / 2) + tid] = make_uint4(
            (uint32_t)((o / 32) * kAttnLdr),
            (uint32_t)((o % 32) | (b0 << 8)),
            (((1u << b0) - 1u) << 1) | (((1u << b1) - 1u) << 17),
            *reinterpret_cast<const uint32_t*>(&sb));
    }
    if (attn) {
        const int b = s_bits[D + tid];
        const int o = s_off[D + tid] + 31;
        const __half2 sb = __floats2half2_rn(sub(b), sub(b));
        a.vfld[(int64_t)tab * D + tid] = make_uint2(
            (uint32_t)((o / 32) * kAttnLdr) | ((uint32_t)(o % 32) << 16) | (((1u << b) - 1u) << 24),
            *reinterpret_cast<const uint32_t*>(&sb));
    }
    __syncthreads();
    if (tid < 2) a.nst[(int64_t)tab * 2 + tid] = s_nst[tid];
}

// ============================================================================
// Kernel 2: kvq_coarse (code-domain MMA for K2V1, NO_VGAIN, no coarse mask)
// Grid: (n_cbpc * n_grp, n_chunk_launch, 8), Block: 128
// ============================================================================

template <int N_BLK, bool ATTN, bool SCORE>
static __global__ void __launch_bounds__(kAttnNThreads) k_kvq_attn_coarse(
    const KvqAttnArgs a, int n0_launch, int n_grp, int c0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int D   = kKvqD;
    constexpr int NT  = N_BLK / 8;
    constexpr int LDT = D + 8;
    constexpr int MI  = D / (16 * kAttnWarps); // 2
    constexpr int nrk = kKvqWordsK + 2; // 10 (leading zero word + 8 words + trailing pad)
    constexpr int nrv = kKvqWordsV + 2; // 6  (leading zero word + 4 words + trailing pad, NO_VGAIN)
    constexpr int ld_st = (nrk + (ATTN ? nrv : 0)) * kAttnLdr;

    const int NA      = a.N;
    const int bx      = (n_grp == 1) ? blockIdx.x : (blockIdx.x / n_grp);
    const int n0      = (n_grp == 1) ? n0_launch : (n0_launch + (blockIdx.x % n_grp) * N_BLK);
    const int t_local = blockIdx.y;
    const int t       = c0 + t_local;
    const int g       = blockIdx.z;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int tab  = t * kKvqG + g;
    const int blk  = t * a.n_cbpc + bx;
    const int blk_local = t_local * a.n_cbpc + bx;
    const int64_t r_base = (int64_t)c0 * kKvqChunkRows;

    const int64_t c1 = min((int64_t)a.n_coarse, (int64_t)(t + 1) * kKvqChunkRows);
    const int64_t r0 = (int64_t)t * kKvqChunkRows + (int64_t)bx * a.rows_blk;
    const int64_t r1 = min(c1, r0 + a.rows_blk);

    extern __shared__ __align__(16) char kvq_coarse_smem[];
    __half*   s_qt  = reinterpret_cast<__half*>(kvq_coarse_smem);                     // [N_BLK][LDT]
    __half*   s_p   = s_qt + N_BLK * LDT;                                             // [N_BLK][kAttnLdp]
    uint4*    s_kp  = reinterpret_cast<uint4*>(s_p + N_BLK * kAttnLdp);               // [64]
    float*    s_red = reinterpret_cast<float*>(s_kp + D / 2);                         // [2][4][N_BLK]
    uint32_t* s_st  = reinterpret_cast<uint32_t*>(s_red + 2 * kAttnWarps * N_BLK);    // [2][ld_st]

    // Zero leading/trailing staging guard words once
    for (int buf = 0; buf < kAttnNBuf; ++buf) {
        uint32_t* sk = s_st + buf * ld_st;
        for (int j = tid; j < kAttnLdr; j += kAttnNThreads) {
            sk[j] = 0u;
            sk[(nrk - 1) * kAttnLdr + j] = 0u;
            if constexpr (ATTN) {
                uint32_t* sv = sk + nrk * kAttnLdr;
                sv[j] = 0u;
                sv[(nrv - 1) * kAttnLdr + j] = 0u;
            }
        }
    }

    auto stage = [&](int64_t tr, int buf) {
        uint32_t* sk = s_st + buf * ld_st;
        const int nr = (int)min((int64_t)kAttnT, r1 - tr);
        {
            // kKvqWordsK = 8 -> 128 / 8 = 16 rows per pass
            const int i = tid & 7;
            const int r_init = tid >> 3;
            const uint32_t* src = a.kc + (int64_t)t * a.kc_chunk_stride
                                + ((int64_t)g * kKvqChunkRows + (tr - (int64_t)t * kKvqChunkRows)) * kKvqWordsK;
            for (int r = r_init; r < nr; r += 16) {
                kvq_a_cp4(sk + (i + 1) * kAttnLdr + r, src + (int64_t)r * kKvqWordsK + i);
            }
        }
        if constexpr (ATTN) {
            // kKvqWordsV = 4 -> 128 / 4 = 32 rows per pass
            uint32_t* sv = sk + nrk * kAttnLdr;
            const int i = tid & 3;
            const int r_init = tid >> 2;
            const uint32_t* src = a.vc + (int64_t)t * a.vc_chunk_stride
                                + ((int64_t)g * kKvqChunkRows + (tr - (int64_t)t * kKvqChunkRows)) * kKvqWordsV;
            for (int r = r_init; r < nr; r += 32) {
                kvq_a_cp4(sv + (i + 1) * kAttnLdr + r, src + (int64_t)r * kKvqWordsV + i);
            }
        }
    };

    uint32_t rpre[2] = { 0u, 0u };
    auto load_res = [&](int64_t tr) {
        const int64_t ra = tr + 16 * w + gid;
        rpre[0] = 0u;
        rpre[1] = 0u;
        if constexpr (ATTN) {
            if (a.res_cap > 0) {
                const uint32_t* rm = a.resmap + (int64_t)g * a.nres_words;
                if (ra < r1)     rpre[0] = (rm[ra >> 5] >> (ra & 31)) & 1u;
                if (ra + 8 < r1) rpre[1] = (rm[(ra + 8) >> 5] >> ((ra + 8) & 31)) & 1u;
            }
        }
    };

    __syncthreads();
    if (r0 < r1) stage(r0, 0);
    load_res(r0);

    for (int e = tid; e < N_BLK * (D / 2); e += kAttnNThreads) {
        const int n = e / (D / 2);
        const int i = e % (D / 2);
        if (n0 + n < NA) {
            const float qs = kvq_a_qscale(a.kmax + (int64_t)tab * 4 * NA + n0 + n, NA);
            const float2 qt = reinterpret_cast<const float2*>(a.qtf)[((int64_t)tab * NA + n0 + n) * (D / 2) + i];
            *reinterpret_cast<__half2*>(s_qt + n * LDT + 2 * i) = __floats2half2_rn(qt.x * qs, qt.y * qs);
        } else {
            *reinterpret_cast<__half2*>(s_qt + n * LDT + 2 * i) = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    if (tid < D / 2) s_kp[tid] = a.kpair[(int64_t)tab * (D / 2) + tid];

    uint2 vma[MI], vmb[MI];
    if constexpr (ATTN) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            vma[mi] = a.vfld[(int64_t)tab * D + 16 * (w + 4 * mi) + gid];
            vmb[mi] = a.vfld[(int64_t)tab * D + 16 * (w + 4 * mi) + gid + 8];
        }
    }

    int   ln[NT][2];
    float kinv[NT][2];
    float kmu[NT][2];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int n = n0 + 8 * j + 2 * t4 + c;
            ln[j][c]   = (n < a.cols) ? (n / kKvqRep) : -1;
            kinv[j][c] = (n < NA) ? (kAttnScale2 / kvq_a_qscale(a.kmax + (int64_t)tab * 4 * NA + n, NA)) : 0.0f;
            kmu[j][c]  = (n < NA) ? (kAttnScale2 * a.kmu[(int64_t)tab * NA + n]) : 0.0f;
        }
    }

    const int nst_k = a.nst[(int64_t)tab * 2 + 0];
    const int nst_v = a.nst[(int64_t)tab * 2 + 1];

    float m_a[NT][2], z_a[NT][2], m_c[NT][2], z_c[NT][2], alpha[NT][2];
    float o[MI][NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            m_a[j][c] = -INFINITY; m_c[j][c] = -INFINITY;
            z_a[j][c] = 0.0f;      z_c[j][c] = 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[mi][j][e] = 0.0f;
    }

    int it = 0;
    for (int64_t tr = r0; tr < r1; tr += kAttnT, ++it) {
        const int buf = it & 1;
        const int nxt = buf ^ 1;
        const uint32_t resa = rpre[0];
        const uint32_t resb = rpre[1];
        kvq_a_cp_wait_all();
        __syncthreads();
        if (tr + kAttnT < r1) stage(tr + kAttnT, nxt);
        load_res(tr + kAttnT);

        const uint32_t* sk = s_st + buf * ld_st;
        const uint32_t* sv = sk + nrk * kAttnLdr;

        float s[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] = 0.0f;

        {
            const uint32_t* rk = sk + 16 * w + gid;
#pragma unroll
            for (int kk2 = 0; kk2 < D / 32; ++kk2) {
                if (32 * kk2 >= nst_k) break;
                uint32_t bq[NT][4];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    kvq_a_ldsm_x4(bq[j], s_qt + (8 * j + (lane & 7)) * LDT + 32 * kk2 + 8 * (lane >> 3));
                }
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
                    const int kk = 2 * kk2 + hk;
                    const uint4 ma = s_kp[8 * kk + t4];
                    const uint4 mb = s_kp[8 * kk + t4 + 4];
                    const uint32_t* pa = rk + ma.x;
                    const uint32_t* pb = rk + mb.x;
                    const uint32_t af[4] = {
                        kvq_a_pair(pa[0], pa[kAttnLdr],     ma), kvq_a_pair(pa[8], pa[kAttnLdr + 8], ma),
                        kvq_a_pair(pb[0], pb[kAttnLdr],     mb), kvq_a_pair(pb[8], pb[kAttnLdr + 8], mb),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) kvq_a_mma(s[j], af, bq[j][2 * hk], bq[j][2 * hk + 1]);
                }
            }
        }

        const int     la = 16 * w + gid;
        const int64_t ra = tr + la;
        const bool    va = (ra < r1);
        const bool    vb = (ra + 8 < r1);

        float sc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int l = ln[j][e & 1];
                float x = -INFINITY;
                if ((e < 2 ? va : vb) && l >= 0) {
                    x = s[j][e] * kinv[j][e & 1] + kmu[j][e & 1];
                }
                sc[j][e] = x;
                s[j][e]  = (e < 2 ? resa : resb) ? -INFINITY : x;
            }
        }

        if constexpr (SCORE) kvq_a_tile_max<NT>(sc, s_red + kAttnWarps * N_BLK, w, lane);
        if constexpr (ATTN)  kvq_a_tile_max<NT>(s,  s_red, w, lane);
        __syncthreads();

        if constexpr (SCORE) {
            kvq_a_tile_update<NT>(sc, m_c, z_c, alpha, s_red + kAttnWarps * N_BLK, lane);
            if (a.scp) {
                const int tile = blk_local * a.n_tiles_blk + it;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int n = n0 + 8 * j + 2 * t4 + (e & 1);
                        if ((e < 2 ? va : vb) && ln[j][e & 1] >= 0) {
                            a.scp[((int64_t)g * a.scp_rows + (ra - r_base) + (e < 2 ? 0 : 8)) * NA + n] = __float2half_rn(sc[j][e]);
                        }
                        if (e < 2 && w == 0 && gid == 0 && ln[j][e] >= 0) {
                            a.scm[((int64_t)g * a.scm_cblk * a.n_tiles_blk + tile) * a.cols + n] = m_c[j][e];
                        }
                    }
                }
            }
        }

        if constexpr (ATTN) {
            const bool rescale = kvq_a_tile_update<NT>(s, m_a, z_a, alpha, s_red, lane);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int n = 8 * j + 2 * t4 + (e & 1);
                    const bool ok = (e < 2 ? va : vb);
                    s_p[n * kAttnLdp + la + (e < 2 ? 0 : 8)] = __float2half_rn(ok ? s[j][e] : 0.0f);
                }
            }
            if (rescale) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (int j = 0; j < NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) o[mi][j][e] *= alpha[j][e & 1];
            }
            __syncthreads();

            uint32_t bp[NT][4][2];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    uint32_t r4[4];
                    kvq_a_ldsm_x4(r4, s_p + (8 * j + (lane & 7)) * kAttnLdp + 32 * ks2 + 8 * (lane >> 3));
                    bp[j][2 * ks2 + 0][0] = r4[0];
                    bp[j][2 * ks2 + 0][1] = r4[1];
                    bp[j][2 * ks2 + 1][0] = r4[2];
                    bp[j][2 * ks2 + 1][1] = r4[3];
                }
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int mt = w + 4 * mi;
                if (16 * mt >= nst_v) continue;
                const uint32_t* pa = sv + (vma[mi].x & 0xFFFFu) + 2 * t4;
                const uint32_t* pb = sv + (vmb[mi].x & 0xFFFFu) + 2 * t4;
                const uint32_t sha = vma[mi].x >> 16;
                const uint32_t shb = vmb[mi].x >> 16;
                const uint32_t mka = (vma[mi].x >> 24) * 0x20002u;
                const uint32_t mkb = (vmb[mi].x >> 24) * 0x20002u;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int r = 16 * ks;
                    const uint32_t af[4] = {
                        kvq_a_rows(*reinterpret_cast<const uint2*>(pa + r),     *reinterpret_cast<const uint2*>(pa + r + kAttnLdr),     sha, mka, vma[mi].y),
                        kvq_a_rows(*reinterpret_cast<const uint2*>(pb + r),     *reinterpret_cast<const uint2*>(pb + r + kAttnLdr),     shb, mkb, vmb[mi].y),
                        kvq_a_rows(*reinterpret_cast<const uint2*>(pa + r + 8), *reinterpret_cast<const uint2*>(pa + r + 8 + kAttnLdr), sha, mka, vma[mi].y),
                        kvq_a_rows(*reinterpret_cast<const uint2*>(pb + r + 8), *reinterpret_cast<const uint2*>(pb + r + 8 + kAttnLdr), shb, mkb, vmb[mi].y),
                    };
#pragma unroll
                    for (int j = 0; j < NT; ++j) kvq_a_mma(o[mi][j], af, bp[j][ks][0], bp[j][ks][1]);
                }
            }
        }
    }
    kvq_a_cp_wait_all();

    if constexpr (SCORE) {
        if (a.pmc) {
            kvq_a_write_mz<NT>(m_c, z_c, s_red,
                a.pmc + ((int64_t)g * a.n_cblk + blk) * NA + n0,
                a.pzc + ((int64_t)g * a.n_cblk + blk) * NA + n0, w, lane);
        }
    }
    if constexpr (ATTN) {
        const int64_t ip = (int64_t)g * a.n_part + blk;
        kvq_a_write_mz<NT>(m_a, z_a, s_red, a.pm + ip * NA + n0, a.pz + ip * NA + n0, w, lane);
        float* po = a.po + (ip * NA + n0) * D;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int n  = 8 * j + 2 * t4 + (e & 1);
                    const int cc = 16 * (w + 4 * mi) + gid + (e < 2 ? 0 : 8);
                    if (n0 + n < NA) po[n * D + cc] = o[mi][j][e];
                }
            }
        }
    }
#else
    (void)a; (void)n0_launch; (void)n_grp; (void)c0;
#endif
}

// ============================================================================
// Kernel 3: k_kvq_precise_res (exact Strata FP8 resident slots -> partials in log2 units)
// Grid: (n_rblk, 8, M), Block: 256 (16 sub-warps x 16 lanes, vectorized uint2 FP8 loads, 16 iters/block)
// ============================================================================

static __device__ __forceinline__ float kvq_subwarp16_sum(float x, uint32_t smask) {
    x += __shfl_xor_sync(smask, x, 8);
    x += __shfl_xor_sync(smask, x, 4);
    x += __shfl_xor_sync(smask, x, 2);
    x += __shfl_xor_sync(smask, x, 1);
    return x;
}

static __global__ void __launch_bounds__(256) k_kvq_precise_res(const KvqAttnArgs a) {
    const int rblk = blockIdx.x;
    const int g    = blockIdx.y;
    const int l    = blockIdx.z; // token index 0..M-1
    if (rblk >= a.n_rblk || g >= kKvqG || l >= a.M) return;

    const int tid   = threadIdx.x;
    const int sub   = tid >> 4;  // 0..15 (16 sub-warps per block)
    const int slane = tid & 15;  // 0..15 (8 dims per lane -> 128 dims total)
    const uint32_t smask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const int h0    = g * kKvqRep;

    float4 q0a, q0b, q1a, q1b, q2a, q2b;
    {
        const float* qb0 = a.q + ((size_t)l * kKvqHeads + h0 + 0) * kKvqD + slane * 8;
        const float* qb1 = a.q + ((size_t)l * kKvqHeads + h0 + 1) * kKvqD + slane * 8;
        const float* qb2 = a.q + ((size_t)l * kKvqHeads + h0 + 2) * kKvqD + slane * 8;
        q0a = *reinterpret_cast<const float4*>(qb0);     q0b = *reinterpret_cast<const float4*>(qb0 + 4);
        q1a = *reinterpret_cast<const float4*>(qb1);     q1b = *reinterpret_cast<const float4*>(qb1 + 4);
        q2a = *reinterpret_cast<const float4*>(qb2);     q2b = *reinterpret_cast<const float4*>(qb2 + 4);
    }

    float mw[3] = { -INFINITY, -INFINITY, -INFINITY };
    float zw[3] = { 0.0f, 0.0f, 0.0f };
    float oa[3][8] = {};

    const int sl_beg = rblk * kAttnResRows;
    const int sl_end = min(a.res_cap, sl_beg + kAttnResRows);
    const int32_t* rg = a.ridx + (int64_t)g * a.res_cap;
    const uint8_t* rk = a.res_k + (int64_t)g * a.res_cap * kKvqD;
    const uint8_t* rv = a.res_v + (int64_t)g * a.res_cap * kKvqD;
    const float*  rks = a.res_ks + (int64_t)g * a.res_cap;
    const float*  rvs = a.res_vs + (int64_t)g * a.res_cap;

    for (int sl = sl_beg + sub; sl < sl_end; sl += 16) {
        const int32_t idx = rg[sl];
        if (idx < 0 || idx >= a.n_coarse) continue;

        const float sk = rks[sl];
        const float sv = rvs[sl];
        const uint2 k8 = *reinterpret_cast<const uint2*>(rk + (size_t)sl * kKvqD + slane * 8);
        const uint2 v8 = *reinterpret_cast<const uint2*>(rv + (size_t)sl * kKvqD + slane * 8);

        const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k8.x & 0xFFFFu));
        const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k8.x >> 16));
        const float2 kf2 = e4m3x2_to_f32x2((uint16_t)(k8.y & 0xFFFFu));
        const float2 kf3 = e4m3x2_to_f32x2((uint16_t)(k8.y >> 16));
        const float k0 = kf0.x * sk, k1 = kf0.y * sk, k2 = kf1.x * sk, k3 = kf1.y * sk;
        const float k4 = kf2.x * sk, k5 = kf2.y * sk, k6 = kf3.x * sk, k7 = kf3.y * sk;

        const float d0 = kvq_subwarp16_sum(
            q0a.x * k0 + q0a.y * k1 + q0a.z * k2 + q0a.w * k3 +
            q0b.x * k4 + q0b.y * k5 + q0b.z * k6 + q0b.w * k7, smask) * kAttnScale2;
        const float d1 = kvq_subwarp16_sum(
            q1a.x * k0 + q1a.y * k1 + q1a.z * k2 + q1a.w * k3 +
            q1b.x * k4 + q1b.y * k5 + q1b.z * k6 + q1b.w * k7, smask) * kAttnScale2;
        const float d2 = kvq_subwarp16_sum(
            q2a.x * k0 + q2a.y * k1 + q2a.z * k2 + q2a.w * k3 +
            q2b.x * k4 + q2b.y * k5 + q2b.z * k6 + q2b.w * k7, smask) * kAttnScale2;

        const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v8.x & 0xFFFFu));
        const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v8.x >> 16));
        const float2 vf2 = e4m3x2_to_f32x2((uint16_t)(v8.y & 0xFFFFu));
        const float2 vf3 = e4m3x2_to_f32x2((uint16_t)(v8.y >> 16));
        const float v0 = vf0.x * sv, v1 = vf0.y * sv, v2 = vf1.x * sv, v3 = vf1.y * sv;
        const float v4 = vf2.x * sv, v5 = vf2.y * sv, v6 = vf3.x * sv, v7 = vf3.y * sv;

        const float sc[3] = { d0, d1, d2 };
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = (zw[r] > 0.0f) ? exp2f(mw[r] - mn) : 0.0f;
            const float p  = exp2f(sc[r] - mn);
            zw[r] = zw[r] * al + p;
            oa[r][0] = fmaf(p, v0, oa[r][0] * al);
            oa[r][1] = fmaf(p, v1, oa[r][1] * al);
            oa[r][2] = fmaf(p, v2, oa[r][2] * al);
            oa[r][3] = fmaf(p, v3, oa[r][3] * al);
            oa[r][4] = fmaf(p, v4, oa[r][4] * al);
            oa[r][5] = fmaf(p, v5, oa[r][5] * al);
            oa[r][6] = fmaf(p, v6, oa[r][6] * al);
            oa[r][7] = fmaf(p, v7, oa[r][7] * al);
            mw[r] = mn;
        }
    }

    __shared__ float sm_m[16], sm_z[16], sm_o[16][kKvqD];
    const int64_t ip = (int64_t)g * a.n_part + (a.n_cblk + rblk);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (slane == 0) { sm_m[sub] = mw[r]; sm_z[sub] = zw[r]; }
        *reinterpret_cast<float4*>(&sm_o[sub][slane * 8 + 0]) = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
        *reinterpret_cast<float4*>(&sm_o[sub][slane * 8 + 4]) = make_float4(oa[r][4], oa[r][5], oa[r][6], oa[r][7]);
        __syncthreads();
        if (tid < kKvqD) {
            const int n = l * kKvqRep + r;
            float mg = -INFINITY;
#pragma unroll
            for (int sw = 0; sw < 16; ++sw) if (sm_z[sw] > 0.0f) mg = fmaxf(mg, sm_m[sw]);
            float zt = 0.0f;
            float ot = 0.0f;
            if (mg > -INFINITY) {
#pragma unroll
                for (int sw = 0; sw < 16; ++sw) {
                    if (sm_z[sw] > 0.0f) {
                        const float w = exp2f(sm_m[sw] - mg);
                        zt += sm_z[sw] * w;
                        ot = fmaf(sm_o[sw][tid], w, ot);
                    }
                }
            }
            if (tid == 0) {
                a.pm[ip * a.N + n] = mg;
                a.pz[ip * a.N + n] = zt;
            }
            if (mg > -INFINITY) {
                a.po[(ip * a.N + n) * kKvqD + tid] = ot;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 4: kvq_merge, kvq_combine, kvq_final
// ============================================================================

// Grid: (n_chunk * 8, N), Block: 128
static __global__ void __launch_bounds__(kKvqD) k_kvq_attn_merge(const KvqAttnArgs a) {
    constexpr int D = kKvqD;
    const int tab = blockIdx.x;
    const int t   = tab / kKvqG;
    const int g   = tab % kKvqG;
    const int n   = blockIdx.y;
    const int c   = threadIdx.x;

    const float* auxv = a.taux + ((int64_t)t * 16 + 2 * g + 1) * (3 * D);
    const int64_t ip0 = (int64_t)g * a.n_part + (int64_t)t * a.n_cbpc;
    const int64_t ic  = (int64_t)g * a.n_chunk + t;

    float mx = -INFINITY;
    for (int b = 0; b < a.n_cbpc; ++b) mx = fmaxf(mx, a.pm[(ip0 + b) * a.N + n]);
    float oc = 0.0f, zs = 0.0f;
    for (int b = 0; b < a.n_cbpc && mx > -INFINITY; ++b) {
        const float wb = kvq_a_exp2(a.pm[(ip0 + b) * a.N + n] - mx);
        oc += wb * a.po[((ip0 + b) * a.N + n) * D + c];
        zs += wb * a.pz[(ip0 + b) * a.N + n];
    }
    a.cy[(ic * a.N + n) * D + c] = (auxv[2 * D + c] > 0.0f) ? (oc * auxv[c]) : 0.0f;
    if (c == 0) {
        a.cm[ic * a.N + n] = mx;
        a.cz[ic * a.N + n] = zs;
    }
}

// Grid: (n_chunk * 8, 4), Block: 128
static __global__ void __launch_bounds__(kKvqD) k_kvq_attn_combine(const KvqAttnArgs a) {
    constexpr int D = kKvqD;
    const int tab   = blockIdx.x;
    const int t     = tab / kKvqG;
    const int g     = tab % kKvqG;
    const int slice = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int w     = tid >> 5;

    __shared__ float s_y[8][D];
    __shared__ float s_out[4][8][32];

    const int8_t* invv = a.tinv + ((int64_t)t * 16 + 2 * g + 1) * (D * D);
    const float*  auxv = a.taux + ((int64_t)t * 16 + 2 * g + 1) * (3 * D);
    const int64_t ic   = (int64_t)g * a.n_chunk + t;
    const int i = 32 * slice + lane;

    float x[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) x[k] = (float)invv[(w * 32 + k) * D + i];

    for (int n0 = 0; n0 < a.N; n0 += 8) {
        for (int e = tid; e < 8 * D; e += D) s_y[e / D][e % D] = a.cy[(ic * a.N + n0) * D + e];
        __syncthreads();

        float acc[8] = {};
#pragma unroll
        for (int k = 0; k < 32; ++k) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += s_y[j][w * 32 + k] * x[k];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) s_out[w][j][lane] = acc[j];
        __syncthreads();

        for (int j = w; j < 8; j += 4) {
            const int n = n0 + j;
            float o = s_out[0][j][lane] + s_out[1][j][lane] + s_out[2][j][lane] + s_out[3][j][lane];
            a.co[(ic * a.N + n) * D + i] = o + a.cz[ic * a.N + n] * auxv[D + i];
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ float kvq_a_block_max(float x, float* s_r) {
    x = warp_max(x);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s_r[threadIdx.x >> 5] = x;
    __syncthreads();
    return fmaxf(fmaxf(s_r[0], s_r[1]), fmaxf(s_r[2], s_r[3]));
}

static __device__ __forceinline__ float kvq_a_block_sum(float x, float* s_r) {
    x = warp_sum(x);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s_r[threadIdx.x >> 5] = x;
    __syncthreads();
    return (s_r[0] + s_r[1]) + (s_r[2] + s_r[3]);
}

// Grid: (cols, 8), Block: 128
template <bool ATTN, bool SCORE>
static __global__ void __launch_bounds__(kKvqD) k_kvq_attn_final(const KvqAttnArgs a) {
    constexpr int D = kKvqD;
    const int n   = blockIdx.x;
    const int g   = blockIdx.y;
    const int tid = threadIdx.x;
    if (n >= a.cols || g >= kKvqG) return;

    __shared__ float s_r[4];
    const int64_t ip0 = (int64_t)g * a.n_part;
    const int64_t ic0 = (int64_t)g * a.n_chunk;

    if constexpr (ATTN) {
        const int n_p = a.n_part - a.n_cblk;
        const int n_s = a.n_chunk + n_p;
        auto src_m = [&](int s) -> float {
            return (s < a.n_chunk) ? a.cm[(ic0 + s) * a.N + n] : a.pm[(ip0 + a.n_cblk + s - a.n_chunk) * a.N + n];
        };
        auto src_z = [&](int s) -> float {
            return (s < a.n_chunk) ? a.cz[(ic0 + s) * a.N + n] : a.pz[(ip0 + a.n_cblk + s - a.n_chunk) * a.N + n];
        };

        float mx = -INFINITY;
        for (int s = tid; s < n_s; s += D) mx = fmaxf(mx, src_m(s));
        mx = kvq_a_block_max(mx, s_r);

        float zs = 0.0f;
        for (int s = tid; s < n_s && mx > -INFINITY; s += D) zs += kvq_a_exp2(src_m(s) - mx) * src_z(s);
        zs = kvq_a_block_sum(zs, s_r);

        float acc = 0.0f;
        if (mx > -INFINITY) {
            for (int t = 0; t < a.n_chunk; ++t) {
                const float mt = a.cm[(ic0 + t) * a.N + n];
                if (mt > -INFINITY) acc += kvq_a_exp2(mt - mx) * a.co[((ic0 + t) * a.N + n) * D + tid];
            }
            for (int p = a.n_cblk; p < a.n_part; ++p) {
                const float mp = a.pm[(ip0 + p) * a.N + n];
                if (mp > -INFINITY) acc += kvq_a_exp2(mp - mx) * a.po[((ip0 + p) * a.N + n) * D + tid];
            }
        }
        const int h = g * kKvqRep + (n % kKvqRep);
        const int l = n / kKvqRep;
        a.dst_o[((size_t)l * kKvqHeads + h) * D + tid] = (zs > 0.0f) ? (acc / zs) : 0.0f;
        if (a.dst_l && tid == 0) {
            a.dst_l[(size_t)l * kKvqHeads + h] = (mx > -INFINITY && zs > 0.0f) ? (mx / kAttnLog2E + logf(zs)) : -INFINITY;
        }
    }

    if constexpr (SCORE) {
        float mx = -INFINITY;
        for (int s = tid; s < a.n_cblk; s += D) mx = fmaxf(mx, a.pmc[((int64_t)g * a.n_cblk + s) * a.N + n]);
        mx = kvq_a_block_max(mx, s_r);
        float zs = 0.0f;
        for (int s = tid; s < a.n_cblk && mx > -INFINITY; s += D) {
            zs += kvq_a_exp2(a.pmc[((int64_t)g * a.n_cblk + s) * a.N + n] - mx)
                * a.pzc[((int64_t)g * a.n_cblk + s) * a.N + n];
        }
        zs = kvq_a_block_sum(zs, s_r);
        if (tid == 0) {
            a.scs[(g * 2 + 0) * a.N + n] = mx;
            a.scs[(g * 2 + 1) * a.N + n] = zs;
        }
        // Zero per-head 2048-bin coarse histogram + meta in block n==0 (zero extra kernel launch!)
        if (n == 0 && a.topk_hist) {
            uint32_t* hg = a.topk_hist + (int64_t)g * kTopkBins;
            for (int b = tid; b < kTopkBins; b += D) hg[b] = 0u;
            if (tid < 4) a.topk_meta[(int64_t)g * 4 + tid] = 0u;
        }
    }
}

// ============================================================================
// Kernel 5: Striped Score Aggregation + Fused 11-Bit Histogram + Multi-Block Parallel Top-K
// ============================================================================

static __device__ __forceinline__ uint32_t kvq_score_key(float v) {
    if (!(v >= 0.0f)) return 0u; // -INF / NaN -> 0 (lowest key)
    return __float_as_uint(v) + 1u;
}

// Grid: (ceil(n_rows_st / 1024), 8), Block: 256
// Computes per-row score = max_l sum_r normalized_weight AND fuses the 11-bit coarse histogram!
static __global__ void __launch_bounds__(256) k_kvq_score_stripe_max(
    const KvqAttnArgs a, int c0, int n_rows_st, bool mask_sinks) {
    const int g   = blockIdx.y;
    const int tid = threadIdx.x;
    if (g >= kKvqG) return;

    __shared__ uint32_t s_hist[kTopkBins];
#pragma unroll
    for (int b = tid; b < kTopkBins; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int64_t blk_base = (int64_t)blockIdx.x * 1024;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int64_t j_local = blk_base + (int64_t)u * 256 + tid;
        if (j_local >= n_rows_st) break;

        const int64_t j = (int64_t)c0 * kKvqChunkRows + j_local;
        if (j >= a.n_coarse) break;

        if (mask_sinks && j < a.n_sink) {
            a.scores[(int64_t)g * a.n_coarse + j] = -INFINITY;
            continue;
        }

        const int t_local = (int)(j_local / kKvqChunkRows);
        const int jj      = (int)(j_local - (int64_t)t_local * kKvqChunkRows);
        const int b       = jj / a.rows_blk;
        const int tile    = (t_local * a.n_cbpc + b) * a.n_tiles_blk + (jj - b * a.rows_blk) / kAttnT;

        const __half* p  = a.scp + ((int64_t)g * a.scp_rows + j_local) * a.N;
        const float*  mt = a.scm + ((int64_t)g * a.scm_cblk * a.n_tiles_blk + tile) * a.cols;

        float best = 0.0f;
        for (int l = 0; l < a.M; ++l) {
            float s = 0.0f;
#pragma unroll
            for (int r = 0; r < kKvqRep; ++r) {
                const int n = l * kKvqRep + r;
                const float mx = a.scs[(g * 2 + 0) * a.N + n];
                const float zs = a.scs[(g * 2 + 1) * a.N + n];
                if (zs > 0.0f) {
                    s += __half2float(p[n]) * kvq_a_exp2(mt[n] - mx) / zs;
                }
            }
            best = fmaxf(best, s);
        }
        a.scores[(int64_t)g * a.n_coarse + j] = best;
        const uint32_t key = kvq_score_key(best);
        if (key > 0u) atomicAdd(&s_hist[key >> 20], 1u);
    }

    __syncthreads();
    uint32_t* gh = a.topk_hist + (int64_t)g * kTopkBins;
    for (int b = tid; b < kTopkBins; b += 256) {
        const uint32_t c = s_hist[b];
        if (c > 0u) atomicAdd(&gh[b], c);
    }
}

// Step 2: Find exact 11-bit threshold bucket per KV head (Grid: 8, Block: 256)
static __global__ void __launch_bounds__(256) k_kvq_topk_find_thresh(const KvqAttnArgs a, int K) {
    const int g   = blockIdx.x;
    const int tid = threadIdx.x;
    if (g >= kKvqG) return;

    const uint32_t* gh = a.topk_hist + (int64_t)g * kTopkBins;
    __shared__ uint32_t csum[256];

    // Each thread sums 8 bins (highest bin first: chunk 0 = bins 2047..2040, chunk 255 = bins 7..0)
    const int b_hi = (255 - tid) * 8 + 7;
    uint32_t s = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += gh[b_hi - k];
    csum[tid] = s;
    __syncthreads();

    if (tid == 0) {
        const uint32_t target = (uint32_t)min(K, a.n_coarse);
        uint32_t acc = 0u;
        uint32_t thresh = 0u;
        uint32_t rem = target;
        bool found = false;
        for (int ch = 0; ch < 256; ++ch) {
            const uint32_t cc = csum[ch];
            if (acc + cc >= target) {
                const int hi = (255 - ch) * 8 + 7;
                for (int k = 0; k < 8; ++k) {
                    const int bin = hi - k;
                    const uint32_t bc = gh[bin];
                    if (acc + bc >= target) {
                        thresh = (uint32_t)bin;
                        rem = target - acc;
                        found = true;
                        break;
                    }
                    acc += bc;
                }
                break;
            }
            acc += cc;
        }
        if (!found) {
            thresh = 0u;
            rem = (target > acc) ? (target - acc) : 0u;
        }
        uint32_t* meta = a.topk_meta + (int64_t)g * 4;
        meta[0] = thresh;
        meta[1] = rem;
        meta[2] = 0u; // out_cnt
        meta[3] = 0u; // cand_cnt
    }
}

// Step 3: Multi-block single-pass gather of > thresh_b11 + candidate collection of == thresh_b11
// Grid: (32, 8), Block: 256
static __global__ void __launch_bounds__(256) k_kvq_topk_gather(
    const KvqAttnArgs a, int32_t* __restrict__ out_ids, int K) {
    const int g = blockIdx.y;
    if (g >= kKvqG) return;

    const float* sg = a.scores + (int64_t)g * a.n_coarse;
    int32_t* dst    = out_ids + (int64_t)g * K;
    uint32_t* meta  = a.topk_meta + (int64_t)g * 4;
    uint32_t* ckey  = a.topk_cand_key + (int64_t)g * kTopkMaxCand;
    int32_t*  cidx  = a.topk_cand_idx + (int64_t)g * kTopkMaxCand;

    const uint32_t tb = meta[0];
    const int stride  = (int)gridDim.x * 256;
    const int start   = (int)blockIdx.x * 256 + threadIdx.x;

    for (int i = start; i < a.n_coarse; i += stride) {
        const uint32_t key = kvq_score_key(sg[i]);
        if (key == 0u) continue;
        const uint32_t b = key >> 20;
        if (b > tb) {
            const uint32_t pos = atomicAdd(&meta[2], 1u);
            if ((int)pos < K) dst[pos] = i;
        } else if (b == tb) {
            const uint32_t cpos = atomicAdd(&meta[3], 1u);
            if (cpos < (uint32_t)kTopkMaxCand) {
                ckey[cpos] = key;
                cidx[cpos] = i;
            }
        }
    }
}

// Step 4: Exact tie-breaking on the small threshold-bucket candidate list (Grid: 8, Block: 256)
static __global__ void __launch_bounds__(256) k_kvq_topk_finish(
    const KvqAttnArgs a, int32_t* __restrict__ out_ids, int K) {
    const int g   = blockIdx.x;
    const int tid = threadIdx.x;
    if (g >= kKvqG) return;

    const float* sg    = a.scores + (int64_t)g * a.n_coarse;
    int32_t* dst       = out_ids + (int64_t)g * K;
    const uint32_t* meta = a.topk_meta + (int64_t)g * 4;
    const uint32_t* ckey = a.topk_cand_key + (int64_t)g * kTopkMaxCand;
    const int32_t*  cidx = a.topk_cand_idx + (int64_t)g * kTopkMaxCand;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix_val;
    __shared__ uint32_t rem_k;
    __shared__ uint32_t out_cnt;

    const uint32_t tb       = meta[0];
    const uint32_t init_out = meta[2];
    const uint32_t cand_cnt = meta[3];

    if (tid == 0) {
        out_cnt    = min(init_out, (uint32_t)K);
        prefix_val = tb << 20;
        rem_k      = ((int)out_cnt < K) ? ((uint32_t)K - out_cnt) : 0u;
    }
    __syncthreads();

    if (rem_k > 0u && cand_cnt > 0u) {
        if (cand_cnt <= (uint32_t)kTopkMaxCand && cand_cnt <= rem_k) {
            // All candidates fit directly
            for (uint32_t i = tid; i < cand_cnt; i += 256) {
                const uint32_t pos = atomicAdd(&out_cnt, 1u);
                if ((int)pos < K) dst[pos] = cidx[i];
            }
        } else if (cand_cnt <= (uint32_t)kTopkMaxCand) {
            // 3 passes on lower 20 bits: [19..12] (8b), [11..4] (8b), [3..0] (4b)
            static constexpr int kShifts[3] = { 12, 4, 0 };
            static constexpr uint32_t kMasks[3] = { 0xFFu, 0xFFu, 0x0Fu };
            uint32_t pfx_mask = 0xFFF00000u;
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = kShifts[pass];
                const uint32_t bm = kMasks[pass];
                const int nbins = (int)bm + 1;
                hist[tid] = 0u;
                __syncthreads();

                const uint32_t pfx = prefix_val;
                for (uint32_t i = tid; i < cand_cnt; i += 256) {
                    const uint32_t key = ckey[i];
                    if ((key & pfx_mask) == pfx) {
                        atomicAdd(&hist[(key >> sh) & bm], 1u);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (int b = nbins - 1; b >= 0; --b) {
                        const uint32_t c = hist[b];
                        if (acc + c >= rem_k) {
                            chosen = (uint32_t)b;
                            rem_k -= acc;
                            break;
                        }
                        acc += c;
                    }
                    prefix_val = pfx | (chosen << sh);
                }
                __syncthreads();
                pfx_mask |= (bm << sh);
            }

            const uint32_t thresh = prefix_val;
            for (uint32_t i = tid; i < cand_cnt; i += 256) {
                if (ckey[i] > thresh) {
                    const uint32_t pos = atomicAdd(&out_cnt, 1u);
                    if ((int)pos < K) dst[pos] = cidx[i];
                }
            }
            __syncthreads();
            if (thresh > 0u) {
                for (uint32_t i = tid; i < cand_cnt; i += 256) {
                    if ((int)out_cnt >= K) break;
                    if (ckey[i] == thresh) {
                        const uint32_t pos = atomicAdd(&out_cnt, 1u);
                        if ((int)pos < K) dst[pos] = cidx[i];
                    }
                }
            }
        } else {
            // Rare fallback when >kTopkMaxCand elements share the exact same 11-bit bin
            static constexpr int kShifts[3] = { 12, 4, 0 };
            static constexpr uint32_t kMasks[3] = { 0xFFu, 0xFFu, 0x0Fu };
            uint32_t pfx_mask = 0xFFF00000u;
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = kShifts[pass];
                const uint32_t bm = kMasks[pass];
                const int nbins = (int)bm + 1;
                hist[tid] = 0u;
                __syncthreads();

                const uint32_t pfx = prefix_val;
                for (int i = tid; i < a.n_coarse; i += 256) {
                    const uint32_t key = kvq_score_key(sg[i]);
                    if (key > 0u && (key & pfx_mask) == pfx) {
                        atomicAdd(&hist[(key >> sh) & bm], 1u);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (int b = nbins - 1; b >= 0; --b) {
                        const uint32_t c = hist[b];
                        if (acc + c >= rem_k) {
                            chosen = (uint32_t)b;
                            rem_k -= acc;
                            break;
                        }
                        acc += c;
                    }
                    prefix_val = pfx | (chosen << sh);
                }
                __syncthreads();
                pfx_mask |= (bm << sh);
            }

            const uint32_t thresh = prefix_val;
            for (int i = tid; i < a.n_coarse; i += 256) {
                const uint32_t key = kvq_score_key(sg[i]);
                if (key > thresh && (key >> 20) == tb) {
                    const uint32_t pos = atomicAdd(&out_cnt, 1u);
                    if ((int)pos < K) dst[pos] = i;
                }
            }
            __syncthreads();
            if (thresh > 0u) {
                for (int i = tid; i < a.n_coarse; i += 256) {
                    if ((int)out_cnt >= K) break;
                    const uint32_t key = kvq_score_key(sg[i]);
                    if (key == thresh) {
                        const uint32_t pos = atomicAdd(&out_cnt, 1u);
                        if ((int)pos < K) dst[pos] = i;
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int i = (int)out_cnt + tid; i < K; i += 256) dst[i] = -1;
}

// ============================================================================
// Host Launch Helpers + Workspace Sizing
// ============================================================================

inline int kvq_rows_per_block(int n_coarse, int n_sm = 128) noexcept {
    const int n_chunk = (n_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
    const int max_cblk = std::max(256, n_chunk * (kKvqChunkRows / 1024));
    int rows = 1024;
    while (rows > 256 && (int64_t)n_coarse * kKvqG / rows < 2 * n_sm
           && n_chunk * (kKvqChunkRows / (rows / 2)) <= max_cblk) {
        rows /= 2;
    }
    return rows;
}

inline int kvq_pad_N(int cols) noexcept {
    if (cols <= 24) return (cols + 7) & ~7;
    return ((cols + 23) / 24) * 24;
}

template <int N_BLK, bool ATTN, bool SCORE>
inline size_t kvq_coarse_smem_bytes() noexcept {
    constexpr int nrk = kKvqWordsK + 2;
    constexpr int nrv = kKvqWordsV + 2;
    constexpr int ld_st = (nrk + (ATTN ? nrv : 0)) * kAttnLdr;
    return (size_t)N_BLK * (kKvqD + 8) * sizeof(__half)
         + (size_t)N_BLK * kAttnLdp * sizeof(__half)
         + (size_t)(kKvqD / 2) * sizeof(uint4)
         + (size_t)2 * kAttnWarps * N_BLK * sizeof(float)
         + (size_t)kAttnNBuf * ld_st * sizeof(uint32_t);
}

template <int N_BLK, bool ATTN, bool SCORE>
inline void kvq_launch_coarse_1(const KvqAttnArgs& a, int n0, int n_grp, int c0, int n_chunk_launch, cudaStream_t st) {
    const size_t smem = kvq_coarse_smem_bytes<N_BLK, ATTN, SCORE>();
    if (smem > 48u * 1024u) {
        static bool set_done = false;
        if (!set_done) {
            cudaFuncSetAttribute(k_kvq_attn_coarse<N_BLK, ATTN, SCORE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            set_done = true;
        }
    }
    const dim3 grid(a.n_cbpc * n_grp, n_chunk_launch, kKvqG);
    k_kvq_attn_coarse<N_BLK, ATTN, SCORE><<<grid, kAttnNThreads, smem, st>>>(a, n0, n_grp, c0);
}

template <bool ATTN, bool SCORE>
inline void kvq_launch_coarse_dispatch(const KvqAttnArgs& a, int c0, int n_chunk_launch, cudaStream_t st) {
    if (a.N <= 8) {
        kvq_launch_coarse_1<8, ATTN, SCORE>(a, 0, 1, c0, n_chunk_launch, st);
    } else if (a.N <= 16) {
        kvq_launch_coarse_1<16, ATTN, SCORE>(a, 0, 1, c0, n_chunk_launch, st);
    } else if (a.N <= 24) {
        kvq_launch_coarse_1<24, ATTN, SCORE>(a, 0, 1, c0, n_chunk_launch, st);
    } else {
        // Groups of 24 columns (handles M up to 32 -> N up to 96 cleanly)
        const int n_grp = (a.N + 23) / 24;
        kvq_launch_coarse_1<24, ATTN, SCORE>(a, 0, n_grp, c0, n_chunk_launch, st);
    }
}

struct KvqAttnScratchLayout {
    static constexpr size_t al(size_t x) noexcept { return (x + 255ull) & ~255ull; }

    // Scratch bytes needed for n_coarse <= max_coarse, M <= max_m, res_cap <= max_rcap
    static size_t required_bytes(int max_coarse, int max_m, int max_rcap, int stripe_chunks = 4) noexcept {
        const int max_chunk = std::max(1, (max_coarse + kKvqChunkRows - 1) / kKvqChunkRows);
        const int max_N     = kvq_pad_N(max_m * kKvqRep);
        const int max_cblk  = std::max(256, max_chunk * (kKvqChunkRows / 1024));
        const int max_rblk  = (max_rcap + kAttnResRows - 1) / kAttnResRows;
        const int max_part  = max_cblk + max_rblk;
        const int nres_w    = (max_coarse + 31) / 32;
        const int scp_rows  = std::min(max_coarse, stripe_chunks * kKvqChunkRows);
        const int scm_cblk  = std::min(max_cblk, stripe_chunks * (kKvqChunkRows / 256));
        const int max_t_blk = 1024 / kAttnT; // 16

        size_t off = 0;
        off += al((size_t)max_chunk * kKvqG * max_N * kKvqD * sizeof(float));          // qtf
        off += al((size_t)max_chunk * kKvqG * 4 * max_N * sizeof(float));              // kmax
        off += al((size_t)max_chunk * kKvqG * max_N * sizeof(float));                  // kmu
        off += al((size_t)max_chunk * kKvqG * (kKvqD / 2) * sizeof(uint4));            // kpair
        off += al((size_t)max_chunk * kKvqG * kKvqD * sizeof(uint2));                  // vfld
        off += al((size_t)max_chunk * kKvqG * 2 * sizeof(int));                        // nst
        off += al((size_t)kKvqG * nres_w * sizeof(uint32_t));                          // resmap
        // Attention path (po/pm/pz/cy/co/cm/cz) aliases with score path (pmc/pzc/scp/scm/scs/scores)
        size_t attn_b = 0;
        attn_b += al((size_t)kKvqG * max_part * max_N * kKvqD * sizeof(float));        // po
        attn_b += al((size_t)kKvqG * max_part * max_N * sizeof(float));                // pm
        attn_b += al((size_t)kKvqG * max_part * max_N * sizeof(float));                // pz
        attn_b += al((size_t)kKvqG * max_chunk * max_N * kKvqD * sizeof(float));       // cy
        attn_b += al((size_t)kKvqG * max_chunk * max_N * kKvqD * sizeof(float));       // co
        attn_b += al((size_t)kKvqG * max_chunk * max_N * sizeof(float));               // cm
        attn_b += al((size_t)kKvqG * max_chunk * max_N * sizeof(float));               // cz

        size_t score_b = 0;
        score_b += al((size_t)kKvqG * max_cblk * max_N * sizeof(float));               // pmc
        score_b += al((size_t)kKvqG * max_cblk * max_N * sizeof(float));               // pzc
        score_b += al((size_t)kKvqG * scp_rows * max_N * sizeof(__half));              // scp
        score_b += al((size_t)kKvqG * scm_cblk * max_t_blk * (max_m * kKvqRep) * sizeof(float)); // scm
        score_b += al((size_t)kKvqG * 2 * max_N * sizeof(float));                      // scs
        score_b += al((size_t)kKvqG * max_coarse * sizeof(float));                     // scores
        score_b += al((size_t)kKvqG * kTopkBins * sizeof(uint32_t));                   // topk_hist
        score_b += al((size_t)kKvqG * 4 * sizeof(uint32_t));                           // topk_meta
        score_b += al((size_t)kKvqG * kTopkMaxCand * sizeof(uint32_t));                // topk_cand_key
        score_b += al((size_t)kKvqG * kTopkMaxCand * sizeof(int32_t));                 // topk_cand_idx

        return off + std::max(attn_b, score_b);
    }

    static void bind(KvqAttnArgs& a, void* scratch_base, bool for_score, int stripe_chunks = 4) noexcept {
        char* p = (char*)scratch_base;
        size_t off = 0;
        auto take = [&](size_t bytes) -> char* {
            char* r = p + off;
            off += al(bytes);
            return r;
        };
        const int tabs = a.n_chunk * kKvqG;
        a.qtf    = (float*)   take((size_t)tabs * a.N * kKvqD * sizeof(float));
        a.kmax   = (float*)   take((size_t)tabs * 4 * a.N * sizeof(float));
        a.kmu    = (float*)   take((size_t)tabs * a.N * sizeof(float));
        a.kpair  = (uint4*)   take((size_t)tabs * (kKvqD / 2) * sizeof(uint4));
        a.vfld   = (uint2*)   take((size_t)tabs * kKvqD * sizeof(uint2));
        a.nst    = (int*)     take((size_t)tabs * 2 * sizeof(int));
        a.resmap = (uint32_t*)take((size_t)kKvqG * a.nres_words * sizeof(uint32_t));

        if (!for_score) {
            a.po = (float*)take((size_t)kKvqG * a.n_part * a.N * kKvqD * sizeof(float));
            a.pm = (float*)take((size_t)kKvqG * a.n_part * a.N * sizeof(float));
            a.pz = (float*)take((size_t)kKvqG * a.n_part * a.N * sizeof(float));
            a.cy = (float*)take((size_t)kKvqG * a.n_chunk * a.N * kKvqD * sizeof(float));
            a.co = (float*)take((size_t)kKvqG * a.n_chunk * a.N * kKvqD * sizeof(float));
            a.cm = (float*)take((size_t)kKvqG * a.n_chunk * a.N * sizeof(float));
            a.cz = (float*)take((size_t)kKvqG * a.n_chunk * a.N * sizeof(float));
            a.pmc = a.pzc = a.scm = a.scs = a.scores = nullptr;
            a.scp = nullptr;
            a.topk_hist = a.topk_meta = a.topk_cand_key = nullptr;
            a.topk_cand_idx = nullptr;
        } else {
            const int sc = std::min(a.n_chunk, stripe_chunks);
            a.scp_rows = std::min(a.n_coarse, sc * kKvqChunkRows);
            a.scm_cblk = sc * a.n_cbpc;
            a.pmc           = (float*)   take((size_t)kKvqG * a.n_cblk * a.N * sizeof(float));
            a.pzc           = (float*)   take((size_t)kKvqG * a.n_cblk * a.N * sizeof(float));
            a.scp           = (__half*)  take((size_t)kKvqG * a.scp_rows * a.N * sizeof(__half));
            a.scm           = (float*)   take((size_t)kKvqG * a.scm_cblk * a.n_tiles_blk * a.cols * sizeof(float));
            a.scs           = (float*)   take((size_t)kKvqG * 2 * a.N * sizeof(float));
            a.scores        = (float*)   take((size_t)kKvqG * a.n_coarse * sizeof(float));
            a.topk_hist     = (uint32_t*)take((size_t)kKvqG * kTopkBins * sizeof(uint32_t));
            a.topk_meta     = (uint32_t*)take((size_t)kKvqG * 4 * sizeof(uint32_t));
            a.topk_cand_key = (uint32_t*)take((size_t)kKvqG * kTopkMaxCand * sizeof(uint32_t));
            a.topk_cand_idx = (int32_t*) take((size_t)kKvqG * kTopkMaxCand * sizeof(int32_t));
            a.po = a.pm = a.pz = a.cy = a.co = a.cm = a.cz = nullptr;
        }
    }
};

struct KvqAttnProf {
    cudaEvent_t ev[4] = {}; // 0=start, 1=after_coarse, 2=after_res, 3=after_final
};

// Launch full mixed coarse + resident attention -> writes (dst_o [M, 24, 128], dst_l [M, 24])
inline void launch_kvq_attn(KvqAttnArgs& a, void* scratch_base, cudaStream_t st, int n_sm = 128, KvqAttnProf* prof = nullptr) {
    a.cols        = a.M * kKvqRep;
    a.N           = kvq_pad_N(a.cols);
    a.n_chunk     = (a.n_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
    a.rows_blk    = kvq_rows_per_block(a.n_coarse, n_sm);
    a.n_tiles_blk = a.rows_blk / kAttnT;
    a.n_cbpc      = (std::min(kKvqChunkRows, a.n_coarse) + a.rows_blk - 1) / a.rows_blk;
    a.n_cblk      = a.n_chunk * a.n_cbpc;
    a.n_rblk      = (a.res_cap > 0) ? ((a.res_cap + kAttnResRows - 1) / kAttnResRows) : 0;
    a.n_part      = a.n_cblk + a.n_rblk;
    a.nres_words  = (a.n_coarse + 31) / 32;

    KvqAttnScratchLayout::bind(a, scratch_base, /*for_score=*/false);

    if (prof) cudaEventRecord(prof->ev[0], st);

    // 1. Prep (qt, kmax, kmu, resmap, kpair, vfld, nst)
    const int n_col_grps = a.N / 8;
    k_kvq_attn_prep<<<dim3(a.n_chunk * kKvqG, n_col_grps + 1), kKvqD, 0, st>>>(a, true);

    // 2. Coarse code-domain MMA
    kvq_launch_coarse_dispatch<true, false>(a, 0, a.n_chunk, st);
    if (prof) cudaEventRecord(prof->ev[1], st);

    // 3. Exact FP8 resident rows (256 threads = 16 sub-warps x 16 lanes)
    if (a.n_rblk > 0) {
        k_kvq_precise_res<<<dim3(a.n_rblk, kKvqG, a.M), 256, 0, st>>>(a);
    }
    if (prof) cudaEventRecord(prof->ev[2], st);

    // 4. Merge coarse partials per chunk + apply V inverse once per chunk
    k_kvq_attn_merge<<<dim3(a.n_chunk * kKvqG, a.N), kKvqD, 0, st>>>(a);
    k_kvq_attn_combine<<<dim3(a.n_chunk * kKvqG, 4), kKvqD, 0, st>>>(a);

    // 5. Final LSE reduction across coarse chunks + resident exact partials
    k_kvq_attn_final<true, false><<<dim3(a.cols, kKvqG), kKvqD, 0, st>>>(a);
    if (prof) cudaEventRecord(prof->ev[3], st);
}

// Launch striped score + radix-select top-K -> writes top_ids [8, K] on device
inline void launch_kvq_score_topk(
    KvqAttnArgs& a, void* scratch_base, int32_t* d_top_ids, int K,
    cudaStream_t st, int stripe_chunks = 4, int n_sm = 128) {
    a.cols        = a.M * kKvqRep;
    a.N           = kvq_pad_N(a.cols);
    a.n_chunk     = (a.n_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
    a.rows_blk    = kvq_rows_per_block(a.n_coarse, n_sm);
    a.n_tiles_blk = a.rows_blk / kAttnT;
    a.n_cbpc      = (std::min(kKvqChunkRows, a.n_coarse) + a.rows_blk - 1) / a.rows_blk;
    a.n_cblk      = a.n_chunk * a.n_cbpc;
    a.n_rblk      = 0;
    a.n_part      = a.n_cblk;
    a.nres_words  = (a.n_coarse + 31) / 32;

    KvqAttnScratchLayout::bind(a, scratch_base, /*for_score=*/true, stripe_chunks);

    // 1. Prep (K only: attn=false)
    const int n_col_grps = a.N / 8;
    k_kvq_attn_prep<<<dim3(a.n_chunk * kKvqG, n_col_grps + 1), kKvqD, 0, st>>>(a, false);

    // 2. Single-pass when all chunks fit in stripe_chunks (saves 2x K reads!); else 2-pass striped
    if (a.n_chunk <= stripe_chunks) {
        kvq_launch_coarse_dispatch<false, true>(a, 0, a.n_chunk, st);
        k_kvq_attn_final<false, true><<<dim3(a.cols, kKvqG), kKvqD, 0, st>>>(a);
        k_kvq_score_stripe_max<<<dim3((a.n_coarse + 1023) / 1024, kKvqG), 256, 0, st>>>(a, 0, a.n_coarse, true);
    } else {
        __half* saved_scp = a.scp;
        a.scp = nullptr;
        kvq_launch_coarse_dispatch<false, true>(a, 0, a.n_chunk, st);
        k_kvq_attn_final<false, true><<<dim3(a.cols, kKvqG), kKvqD, 0, st>>>(a);
        a.scp = saved_scp;

        for (int c0 = 0; c0 < a.n_chunk; c0 += stripe_chunks) {
            const int nc = std::min(stripe_chunks, a.n_chunk - c0);
            const int r0 = c0 * kKvqChunkRows;
            const int n_rows_st = std::min(nc * kKvqChunkRows, a.n_coarse - r0);
            kvq_launch_coarse_dispatch<false, true>(a, c0, nc, st);
            k_kvq_score_stripe_max<<<dim3((n_rows_st + 1023) / 1024, kKvqG), 256, 0, st>>>(a, c0, n_rows_st, true);
        }
    }

    // 4. Multi-block parallel exact top-K per KV head (uses fused 11-bit histogram from step 2)
    k_kvq_topk_find_thresh<<<kKvqG, 256, 0, st>>>(a, K);
    const int g_blk = std::max(1, std::min(32, (a.n_coarse + 2047) / 2048));
    k_kvq_topk_gather<<<dim3(g_blk, kKvqG), 256, 0, st>>>(a, d_top_ids, K);
    k_kvq_topk_finish<<<kKvqG, 256, 0, st>>>(a, d_top_ids, K);
}

} // namespace strata::ink::kvq
