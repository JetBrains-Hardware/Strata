// engine/src/inkling2/cuda/ink_kvq_store.cuh - Two-tier KVQ pinned host exact KV store + trailing GPU ring + tiled prefill attention
// MIT License - Copyright (c) 2026 Strata contributors
//
// Step 2 foundation for KVQ on Inkling-2-Mini's 8 global visits:
//   - Lazy 8,192-row pinned host pages holding exact Strata FP8 E4M3 K/V + per-head FP32 scales (16.5 KiB/tok across 8 visits).
//   - Trailing GPU exact FP8 ring (ring_cap >= max(2048, max_batch + 1024), 34.6 MiB @ ring_cap=2048) covering rel_extent = 1024.
//   - Ping-pong double-buffered 8,192-row GPU scratch tiles (33 MiB) inside a shared workspace, overlapped with async H2D on st_dma,
//     giving 0 B/tok VRAM scaling during prefill and fast sm_80+/sm_120 Tensor Core FlashAttention-2 prefill.
//   - Exact host-tiled decode/verify fallback (replaced by K2V1 compressed + resident LRU attention in Step 3/4).
#pragma once

#include "ink_cuda.cuh"
#include "ink_attn.cuh"
#include "ink_rtx5090_kernels.cuh"
#include "ink_kvq_codec.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::ink::kvq {

constexpr int kNumGlobVisits = 8;
constexpr size_t kvq_align256(size_t x) noexcept { return (x + 255ull) & ~255ull; }

// ============================================================================
// 1. Write Kernels: Quantize F32 K/V -> Strata FP8 into GPU Ring + Contiguous D2H Stage
// ============================================================================

// Grid: (8 kv_heads, M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_write_ring_and_stage(
    const float* __restrict__ k_in,     // [M, 8, 128]
    const float* __restrict__ v_in,     // [M, 8, 128]
    int p0, int M, int ring_cap,
    uint8_t* __restrict__ ring_k,  uint8_t* __restrict__ ring_v,
    float*   __restrict__ ring_ks, float*   __restrict__ ring_vs,
    uint8_t* __restrict__ stg_k,   uint8_t* __restrict__ stg_v,
    float*   __restrict__ stg_ks,  float*   __restrict__ stg_vs) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..7
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= kInkKVHeads) return;

    const int pos = p0 + m;
    const int r_idx = pos % ring_cap;
    const size_t in_base = ((size_t)m * kInkKVHeads + h) * kInkHeadDim;
    const float kv = k_in[in_base + d];
    const float vv = v_in[in_base + d];

    __shared__ float sk[4], sv[4];
    float mk = warp_max(fabsf(kv));
    float mv = warp_max(fabsf(vv));
    if ((d & 31) == 0) { sk[d >> 5] = mk; sv[d >> 5] = mv; }
    __syncthreads();
    const float amk = fmaxf(fmaxf(sk[0], sk[1]), fmaxf(sk[2], sk[3]));
    const float amv = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
    const float sck = (amk > 0.0f) ? (amk * (1.0f / 448.0f)) : 1.0f;
    const float scv = (amv > 0.0f) ? (amv * (1.0f / 448.0f)) : 1.0f;
    const __nv_fp8_e4m3 qk(fminf(fmaxf(kv / sck, -448.0f), 448.0f));
    const __nv_fp8_e4m3 qv(fminf(fmaxf(vv / scv, -448.0f), 448.0f));

    const size_t rh = (size_t)r_idx * kInkKVHeads + h;
    const size_t sh = (size_t)m * kInkKVHeads + h;
    ring_k[rh * kInkHeadDim + d] = qk.__x;
    ring_v[rh * kInkHeadDim + d] = qv.__x;
    stg_k [sh * kInkHeadDim + d] = qk.__x;
    stg_v [sh * kInkHeadDim + d] = qv.__x;
    if (d == 0) {
        ring_ks[rh] = sck;
        ring_vs[rh] = scv;
        stg_ks [sh] = sck;
        stg_vs [sh] = scv;
    }
}

// Commit accepted tree path from d_stage_k/v[visit * tree_cap] into ring + contiguous stage for one global visit
// Grid: (8 kv_heads, n_emit), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_commit_tree_visit(
    const float* __restrict__ stage_k_v, // [tree_cap, 8, 128]
    const float* __restrict__ stage_v_v, // [tree_cap, 8, 128]
    const int32_t* __restrict__ acc_path,
    int anchor_pos, int n_emit, int ring_cap,
    uint8_t* __restrict__ ring_k,  uint8_t* __restrict__ ring_v,
    float*   __restrict__ ring_ks, float*   __restrict__ ring_vs,
    uint8_t* __restrict__ stg_k,   uint8_t* __restrict__ stg_v,
    float*   __restrict__ stg_ks,  float*   __restrict__ stg_vs) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (m >= n_emit || h >= kInkKVHeads) return;

    const int node = acc_path[m];
    const int pos = anchor_pos + m;
    const int r_idx = pos % ring_cap;
    const size_t in_base = ((size_t)node * kInkKVHeads + h) * kInkHeadDim;
    const float kv = stage_k_v[in_base + d];
    const float vv = stage_v_v[in_base + d];

    __shared__ float sk[4], sv[4];
    float mk = warp_max(fabsf(kv));
    float mv = warp_max(fabsf(vv));
    if ((d & 31) == 0) { sk[d >> 5] = mk; sv[d >> 5] = mv; }
    __syncthreads();
    const float amk = fmaxf(fmaxf(sk[0], sk[1]), fmaxf(sk[2], sk[3]));
    const float amv = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
    const float sck = (amk > 0.0f) ? (amk * (1.0f / 448.0f)) : 1.0f;
    const float scv = (amv > 0.0f) ? (amv * (1.0f / 448.0f)) : 1.0f;
    const __nv_fp8_e4m3 qk(fminf(fmaxf(kv / sck, -448.0f), 448.0f));
    const __nv_fp8_e4m3 qv(fminf(fmaxf(vv / scv, -448.0f), 448.0f));

    const size_t rh = (size_t)r_idx * kInkKVHeads + h;
    const size_t sh = (size_t)m * kInkKVHeads + h;
    ring_k[rh * kInkHeadDim + d] = qk.__x;
    ring_v[rh * kInkHeadDim + d] = qv.__x;
    stg_k [sh * kInkHeadDim + d] = qk.__x;
    stg_v [sh * kInkHeadDim + d] = qv.__x;
    if (d == 0) {
        ring_ks[rh] = sck;
        ring_vs[rh] = scv;
        stg_ks [sh] = sck;
        stg_vs [sh] = scv;
    }
}

// ============================================================================
// 2. Tiled FlashAttention-2 Prefill Kernel (sm_80+ / sm_120 FP16-TC, FP32 Acc)
//    Directly mirrors rtx5090::k_ink_flash_gqa_pf_sm120<64, BF16_IO>, tiled across
//    host-streamed 8,192-row linear tiles + final GPU ring tile!
// ============================================================================

template <bool BF16_IO = false>
static __global__ void __launch_bounds__(128) k_kvq_flash_pf_tile(
    const void* __restrict__ q_in,          // [M, 24, 128] F32 or FP16
    const void* __restrict__ r_in,          // [M, 24, 16]  F32 or FP16
    const __half2* __restrict__ rel_proj_T, // [1024, 8] __half2
    const float* __restrict__ sinks,        // [M, 24]
    const void* __restrict__ gate_in,       // [M, 24, 128] F32 or BF16 (nullable)
    const uint8_t* __restrict__ k_f8,       // [buf_cap, 8, 128]
    const uint8_t* __restrict__ v_f8,       // [buf_cap, 8, 128]
    const float*   __restrict__ k_sc,       // [buf_cap, 8]
    const float*   __restrict__ v_sc,       // [buf_cap, 8]
    int k_pos0,                             // logical position of tile start
    int k_len,                              // valid rows in this tile
    int ring_cap,                           // 0 = linear tile (row = kp - k_pos0); >0 = ring (row = kp % ring_cap)
    int p0, int M,
    bool is_first, bool is_last,
    float* __restrict__ pf_m,               // [M, 24]
    float* __restrict__ pf_l,               // [M, 24]
    float* __restrict__ pf_o,               // [M, 24, 128]
    float* __restrict__ out,                // [M, 24, 128]
    float* __restrict__ d_amax_out = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int D  = kInkHeadDim;
    constexpr int NK8  = BN / 8;   // 8
    constexpr int NK16 = BN / 16;  // 4
    constexpr int NP8  = BN / 16;  // 4
    constexpr float kScale = 0.08838834764831845f;

    const int h      = blockIdx.x;
    const int q_base = blockIdx.y * BM;
    if (q_base >= M || h >= kInkHeads) return;
    const int kh     = h / 3;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tig   = lane & 3;

    const int qr0 = q_base + warp * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = (qr0 < M);
    const bool vq1 = (qr1 < M);
    const int qp0 = p0 + qr0;
    const int qp1 = p0 + qr1;

    __shared__ alignas(16) uint16_t s_q[BM][D];
    __shared__ alignas(16) uint16_t s_k[BN][D];
    __shared__ alignas(16) uint16_t s_v[BN][D];

    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    // 1. Load Q[64, 128] into XOR-swizzled FP16 s_q
    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r;
        const int qr = q_base + sr;
        const int c8 = lane >> 1;
        const int sub4 = lane & 1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < M) {
            if constexpr (BF16_IO) {
                const uint2 qh = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __half*>(q_in) + ((size_t)qr * kInkHeads + h) * D + lane * 4);
                dst[0] = qh.x;
                dst[1] = qh.y;
            } else {
                const float4 qv = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(q_in) + ((size_t)qr * kInkHeads + h) * D + lane * 4);
                dst[0] = rtx5090::pack_fp16x2_rn(qv.x, qv.y);
                dst[1] = rtx5090::pack_fp16x2_rn(qv.z, qv.w);
            }
        } else {
            dst[0] = 0u; dst[1] = 0u;
        }
    }

    // Load R only when relative bias may be active (ring tile or close keys)
    const int q_end = min(M, q_base + BM);
    const int k_beg = k_pos0;
    const int k_end = min(k_pos0 + k_len, p0 + q_end);
    const bool tile_needs_rel = (rel_proj_T != nullptr) && ((p0 + q_base - (k_end - 1)) < kInkRelExtent);

    __half2 r0_h2[8], r1_h2[8];
    if (tile_needs_rel) {
        if (vq0) {
            if constexpr (BF16_IO) {
                const uint4* rp = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half2*>(r_in) + ((size_t)qr0 * kInkHeads + h) * 8);
                const uint4 v0 = rp[0], v1 = rp[1];
                r0_h2[0] = *reinterpret_cast<const __half2*>(&v0.x); r0_h2[1] = *reinterpret_cast<const __half2*>(&v0.y);
                r0_h2[2] = *reinterpret_cast<const __half2*>(&v0.z); r0_h2[3] = *reinterpret_cast<const __half2*>(&v0.w);
                r0_h2[4] = *reinterpret_cast<const __half2*>(&v1.x); r0_h2[5] = *reinterpret_cast<const __half2*>(&v1.y);
                r0_h2[6] = *reinterpret_cast<const __half2*>(&v1.z); r0_h2[7] = *reinterpret_cast<const __half2*>(&v1.w);
            } else {
                const float4* rp = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(r_in) + ((size_t)qr0 * kInkHeads + h) * kInkDRel);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = rp[j];
                    r0_h2[2 * j + 0] = __floats2half2_rn(v.x, v.y);
                    r0_h2[2 * j + 1] = __floats2half2_rn(v.z, v.w);
                }
            }
        }
        if (vq1) {
            if constexpr (BF16_IO) {
                const uint4* rp = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const __half2*>(r_in) + ((size_t)qr1 * kInkHeads + h) * 8);
                const uint4 v0 = rp[0], v1 = rp[1];
                r1_h2[0] = *reinterpret_cast<const __half2*>(&v0.x); r1_h2[1] = *reinterpret_cast<const __half2*>(&v0.y);
                r1_h2[2] = *reinterpret_cast<const __half2*>(&v0.z); r1_h2[3] = *reinterpret_cast<const __half2*>(&v0.w);
                r1_h2[4] = *reinterpret_cast<const __half2*>(&v1.x); r1_h2[5] = *reinterpret_cast<const __half2*>(&v1.y);
                r1_h2[6] = *reinterpret_cast<const __half2*>(&v1.z); r1_h2[7] = *reinterpret_cast<const __half2*>(&v1.w);
            } else {
                const float4* rp = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(r_in) + ((size_t)qr1 * kInkHeads + h) * kInkDRel);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = rp[j];
                    r1_h2[2 * j + 0] = __floats2half2_rn(v.x, v.y);
                    r1_h2[2 * j + 1] = __floats2half2_rn(v.z, v.w);
                }
            }
        }
    }

    // 2. Initialize or reload online-softmax state (m, l, acc_f)
    float m_row0, m_row1, l_row0, l_row1;
    float acc_f[16][4];
    if (is_first) {
        m_row0 = vq0 ? sinks[(size_t)qr0 * kInkHeads + h] : -1e30f;
        m_row1 = vq1 ? sinks[(size_t)qr1 * kInkHeads + h] : -1e30f;
        l_row0 = 1.0f;
        l_row1 = 1.0f;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            acc_f[jd][0] = 0.0f; acc_f[jd][1] = 0.0f;
            acc_f[jd][2] = 0.0f; acc_f[jd][3] = 0.0f;
        }
    } else {
        m_row0 = vq0 ? pf_m[(size_t)qr0 * kInkHeads + h] : -1e30f;
        m_row1 = vq1 ? pf_m[(size_t)qr1 * kInkHeads + h] : -1e30f;
        l_row0 = vq0 ? pf_l[(size_t)qr0 * kInkHeads + h] : 1.0f;
        l_row1 = vq1 ? pf_l[(size_t)qr1 * kInkHeads + h] : 1.0f;
        if (vq0) {
            const size_t ob = ((size_t)qr0 * kInkHeads + h) * D;
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const int c0 = jd * 8 + 2 * tig;
                acc_f[jd][0] = pf_o[ob + c0];
                acc_f[jd][1] = pf_o[ob + c0 + 1];
            }
        } else {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) { acc_f[jd][0] = 0.0f; acc_f[jd][1] = 0.0f; }
        }
        if (vq1) {
            const size_t ob = ((size_t)qr1 * kInkHeads + h) * D;
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const int c0 = jd * 8 + 2 * tig;
                acc_f[jd][2] = pf_o[ob + c0];
                acc_f[jd][3] = pf_o[ob + c0 + 1];
            }
        } else {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) { acc_f[jd][2] = 0.0f; acc_f[jd][3] = 0.0f; }
        }
    }

    uint4 raw_k8[NP8], raw_v8[NP8];
    float sc_k8[NP8], sc_v8[NP8];
    auto fp8_issue = [&](uint4 (&rr)[NP8], float (&rs)[NP8], bool is_k, int kt, int n_k) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            rr[ps] = make_uint4(0u, 0u, 0u, 0u);
            rs[ps] = 0.0f;
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = (ring_cap > 0) ? (kp % ring_cap) : (kp - k_pos0);
                const size_t hbase = (size_t)p_idx * kInkKVHeads + kh;
                rr[ps] = __ldcs(reinterpret_cast<const uint4*>((is_k ? k_f8 : v_f8) + hbase * D) + piece);
                rs[ps] = __ldg((is_k ? k_sc : v_sc) + hbase);
            }
        }
    };
    auto fp8_store = [&](uint16_t (&s_dst)[BN][D], const uint4 (&rr)[NP8], const float (&rs)[NP8]) {
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            const float sc = rs[ps];
            const uint32_t u[4] = { rr[ps].x, rr[ps].y, rr[ps].z, rr[ps].w };
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = e4m3x2_to_f32x2((uint16_t)(u[i] & 0xFFFFu));
                const float2 f1 = e4m3x2_to_f32x2((uint16_t)(u[i] >> 16));
                w[2 * i]     = rtx5090::pack_fp16x2_rn(f0.x * sc, f0.y * sc);
                w[2 * i + 1] = rtx5090::pack_fp16x2_rn(f1.x * sc, f1.y * sc);
            }
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece)])     = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };

    if (k_beg < k_end) {
        fp8_issue(raw_k8, sc_k8, true, k_beg, min(BN, k_end - k_beg));
        fp8_store(s_k, raw_k8, sc_k8);
    }

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        __syncthreads();

        fp8_issue(raw_v8, sc_v8, false, kt, n_k);
        if (kt + BN < k_end) fp8_issue(raw_k8, sc_k8, true, kt + BN, min(BN, k_end - (kt + BN)));

        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
        const int q_ld_r = warp * 16 + (lane & 15);
        const int q_ld_c = (lane >> 4) & 1;
        const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_c_in = (lane >> 3) & 1;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            rtx5090::ldmatrix_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                rtx5090::ldmatrix_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                rtx5090::mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                rtx5090::mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y;
            s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }

        const bool all_far = (n_k == BN && (p0 + q_base - (kt + BN - 1)) >= kInkRelExtent);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_far) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) {
                    const float va = s_reg[kn][0] * kScale;
                    const float vb = s_reg[kn][1] * kScale;
                    s_reg[kn][0] = va; s_reg[kn][1] = vb;
                    tm0 = fmaxf(tm0, fmaxf(va, vb));
                } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
                if (vq1) {
                    const float va = s_reg[kn][2] * kScale;
                    const float vb = s_reg[kn][3] * kScale;
                    s_reg[kn][2] = va; s_reg[kn][3] = vb;
                    tm1 = fmaxf(tm1, fmaxf(va, vb));
                } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig;
                const int kp_a = kt + ki0;
                const int kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k);
                const bool in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a, db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0);
                    const bool okb = in_b && (db >= 0);
                    const float ba = (oka && tile_needs_rel) ? rtx5090::rel_dot16_h2(r0_h2, rel_proj_T, da) : 0.0f;
                    const float bb = (okb && tile_needs_rel) ? rtx5090::rel_dot16_h2(r0_h2, rel_proj_T, db) : 0.0f;
                    const float va = oka ? (s_reg[kn][0] * kScale + ba) : -1e30f;
                    const float vb = okb ? (s_reg[kn][1] * kScale + bb) : -1e30f;
                    s_reg[kn][0] = va; s_reg[kn][1] = vb;
                    tm0 = fmaxf(tm0, fmaxf(va, vb));
                } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
                if (vq1) {
                    const int da = qp1 - kp_a, db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0);
                    const bool okb = in_b && (db >= 0);
                    const float ba = (oka && tile_needs_rel) ? rtx5090::rel_dot16_h2(r1_h2, rel_proj_T, da) : 0.0f;
                    const float bb = (okb && tile_needs_rel) ? rtx5090::rel_dot16_h2(r1_h2, rel_proj_T, db) : 0.0f;
                    const float va = oka ? (s_reg[kn][2] * kScale + ba) : -1e30f;
                    const float vb = okb ? (s_reg[kn][3] * kScale + bb) : -1e30f;
                    s_reg[kn][2] = va; s_reg[kn][3] = vb;
                    tm1 = fmaxf(tm1, fmaxf(va, vb));
                } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float mn0 = fmaxf(m_row0, tm0);
        const float mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f) ? __expf(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f) ? __expf(m_row1 - mn1) : 0.0f;
        l_row0 *= al0;
        l_row1 *= al1;
        if (al0 != 1.0f || al1 != 1.0f) {
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                acc_f[jd][0] *= al0; acc_f[jd][1] *= al0;
                acc_f[jd][2] *= al1; acc_f[jd][3] *= al1;
            }
        }
        m_row0 = mn0;
        m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const float p00 = (s_reg[2 * kk + 0][0] > -1e29f) ? __expf(s_reg[2 * kk + 0][0] - mn0) : 0.0f;
            const float p01 = (s_reg[2 * kk + 0][1] > -1e29f) ? __expf(s_reg[2 * kk + 0][1] - mn0) : 0.0f;
            const float p02 = (s_reg[2 * kk + 1][0] > -1e29f) ? __expf(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
            const float p03 = (s_reg[2 * kk + 1][1] > -1e29f) ? __expf(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
            tl0 += (p00 + p01) + (p02 + p03);

            const float p10 = (s_reg[2 * kk + 0][2] > -1e29f) ? __expf(s_reg[2 * kk + 0][2] - mn1) : 0.0f;
            const float p11 = (s_reg[2 * kk + 0][3] > -1e29f) ? __expf(s_reg[2 * kk + 0][3] - mn1) : 0.0f;
            const float p12 = (s_reg[2 * kk + 1][2] > -1e29f) ? __expf(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
            const float p13 = (s_reg[2 * kk + 1][3] > -1e29f) ? __expf(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
            tl1 += (p10 + p11) + (p12 + p13);

            rp[kk][0] = rtx5090::pack_fp16x2_rn(p00, p01);
            rp[kk][1] = rtx5090::pack_fp16x2_rn(p10, p11);
            rp[kk][2] = rtx5090::pack_fp16x2_rn(p02, p03);
            rp[kk][3] = rtx5090::pack_fp16x2_rn(p12, p13);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l_row0 += tl0;
        l_row1 += tl1;

        fp8_store(s_v, raw_v8, sc_v8);
        __syncthreads();
        if (kt + BN < k_end) fp8_store(s_k, raw_k8, sc_k8);

        const int v_ld_r_in = lane & 15;
        const int v_ld_c_in = (lane >> 4) & 1;
        uint32_t acc_o[16][2];
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) { acc_o[jd][0] = 0u; acc_o[jd][1] = 0u; }
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                rtx5090::ldmatrix_x4_trans(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                rtx5090::mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 0], a0, a1, a2, a3, v[0], v[1]);
                rtx5090::mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 1], a0, a1, a2, a3, v[2], v[3]);
            }
        }
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
            const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
            acc_f[jd][0] += t0.x; acc_f[jd][1] += t0.y;
            acc_f[jd][2] += t1.x; acc_f[jd][3] += t1.y;
        }
    }

    // 3. Save partial state OR finalize output
    if (!is_last) {
        if (vq0) {
            if (tig == 0) {
                pf_m[(size_t)qr0 * kInkHeads + h] = m_row0;
                pf_l[(size_t)qr0 * kInkHeads + h] = l_row0;
            }
            const size_t ob = ((size_t)qr0 * kInkHeads + h) * D;
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const int c0 = jd * 8 + 2 * tig;
                pf_o[ob + c0]     = acc_f[jd][0];
                pf_o[ob + c0 + 1] = acc_f[jd][1];
            }
        }
        if (vq1) {
            if (tig == 0) {
                pf_m[(size_t)qr1 * kInkHeads + h] = m_row1;
                pf_l[(size_t)qr1 * kInkHeads + h] = l_row1;
            }
            const size_t ob = ((size_t)qr1 * kInkHeads + h) * D;
#pragma unroll
            for (int jd = 0; jd < 16; ++jd) {
                const int c0 = jd * 8 + 2 * tig;
                pf_o[ob + c0]     = acc_f[jd][2];
                pf_o[ob + c0 + 1] = acc_f[jd][3];
            }
        }
        return;
    }

    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float mx = 0.0f;
    if (vq0) {
        const size_t ob = ((size_t)qr0 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float v0 = acc_f[jd][0] * inv0;
            float v1 = acc_f[jd][1] * inv0;
            if (gate_in) {
                if constexpr (BF16_IO) {
                    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const __nv_bfloat16*>(gate_in) + ob + c0);
                    const float2 gf = bf16x2_to_f32x2(g2);
                    v0 *= 1.0f / (1.0f + __expf(-gf.x));
                    v1 *= 1.0f / (1.0f + __expf(-gf.y));
                } else {
                    const float* gf = reinterpret_cast<const float*>(gate_in) + ob + c0;
                    v0 *= 1.0f / (1.0f + __expf(-gf[0]));
                    v1 *= 1.0f / (1.0f + __expf(-gf[1]));
                }
            }
            out[ob + c0]     = v0;
            out[ob + c0 + 1] = v1;
            if (d_amax_out) mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    if (vq1) {
        const size_t ob = ((size_t)qr1 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float v0 = acc_f[jd][2] * inv1;
            float v1 = acc_f[jd][3] * inv1;
            if (gate_in) {
                if constexpr (BF16_IO) {
                    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const __nv_bfloat16*>(gate_in) + ob + c0);
                    const float2 gf = bf16x2_to_f32x2(g2);
                    v0 *= 1.0f / (1.0f + __expf(-gf.x));
                    v1 *= 1.0f / (1.0f + __expf(-gf.y));
                } else {
                    const float* gf = reinterpret_cast<const float*>(gate_in) + ob + c0;
                    v0 *= 1.0f / (1.0f + __expf(-gf[0]));
                    v1 *= 1.0f / (1.0f + __expf(-gf[1]));
                }
            }
            out[ob + c0]     = v0;
            out[ob + c0 + 1] = v1;
            if (d_amax_out) mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    if (d_amax_out) {
        mx = warp_max(mx);
        if (lane == 0) atomicMax(reinterpret_cast<uint32_t*>(d_amax_out), __float_as_uint(mx));
    }
#else
    (void)q_in; (void)r_in; (void)rel_proj_T; (void)sinks; (void)gate_in;
    (void)k_f8; (void)v_f8; (void)k_sc; (void)v_sc; (void)k_pos0; (void)k_len; (void)ring_cap;
    (void)p0; (void)M; (void)is_first; (void)is_last; (void)pf_m; (void)pf_l; (void)pf_o; (void)out; (void)d_amax_out;
#endif
}

// ============================================================================
// 3. Step-2 Exact Host-Tiled Decode / Tree-Verify Fallback Kernel (M <= 16)
//    Runs split-K across each uploaded tile (linear or ring + optional tree ancestors),
//    accumulating online-softmax state into (dec_m, dec_l, dec_o) across tiles.
// ============================================================================

constexpr int kKvqDecSplits = 16;

// Grid: (8 kv_heads, kKvqDecSplits, M), Block: 128 (4 warps)
static __global__ void __launch_bounds__(128) k_kvq_exact_decode_split(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const uint8_t* __restrict__ k_f8,
    const uint8_t* __restrict__ v_f8,
    const float*   __restrict__ k_sc,
    const float*   __restrict__ v_sc,
    const int32_t* __restrict__ pos_arr,  // [M]
    int k_pos0, int k_len, int ring_cap,
    const float*   __restrict__ tree_k,   // non-null only on final tile in mode==2
    const float*   __restrict__ tree_v,
    const uint8_t* __restrict__ tree_anc,
    int tree_anc_stride, int tree_p0,
    float* __restrict__ part_m,           // [M, 24, kKvqDecSplits]
    float* __restrict__ part_l,           // [M, 24, kKvqDecSplits]
    float* __restrict__ part_o,           // [M, 24, kKvqDecSplits, 128]
    int M) {
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m  = blockIdx.z;
    if (kh >= kInkKVHeads || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h0   = kh * 3;
    const int qp   = pos_arr[m];
    const float scale = 0.08838834764831845f;

    const float4 qv0 = *reinterpret_cast<const float4*>(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *reinterpret_cast<const float4*>(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *reinterpret_cast<const float4*>(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);

    float mw[3] = { -1e30f, -1e30f, -1e30f };
    float lw[3] = { 0.0f, 0.0f, 0.0f };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int kp) {
        const int dist = min(max(qp - kp, 0), kInkRelExtent);
        const float d0 = warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist];
        const float d1 = warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist];
        const float d2 = warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist];
        const float sc[3] = { d0, d1, d2 };
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = (lw[r] > 0.0f) ? __expf(mw[r] - mn) : 0.0f;
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    };

    // Valid range of keys in this tile: [k_pos0, end_pos)
    const int k_tile_end = min(k_pos0 + k_len, tree_k ? tree_p0 : (qp + 1));
    const int n_tile_keys = max(0, k_tile_end - k_pos0);
    const int n_tree_keys = (tree_k && qp >= tree_p0) ? (qp - tree_p0 + 1) : 0;
    const int n_tot = n_tile_keys + n_tree_keys;

    const int chunk = (n_tot + kKvqDecSplits - 1) / kKvqDecSplits;
    const int i_beg = sp * chunk;
    const int i_end = min(n_tot, i_beg + chunk);

    for (int idx = i_beg + warp; idx < i_end; idx += 4) {
        float4 kv4, vv4;
        int kp;
        if (idx < n_tile_keys) {
            kp = k_pos0 + idx;
            const int p_idx = (ring_cap > 0) ? (kp % ring_cap) : (kp - k_pos0);
            const size_t hbase = (size_t)p_idx * kInkKVHeads + kh;
            const size_t base  = hbase * kInkHeadDim + (size_t)lane * 4;
            const float sk = k_sc[hbase];
            const float sv = v_sc[hbase];
            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_f8 + base);
            const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_f8 + base);
            const float2 kf0 = e4m3x2_to_f32x2((uint16_t)(k4 & 0xFFFFu));
            const float2 kf1 = e4m3x2_to_f32x2((uint16_t)(k4 >> 16));
            const float2 vf0 = e4m3x2_to_f32x2((uint16_t)(v4 & 0xFFFFu));
            const float2 vf1 = e4m3x2_to_f32x2((uint16_t)(v4 >> 16));
            kv4 = make_float4(kf0.x * sk, kf0.y * sk, kf1.x * sk, kf1.y * sk);
            vv4 = make_float4(vf0.x * sv, vf0.y * sv, vf1.x * sv, vf1.y * sv);
        } else {
            const int t_off = idx - n_tile_keys;
            kp = tree_p0 + t_off;
            const int anc_node = (int)tree_anc[m * tree_anc_stride + t_off];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            kv4 = *reinterpret_cast<const float4*>(tree_k + tbase);
            vv4 = *reinterpret_cast<const float4*>(tree_v + tbase);
        }
        attend3(kv4, vv4, kp);
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0];
        sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2];
        sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = -1e30f;
            for (int w = 0; w < 4; ++w) if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * kKvqDecSplits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            *reinterpret_cast<float4*>(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
                sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
        }
        __syncthreads();
    }
}

// Accumulate split-K partials into running (acc_m, acc_l, acc_o); on is_last apply sink + gate -> out!
// Grid: (24 heads, M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_exact_decode_accum(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ acc_m,            // [M, 24]
    float* __restrict__ acc_l,            // [M, 24]
    float* __restrict__ acc_o,            // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int M, bool is_first, bool is_last) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kInkHeads || m >= M) return;

    const size_t mh = (size_t)m * kInkHeads + h;
    const size_t base_sp = mh * kKvqDecSplits;

    float mg = is_first ? sinks[mh] : acc_m[mh];
    float lt = is_first ? 1.0f : acc_l[mh];
    float ao = is_first ? 0.0f : acc_o[mh * kInkHeadDim + d];

    float mn = mg;
    for (int s = 0; s < kKvqDecSplits; ++s) {
        if (part_l[base_sp + s] > 0.0f) mn = fmaxf(mn, part_m[base_sp + s]);
    }
    const float w_prev = __expf(mg - mn);
    lt *= w_prev;
    ao *= w_prev;
    for (int s = 0; s < kKvqDecSplits; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base_sp + s] - mn);
            lt += ls * w;
            ao = fmaf(part_o[(base_sp + s) * kInkHeadDim + d], w, ao);
        }
    }

    if (!is_last) {
        if (d == 0) { acc_m[mh] = mn; acc_l[mh] = lt; }
        acc_o[mh * kInkHeadDim + d] = ao;
    } else {
        float val = ao / lt;
        const size_t ob = mh * kInkHeadDim + d;
        if (gate_attn) val *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
        out[ob] = val;
    }
}

// ============================================================================
// 4. InkKvqStore Manager
// ============================================================================

struct InkKvqStore {
    struct HostPage {
        uint8_t* raw  = nullptr; // single pinned allocation (16.5 MiB)
        uint8_t* k_f8 = nullptr; // [kKvqChunkRows, 8, 128]
        uint8_t* v_f8 = nullptr; // [kKvqChunkRows, 8, 128]
        float*   k_sc = nullptr; // [kKvqChunkRows, 8]
        float*   v_sc = nullptr; // [kKvqChunkRows, 8]
    };

    static constexpr size_t align256(size_t x) noexcept { return kvq_align256(x); }
    static constexpr size_t kTileKBytes  = (size_t)kKvqChunkRows * kInkKVHeads * kInkHeadDim; // 8 MiB
    static constexpr size_t kTileScBytes = (size_t)kKvqChunkRows * kInkKVHeads * sizeof(float); // 256 KiB
    static constexpr size_t kHostPageBytes =
        kvq_align256(kTileKBytes) * 2 + kvq_align256(kTileScBytes) * 2; // 16.5 MiB

    bool enabled = false;
    int max_ctx   = 0;
    int max_batch = 0;
    int ring_cap  = 2048;

    int visit_to_gv[kInkVisits];
    int gv_to_visit[kNumGlobVisits];
    int gv_to_phys[kNumGlobVisits];

    std::vector<HostPage> host_pages[kNumGlobVisits];
    int n_pos = 0; // highest committed position + 1

    // GPU trailing exact FP8 ring (single slab)
    uint8_t* d_ring_slab = nullptr;
    size_t   ring_slab_bytes = 0;
    uint8_t* ring_k[kNumGlobVisits]  = {};
    uint8_t* ring_v[kNumGlobVisits]  = {};
    float*   ring_ks[kNumGlobVisits] = {};
    float*   ring_vs[kNumGlobVisits] = {};

    // Contiguous write staging GPU buffer for D2H into pinned host pages
    uint8_t* d_wr_slab = nullptr;
    uint8_t* wr_k = nullptr; uint8_t* wr_v = nullptr;
    float*   wr_ks = nullptr; float* wr_vs = nullptr;

    // Shared GPU workspace (aliases ping-pong prefill tiles, chunk fitter, and later decode LRU)
    uint8_t* d_ws_slab = nullptr;
    size_t   ws_slab_bytes = 0;
    uint8_t* tile_k[2]  = {};
    uint8_t* tile_v[2]  = {};
    float*   tile_ks[2] = {};
    float*   tile_vs[2] = {};
    float*   d_pf_m = nullptr;
    float*   d_pf_l = nullptr;
    float*   d_pf_o = nullptr;
    float*   d_dec_pm = nullptr;
    float*   d_dec_pl = nullptr;
    float*   d_dec_po = nullptr;

    // Dedicated DMA stream & synchronization events
    cudaStream_t st_dma = nullptr;
    cudaEvent_t  ev_wr_ready = nullptr;
    cudaEvent_t  ev_d2h_done = nullptr;
    cudaEvent_t  ev_h2d[2]       = {};
    cudaEvent_t  ev_tile_done[2] = {};
    bool         d2h_in_flight = false;

    InkKvqStore() {
        for (int v = 0; v < kInkVisits; ++v) visit_to_gv[v] = -1;
        for (int g = 0; g < kNumGlobVisits; ++g) { gv_to_visit[g] = -1; gv_to_phys[g] = -1; }
    }

    ~InkKvqStore() { destroy(); }

    static size_t estimate_vram_bytes(int chunk_max_batch) noexcept {
        const int rcap = (chunk_max_batch <= 1024) ? 2048 : 4096;
        const size_t ring_b = (size_t)kNumGlobVisits * (align256((size_t)rcap * kInkKVHeads * kInkHeadDim) * 2
                                                      + align256((size_t)rcap * kInkKVHeads * sizeof(float)) * 2);
        const size_t wr_b   = align256((size_t)chunk_max_batch * kInkKVHeads * kInkHeadDim) * 2
                            + align256((size_t)chunk_max_batch * kInkKVHeads * sizeof(float)) * 2;
        const size_t pf_ws  = 2 * kHostPageBytes
                            + align256((size_t)chunk_max_batch * kInkHeads * sizeof(float)) * 2
                            + align256((size_t)chunk_max_batch * kInkHeads * kInkHeadDim * sizeof(float))
                            + align256((size_t)32 * kInkHeads * kKvqDecSplits * (kInkHeadDim + 2) * sizeof(float));
        const size_t fit_ws = InkKvqFitWorkspace::required_bytes(kKvqChunkRows, kKvqG);
        return ring_b + wr_b + std::max(pf_ws, fit_ws);
    }

    bool init(int ctx, int chunk_max_batch, const std::vector<int>& is_swa_phys) {
        destroy();
        max_ctx   = std::max(256, ctx);
        max_batch = std::max(64, chunk_max_batch);
        ring_cap  = (max_batch <= 1024) ? 2048 : 4096;

        int gv = 0;
        for (int v = 0; v < kInkVisits; ++v) {
            const int ip = ink_visit_phys(v);
            if (ip < (int)is_swa_phys.size() && !is_swa_phys[ip]) {
                if (gv >= kNumGlobVisits) return false;
                visit_to_gv[v] = gv;
                gv_to_visit[gv] = v;
                gv_to_phys[gv] = ip;
                ++gv;
            } else {
                visit_to_gv[v] = -1;
            }
        }
        if (gv != kNumGlobVisits) return false;

        // 1. Trailing GPU exact FP8 ring slab
        const size_t rk_b  = align256((size_t)ring_cap * kInkKVHeads * kInkHeadDim);
        const size_t rsc_b = align256((size_t)ring_cap * kInkKVHeads * sizeof(float));
        ring_slab_bytes = (size_t)kNumGlobVisits * (rk_b * 2 + rsc_b * 2);
        INK_CK(cudaMalloc(&d_ring_slab, ring_slab_bytes));
        size_t off = 0;
        for (int g = 0; g < kNumGlobVisits; ++g) {
            ring_k[g]  = d_ring_slab + off; off += rk_b;
            ring_v[g]  = d_ring_slab + off; off += rk_b;
            ring_ks[g] = reinterpret_cast<float*>(d_ring_slab + off); off += rsc_b;
            ring_vs[g] = reinterpret_cast<float*>(d_ring_slab + off); off += rsc_b;
        }

        // 2. Write staging buffer
        const size_t wk_b  = align256((size_t)max_batch * kInkKVHeads * kInkHeadDim);
        const size_t wsc_b = align256((size_t)max_batch * kInkKVHeads * sizeof(float));
        INK_CK(cudaMalloc(&d_wr_slab, wk_b * 2 + wsc_b * 2));
        off = 0;
        wr_k  = d_wr_slab + off; off += wk_b;
        wr_v  = d_wr_slab + off; off += wk_b;
        wr_ks = reinterpret_cast<float*>(d_wr_slab + off); off += wsc_b;
        wr_vs = reinterpret_cast<float*>(d_wr_slab + off); off += wsc_b;

        // 3. Shared GPU workspace (prefill ping-pong tiles + accumulators, aliased with fit workspace)
        const size_t pf_m_b  = align256((size_t)max_batch * kInkHeads * sizeof(float));
        const size_t pf_o_b  = align256((size_t)max_batch * kInkHeads * kInkHeadDim * sizeof(float));
        const size_t dec_m_b = align256((size_t)32 * kInkHeads * kKvqDecSplits * sizeof(float));
        const size_t dec_o_b = align256((size_t)32 * kInkHeads * kKvqDecSplits * kInkHeadDim * sizeof(float));
        const size_t pf_ws   = 2 * kHostPageBytes + pf_m_b * 2 + pf_o_b + dec_m_b * 2 + dec_o_b;
        const size_t fit_ws  = InkKvqFitWorkspace::required_bytes(kKvqChunkRows, kKvqG);
        ws_slab_bytes = std::max(pf_ws, fit_ws);
        INK_CK(cudaMalloc(&d_ws_slab, ws_slab_bytes));

        off = 0;
        for (int b = 0; b < 2; ++b) {
            tile_k[b]  = d_ws_slab + off; off += align256(kTileKBytes);
            tile_v[b]  = d_ws_slab + off; off += align256(kTileKBytes);
            tile_ks[b] = reinterpret_cast<float*>(d_ws_slab + off); off += align256(kTileScBytes);
            tile_vs[b] = reinterpret_cast<float*>(d_ws_slab + off); off += align256(kTileScBytes);
        }
        d_pf_m   = reinterpret_cast<float*>(d_ws_slab + off); off += pf_m_b;
        d_pf_l   = reinterpret_cast<float*>(d_ws_slab + off); off += pf_m_b;
        d_pf_o   = reinterpret_cast<float*>(d_ws_slab + off); off += pf_o_b;
        d_dec_pm = reinterpret_cast<float*>(d_ws_slab + off); off += dec_m_b;
        d_dec_pl = reinterpret_cast<float*>(d_ws_slab + off); off += dec_m_b;
        d_dec_po = reinterpret_cast<float*>(d_ws_slab + off); off += dec_o_b;

        // 4. Dedicated DMA stream & events
        INK_CK(cudaStreamCreateWithFlags(&st_dma, cudaStreamNonBlocking));
        INK_CK(cudaEventCreateWithFlags(&ev_wr_ready, cudaEventDisableTiming));
        INK_CK(cudaEventCreateWithFlags(&ev_d2h_done, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            INK_CK(cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming));
            INK_CK(cudaEventCreateWithFlags(&ev_tile_done[b], cudaEventDisableTiming));
        }

        enabled = true;
        n_pos = 0;
        d2h_in_flight = false;
        std::fprintf(stderr,
            "[InkKVQ] initialized: 8 global visits, max_ctx=%d, ring_cap=%d (%.1f MiB), shared_ws=%.1f MiB, total_fixed=%.1f MiB (0 B/tok PP VRAM)\n",
            max_ctx, ring_cap, (double)ring_slab_bytes / 1048576.0, (double)ws_slab_bytes / 1048576.0,
            (double)(ring_slab_bytes + ws_slab_bytes + wk_b * 2 + wsc_b * 2) / 1048576.0);
        return true;
    }

    void destroy() {
        if (st_dma) { cudaStreamSynchronize(st_dma); cudaStreamDestroy(st_dma); st_dma = nullptr; }
        if (ev_wr_ready) { cudaEventDestroy(ev_wr_ready); ev_wr_ready = nullptr; }
        if (ev_d2h_done) { cudaEventDestroy(ev_d2h_done); ev_d2h_done = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (ev_h2d[b]) { cudaEventDestroy(ev_h2d[b]); ev_h2d[b] = nullptr; }
            if (ev_tile_done[b]) { cudaEventDestroy(ev_tile_done[b]); ev_tile_done[b] = nullptr; }
        }
        if (d_ring_slab) { cudaFree(d_ring_slab); d_ring_slab = nullptr; }
        if (d_wr_slab)   { cudaFree(d_wr_slab);   d_wr_slab   = nullptr; }
        if (d_ws_slab)   { cudaFree(d_ws_slab);   d_ws_slab   = nullptr; }
        for (int g = 0; g < kNumGlobVisits; ++g) {
            for (auto& pg : host_pages[g]) {
                if (pg.raw) cudaFreeHost(pg.raw);
            }
            host_pages[g].clear();
        }
        enabled = false;
        n_pos = 0;
        d2h_in_flight = false;
    }

    void reset_seq() {
        if (!enabled) return;
        if (st_dma) cudaStreamSynchronize(st_dma);
        n_pos = 0;
        d2h_in_flight = false;
    }

    bool ensure_host_pages(int gv, int upto_pos) {
        if (upto_pos <= 0) return true;
        const int need = (upto_pos + kKvqChunkRows - 1) / kKvqChunkRows;
        auto& vec = host_pages[gv];
        while ((int)vec.size() < need) {
            HostPage pg{};
            cudaError_t e = cudaHostAlloc(&pg.raw, kHostPageBytes, cudaHostAllocPortable);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[InkKVQ] cudaHostAlloc(%.1f MiB) failed: %s\n",
                             (double)kHostPageBytes / 1048576.0, cudaGetErrorString(e));
                return false;
            }
            size_t off = 0;
            pg.k_f8 = pg.raw + off; off += align256(kTileKBytes);
            pg.v_f8 = pg.raw + off; off += align256(kTileKBytes);
            pg.k_sc = reinterpret_cast<float*>(pg.raw + off); off += align256(kTileScBytes);
            pg.v_sc = reinterpret_cast<float*>(pg.raw + off); off += align256(kTileScBytes);
            vec.push_back(pg);
        }
        return true;
    }

    void enqueue_stage_d2h(int gv, int p0, int M, cudaStream_t st) {
        ensure_host_pages(gv, p0 + M);
        INK_CK(cudaEventRecord(ev_wr_ready, st));
        INK_CK(cudaStreamWaitEvent(st_dma, ev_wr_ready, 0));
        int done = 0;
        while (done < M) {
            const int cur_p = p0 + done;
            const int pg_i  = cur_p / kKvqChunkRows;
            const int pg_o  = cur_p % kKvqChunkRows;
            const int len   = std::min(M - done, kKvqChunkRows - pg_o);
            const HostPage& pg = host_pages[gv][pg_i];
            const size_t k_off_dst = (size_t)pg_o * kInkKVHeads * kInkHeadDim;
            const size_t k_off_src = (size_t)done * kInkKVHeads * kInkHeadDim;
            const size_t k_bytes   = (size_t)len  * kInkKVHeads * kInkHeadDim;
            const size_t s_off_dst = (size_t)pg_o * kInkKVHeads;
            const size_t s_off_src = (size_t)done * kInkKVHeads;
            const size_t s_bytes   = (size_t)len  * kInkKVHeads * sizeof(float);
            INK_CK(cudaMemcpyAsync(pg.k_f8 + k_off_dst, wr_k  + k_off_src, k_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.v_f8 + k_off_dst, wr_v  + k_off_src, k_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.k_sc + s_off_dst, wr_ks + s_off_src, s_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.v_sc + s_off_dst, wr_vs + s_off_src, s_bytes, cudaMemcpyDeviceToHost, st_dma));
            done += len;
        }
        INK_CK(cudaEventRecord(ev_d2h_done, st_dma));
        d2h_in_flight = true;
    }

    void write_kv_batch(int visit, const float* d_k, const float* d_v, int p0, int M, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        if (gv < 0 || M <= 0) return;
        if (d2h_in_flight) {
            INK_CK(cudaStreamWaitEvent(st, ev_d2h_done, 0));
        }
        k_kvq_write_ring_and_stage<<<dim3(kInkKVHeads, M), 128, 0, st>>>(
            d_k, d_v, p0, M, ring_cap,
            ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv],
            wr_k, wr_v, wr_ks, wr_vs);
        enqueue_stage_d2h(gv, p0, M, st);
        if (p0 + M > n_pos) n_pos = p0 + M;
    }

    void commit_tree(
        const float* d_stage_k, const float* d_stage_v, const int32_t* d_acc_path,
        int anchor_pos, int n_emit, int tree_cap, cudaStream_t st) {
        if (!enabled || n_emit <= 0) return;
        for (int gv = 0; gv < kNumGlobVisits; ++gv) {
            const int v = gv_to_visit[gv];
            if (d2h_in_flight) {
                INK_CK(cudaStreamWaitEvent(st, ev_d2h_done, 0));
            }
            k_kvq_commit_tree_visit<<<dim3(kInkKVHeads, n_emit), 128, 0, st>>>(
                d_stage_k + (size_t)v * tree_cap * kInkKVDim,
                d_stage_v + (size_t)v * tree_cap * kInkKVDim,
                d_acc_path, anchor_pos, n_emit, ring_cap,
                ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv],
                wr_k, wr_v, wr_ks, wr_vs);
            enqueue_stage_d2h(gv, anchor_pos, n_emit, st);
        }
        if (anchor_pos + n_emit > n_pos) n_pos = anchor_pos + n_emit;
    }

    void enqueue_tile_h2d(int gv, int k_pos0, int len, int buf_idx) {
        const int pg_i = k_pos0 / kKvqChunkRows;
        const int pg_o = k_pos0 % kKvqChunkRows;
        const HostPage& pg = host_pages[gv][pg_i];
        const size_t k_off   = (size_t)pg_o * kInkKVHeads * kInkHeadDim;
        const size_t k_bytes = (size_t)len  * kInkKVHeads * kInkHeadDim;
        const size_t s_off   = (size_t)pg_o * kInkKVHeads;
        const size_t s_bytes = (size_t)len  * kInkKVHeads * sizeof(float);
        INK_CK(cudaMemcpyAsync(tile_k[buf_idx],  pg.k_f8 + k_off, k_bytes, cudaMemcpyHostToDevice, st_dma));
        INK_CK(cudaMemcpyAsync(tile_v[buf_idx],  pg.v_f8 + k_off, k_bytes, cudaMemcpyHostToDevice, st_dma));
        INK_CK(cudaMemcpyAsync(tile_ks[buf_idx], pg.k_sc + s_off, s_bytes, cudaMemcpyHostToDevice, st_dma));
        INK_CK(cudaMemcpyAsync(tile_vs[buf_idx], pg.v_sc + s_off, s_bytes, cudaMemcpyHostToDevice, st_dma));
        INK_CK(cudaEventRecord(ev_h2d[buf_idx], st_dma));
    }

    // Tiled FlashAttention-2 prefill over pinned host pages + final GPU ring tile (0 B/tok VRAM!)
    void prefill_attn(
        int visit, const void* d_q, const void* d_r, const __half2* rel_proj_T,
        const float* d_sinks, const void* d_gate, int p0, int M, bool bf16_io,
        float* d_attn_out, float* d_amax_out, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        const int total_k = p0 + M;
        const int ring_lo = std::max(0, total_k - ring_cap);
        const dim3 gpf(kInkHeads, (M + 63) / 64);

        auto launch_tile = [&](const uint8_t* kf, const uint8_t* vf, const float* ks, const float* vs,
                               int kpos0, int klen, int rcap, bool is_first, bool is_last) {
            if (bf16_io) {
                k_kvq_flash_pf_tile<true><<<gpf, 128, 0, st>>>(
                    d_q, d_r, rel_proj_T, d_sinks, d_gate, kf, vf, ks, vs,
                    kpos0, klen, rcap, p0, M, is_first, is_last,
                    d_pf_m, d_pf_l, d_pf_o, d_attn_out, is_last ? d_amax_out : nullptr);
            } else {
                k_kvq_flash_pf_tile<false><<<gpf, 128, 0, st>>>(
                    d_q, d_r, rel_proj_T, d_sinks, d_gate, kf, vf, ks, vs,
                    kpos0, klen, rcap, p0, M, is_first, is_last,
                    d_pf_m, d_pf_l, d_pf_o, d_attn_out, is_last ? d_amax_out : nullptr);
            }
        };

        if (ring_lo == 0) {
            launch_tile(ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv], 0, total_k, ring_cap, true, true);
            return;
        }

        // Build list of page-aligned host tiles covering [0, ring_lo)
        struct TileSpan { int pos0; int len; };
        std::vector<TileSpan> tiles;
        tiles.reserve((ring_lo + kKvqChunkRows - 1) / kKvqChunkRows);
        for (int t = 0; t < ring_lo;) {
            const int pg_o = t % kKvqChunkRows;
            const int len  = std::min(kKvqChunkRows - pg_o, ring_lo - t);
            tiles.push_back({ t, len });
            t += len;
        }

        // Issue first tile H2D on st_dma (in-order after any prior D2H on st_dma!)
        enqueue_tile_h2d(gv, tiles[0].pos0, tiles[0].len, 0);
        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const int b  = (int)(ti & 1u);
            const int nb = b ^ 1;
            if (ti + 1 < tiles.size()) {
                if (ti >= 1) INK_CK(cudaStreamWaitEvent(st_dma, ev_tile_done[nb], 0));
                enqueue_tile_h2d(gv, tiles[ti + 1].pos0, tiles[ti + 1].len, nb);
            }
            INK_CK(cudaStreamWaitEvent(st, ev_h2d[b], 0));
            launch_tile(tile_k[b], tile_v[b], tile_ks[b], tile_vs[b],
                        tiles[ti].pos0, tiles[ti].len, 0, ti == 0, false);
            INK_CK(cudaEventRecord(ev_tile_done[b], st));
        }

        // Final tile: [ring_lo, total_k) directly from GPU ring
        launch_tile(ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv],
                    ring_lo, total_k - ring_lo, ring_cap, false, true);
    }

    // Step-2 exact host-tiled decode / tree-verify fallback (M <= 16, mode == 0/1/2)
    void exact_decode_attn(
        int visit, const float* d_q, const float* d_rel_table, const float* d_sinks, const float* d_gate,
        const int32_t* d_pos, int p0_val, int cur_max_pos, int M, int mode,
        const float* d_tree_k, const float* d_tree_v, const uint8_t* d_tree_anc, int tree_anc_stride,
        float* d_attn_out, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        const bool is_tree = (mode == 2);
        const int total_k = is_tree ? p0_val : (cur_max_pos + 1);
        const int ring_lo = std::max(0, total_k - ring_cap);
        const dim3 gsp(kInkKVHeads, kKvqDecSplits, M);
        const dim3 gmg(kInkHeads, M);

        auto run_one_tile = [&](const uint8_t* kf, const uint8_t* vf, const float* ks, const float* vs,
                                int kpos0, int klen, int rcap, bool is_first, bool is_last) {
            k_kvq_exact_decode_split<<<gsp, 128, 0, st>>>(
                d_q, d_rel_table, kf, vf, ks, vs, d_pos,
                kpos0, klen, rcap,
                (is_last && is_tree) ? d_tree_k : nullptr,
                (is_last && is_tree) ? d_tree_v : nullptr,
                (is_last && is_tree) ? d_tree_anc : nullptr,
                tree_anc_stride, p0_val,
                d_dec_pm, d_dec_pl, d_dec_po, M);
            k_kvq_exact_decode_accum<<<gmg, 128, 0, st>>>(
                d_dec_pm, d_dec_pl, d_dec_po, d_sinks, d_gate,
                d_pf_m, d_pf_l, d_pf_o, d_attn_out, M, is_first, is_last);
        };

        if (ring_lo == 0) {
            run_one_tile(ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv], 0, total_k, ring_cap, true, true);
            return;
        }

        struct TileSpan { int pos0; int len; };
        std::vector<TileSpan> tiles;
        for (int t = 0; t < ring_lo;) {
            const int pg_o = t % kKvqChunkRows;
            const int len  = std::min(kKvqChunkRows - pg_o, ring_lo - t);
            tiles.push_back({ t, len });
            t += len;
        }

        enqueue_tile_h2d(gv, tiles[0].pos0, tiles[0].len, 0);
        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const int b  = (int)(ti & 1u);
            const int nb = b ^ 1;
            if (ti + 1 < tiles.size()) {
                if (ti >= 1) INK_CK(cudaStreamWaitEvent(st_dma, ev_tile_done[nb], 0));
                enqueue_tile_h2d(gv, tiles[ti + 1].pos0, tiles[ti + 1].len, nb);
            }
            INK_CK(cudaStreamWaitEvent(st, ev_h2d[b], 0));
            run_one_tile(tile_k[b], tile_v[b], tile_ks[b], tile_vs[b],
                         tiles[ti].pos0, tiles[ti].len, 0, ti == 0, false);
            INK_CK(cudaEventRecord(ev_tile_done[b], st));
        }

        run_one_tile(ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv],
                     ring_lo, total_k - ring_lo, ring_cap, false, true);
    }
};

} // namespace strata::ink::kvq
