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
#include "ink_kvq_attn.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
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

// Graph-capturable write into GPU trailing ring ONLY (reads d_pos[m] from device, zero st_dma D2H!)
// Grid: (8 kv_heads, M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_write_ring_dpos(
    const float*   __restrict__ k_in,     // [M, 8, 128]
    const float*   __restrict__ v_in,     // [M, 8, 128]
    const int32_t* __restrict__ pos_arr,  // [M]
    int M, int ring_cap,
    uint8_t* __restrict__ ring_k,  uint8_t* __restrict__ ring_v,
    float*   __restrict__ ring_ks, float*   __restrict__ ring_vs) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..7
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= kInkKVHeads) return;

    const int pos = pos_arr[m];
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
    ring_k[rh * kInkHeadDim + d] = qk.__x;
    ring_v[rh * kInkHeadDim + d] = qv.__x;
    if (d == 0) {
        ring_ks[rh] = sck;
        ring_vs[rh] = scv;
    }
}

// Commit accepted tree path from d_stage_k/v[visit * tree_cap] into GPU ring ONLY (deferred bulk flush to host_pages!)
// Grid: (8 kv_heads, n_emit), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_commit_tree_visit(
    const float* __restrict__ stage_k_v, // [tree_cap, 8, 128]
    const float* __restrict__ stage_v_v, // [tree_cap, 8, 128]
    const int32_t* __restrict__ acc_path,
    int anchor_pos, int n_emit, int ring_cap,
    uint8_t* __restrict__ ring_k,  uint8_t* __restrict__ ring_v,
    float*   __restrict__ ring_ks, float*   __restrict__ ring_vs) {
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
    ring_k[rh * kInkHeadDim + d] = qk.__x;
    ring_v[rh * kInkHeadDim + d] = qv.__x;
    if (d == 0) {
        ring_ks[rh] = sck;
        ring_vs[rh] = scv;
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
// 3b. KVQ Metric Accumulation, Resident Scatter & Tail+Sink+Gate Merge Kernels
// ============================================================================

// Pack d_q [M, 24, 128] -> q_pack [8, 3*M, 128] for batched M_K = Q^T Q accumulation
// Grid: (8, 3*M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_pack_q_for_gram(
    const float* __restrict__ q,      // [M, 24, 128]
    float*       __restrict__ q_pack, // [8, 3*M, 128]
    int m0, int n_m) {
    const int g = blockIdx.x;
    const int row = blockIdx.y; // 0 .. 3*n_m - 1
    const int d = threadIdx.x;
    if (g >= kKvqG || row >= 3 * n_m) return;
    const int m = m0 + (row / 3);
    const int h = g * 3 + (row % 3);
    q_pack[((size_t)g * (3 * n_m) + row) * kKvqD + d] = q[((size_t)m * kKvqHeads + h) * kKvqD + d];
}

// Fused M=1 metric accumulation: updates d_qgram[8, 128, 128] += sum_{r=0..2} q_r q_r^T
// and d_gsum[24, 128] += sigmoid(gate) in ONE 32-block kernel (zero cuBLAS, zero d_ws_slab!)
// Grid: (8 kv_heads, 4 row_tiles), Block: 128 (coalesced column writes)
static __global__ void __launch_bounds__(128) k_kvq_accum_stats_m1(
    const float* __restrict__ q,      // [24, 128]
    const float* __restrict__ gate,   // [24, 128] (nullable)
    float*       __restrict__ qgram,  // [8, 128, 128]
    float*       __restrict__ gsum) { // [24, 128]
    const int g    = blockIdx.x;
    const int tile = blockIdx.y; // 0..3 -> rows [tile*32 .. tile*32+31]
    const int j    = threadIdx.x; // 0..127
    if (g >= kKvqG) return;

    __shared__ float sq[3][kKvqD];
    const int h0 = g * kKvqRep;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        sq[r][j] = q[(size_t)(h0 + r) * kKvqD + j];
    }
    if (tile == 0 && gate) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float gv = gate[(size_t)(h0 + r) * kKvqD + j];
            gsum[(size_t)(h0 + r) * kKvqD + j] += 1.0f / (1.0f + __expf(-gv));
        }
    }
    __syncthreads();

    const float qj0 = sq[0][j], qj1 = sq[1][j], qj2 = sq[2][j];
    const int i0 = tile * 32;
    float* base = qgram + ((size_t)g * kKvqD + i0) * kKvqD + j;
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        const int i = i0 + k;
        base[(size_t)k * kKvqD] = fmaf(sq[2][i], qj2, fmaf(sq[1][i], qj1, fmaf(sq[0][i], qj0, base[(size_t)k * kKvqD])));
    }
}

// Accumulate sum_m sigmoid(gate[m, h, d]) into gsum [24, 128]
// Grid: 24, Block: 128
static __global__ void __launch_bounds__(128) k_kvq_accum_gsum(
    const float* __restrict__ gate, // [M, 24, 128]
    float*       __restrict__ gsum, // [24, 128]
    int m0, int n_m) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= kKvqHeads) return;
    float s = 0.0f;
    for (int i = 0; i < n_m; ++i) {
        const float gv = gate[((size_t)(m0 + i) * kKvqHeads + h) * kKvqD + d];
        s += 1.0f / (1.0f + __expf(-gv));
    }
    gsum[(size_t)h * kKvqD + d] += s;
}

// Q-only L2 clip + global log-length tau for Lead-2 early lookahead query projection
// Grid: (24, M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_q_clip_tau(
    float* __restrict__ q,                 // [M, 24, 128]
    const float* __restrict__ q_scale,     // [128] or [24, 128]
    int q_scale_elems,
    const int32_t* __restrict__ pos_arr,   // [M]
    int M) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= kInkHeads || m >= M) return;

    const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
    const float tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));

    __shared__ float sh[8];
    float* qp = q + ((size_t)m * kInkHeads + h) * kInkHeadDim;
    float val = qp[tid];
    if (q_scale) {
        const int si = (q_scale_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
        val *= q_scale[si];
    }
    const float ss = block_sum(val * val, sh);
    const float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f)) * tau;
    qp[tid] = val * factor;
}

// Flat packed resident miss record (288 bytes, 16-byte aligned) -> zero-copy UVA mapped scatter + in-kernel ridx update!
struct alignas(16) KvqMissRow {
    uint8_t k[kKvqD];
    uint8_t v[kKvqD];
    float   ks;
    float   vs;
    int32_t g;
    int32_t sl;
    int32_t row;
    int32_t _pad[3];
};

// Scatter flat packed missing rows from UVA-mapped pinned host buffer into d_res_*[gv] + d_ridx[gv]
// Grid: (tot_miss + 3) / 4, Block: 128 (4 warps/block, 1 warp/row, 16-byte coalesced uint4 PCIe loads)
static __global__ void __launch_bounds__(128) k_kvq_scatter_res_flat(
    const KvqMissRow* __restrict__ misses,
    int tot_miss, int res_cap,
    uint8_t* __restrict__ res_k,   // [8, res_cap, 128]
    uint8_t* __restrict__ res_v,   // [8, res_cap, 128]
    float*   __restrict__ res_ks,  // [8, res_cap]
    float*   __restrict__ res_vs,  // [8, res_cap]
    int32_t* __restrict__ ridx) {  // [8, res_cap]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i    = (int)blockIdx.x * 4 + warp;
    if (i >= tot_miss) return;
    const KvqMissRow& mr = misses[i];
    const size_t dst_h = (size_t)mr.g * res_cap + mr.sl;
    if (lane < 8) {
        reinterpret_cast<uint4*>(res_k + dst_h * kKvqD)[lane] = reinterpret_cast<const uint4*>(mr.k)[lane];
    } else if (lane < 16) {
        const int j = lane - 8;
        reinterpret_cast<uint4*>(res_v + dst_h * kKvqD)[j] = reinterpret_cast<const uint4*>(mr.v)[j];
    } else if (lane == 16) {
        res_ks[dst_h] = mr.ks;
        res_vs[dst_h] = mr.vs;
        ridx[dst_h]   = mr.row;
    }
}

// Merge coarse+resident (o_c [M,24,128], l_c [M,24] natural-log LSE) + tail exact splits (part_m, part_l, part_o)
// + per-query attention sink + sigmoid(gate_attn) -> out [M, 24, 128]!
// Grid: (24, M), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_merge_coarse_tail_sink_gate(
    const float* __restrict__ o_c,        // [M, 24, 128]
    const float* __restrict__ l_c,        // [M, 24] natural-log LSE (-INFINITY if empty)
    const float* __restrict__ part_m,     // [M, 24, kKvqDecSplits]
    const float* __restrict__ part_l,     // [M, 24, kKvqDecSplits]
    const float* __restrict__ part_o,     // [M, 24, kKvqDecSplits, 128]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float*       __restrict__ out,        // [M, 24, 128]
    int M) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kInkHeads || m >= M) return;

    const size_t mh = (size_t)m * kInkHeads + h;
    const size_t base_sp = mh * kKvqDecSplits;
    const size_t ob = mh * kInkHeadDim + d;

    const float lc = l_c[mh];
    const float sk = sinks[mh];
    float mn = fmaxf(sk, lc);
    for (int s = 0; s < kKvqDecSplits; ++s) {
        if (part_l[base_sp + s] > 0.0f) mn = fmaxf(mn, part_m[base_sp + s]);
    }

    float lt = __expf(sk - mn);
    float ao = 0.0f;
    if (lc > -1e29f) {
        const float wc = __expf(lc - mn);
        lt += wc;
        ao = fmaf(o_c[ob], wc, ao);
    }
    for (int s = 0; s < kKvqDecSplits; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base_sp + s] - mn);
            lt += ls * w;
            ao = fmaf(part_o[(base_sp + s) * kInkHeadDim + d], w, ao);
        }
    }
    float val = ao / lt;
    if (gate_attn) val *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = val;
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

    struct HostCodedChunk {
        uint8_t*  raw  = nullptr; // single pinned allocation (~3.27 MiB)
        uint32_t* kc   = nullptr; // [8, 8192, 8]
        uint32_t* vc   = nullptr; // [8, 8192, 4]
        int8_t*   tinv = nullptr; // [16, 128, 128]
        float*    taux = nullptr; // [16, 3, 128]
        int       n_rows_fitted = 0;
    };

    struct HeadLru {
        std::vector<int32_t>  slot_to_row; // [res_cap], -1 = empty
        std::vector<uint64_t> slot_age;    // [res_cap]
        std::vector<int16_t>  row_to_slot; // [max_ctx], -1 = not resident (O(1) flat lookup!)
        std::vector<int16_t>  lru_prev;    // [res_cap] doubly-linked list (head = MRU, tail = LRU)
        std::vector<int16_t>  lru_next;    // [res_cap]
        int16_t               lru_head = -1;
        int16_t               lru_tail = -1;
        int                   first_free = 0;
        int                   cap_limit  = 0;
        uint64_t              tick = 0;

        void reset(int cap, int ctx_cap, int n_sink = 4) {
            slot_to_row.assign(cap, -1);
            slot_age.assign(cap, 0);
            row_to_slot.assign(std::max(1, ctx_cap), (int16_t)-1);
            lru_prev.assign(cap, (int16_t)-1);
            lru_next.assign(cap, (int16_t)-1);
            lru_head = -1;
            lru_tail = -1;
            first_free = n_sink;
            cap_limit = cap;
            tick = 0;
        }

        void push_front(int sl) {
            lru_prev[sl] = -1;
            lru_next[sl] = lru_head;
            if (lru_head >= 0) lru_prev[lru_head] = (int16_t)sl;
            else               lru_tail = (int16_t)sl;
            lru_head = (int16_t)sl;
        }

        void move_to_front(int sl) {
            if (sl == lru_head) return;
            const int16_t p = lru_prev[sl];
            const int16_t n = lru_next[sl];
            if (p >= 0) lru_next[p] = n;
            if (n >= 0) lru_prev[n] = p;
            else        lru_tail = p;
            push_front(sl);
        }

        int alloc_or_evict(uint64_t now) {
            if (first_free < cap_limit) {
                const int sl = first_free++;
                push_front(sl);
                return sl;
            }
            int cand = lru_tail;
            while (cand >= 0 && slot_age[cand] >= now) {
                cand = lru_prev[cand];
            }
            if (cand >= 0) move_to_front(cand);
            return cand;
        }
    };

    static constexpr int kRelKeep     = 1024; // trailing exact rows for relative bias
    static constexpr int kMinRemRows  = 512;  // min partial chunk rows to fit at settle
    static constexpr int kNSink       = 4;    // permanently pinned attention sinks [0..3]
    static constexpr int kDefaultRcap = 4096; // evictable resident LRU slots per (visit, kv_head)
    static constexpr int kPrefetchN   = 1024; // top-K rows prefetched per (visit, kv_head)

    static constexpr size_t align256(size_t x) noexcept { return kvq_align256(x); }
    static constexpr size_t kTileKBytes  = (size_t)kKvqChunkRows * kInkKVHeads * kInkHeadDim; // 8 MiB
    static constexpr size_t kTileScBytes = (size_t)kKvqChunkRows * kInkKVHeads * sizeof(float); // 256 KiB
    static constexpr size_t kHostPageBytes =
        kvq_align256(kTileKBytes) * 2 + kvq_align256(kTileScBytes) * 2; // 16.5 MiB

    static constexpr size_t kCodedKcBytes   = (size_t)kKvqG * kKvqChunkRows * kKvqWordsK * sizeof(uint32_t); // 2 MiB
    static constexpr size_t kCodedVcBytes   = (size_t)kKvqG * kKvqChunkRows * kKvqWordsV * sizeof(uint32_t); // 1 MiB
    static constexpr size_t kCodedTinvBytes = (size_t)16 * kKvqD * kKvqD;                                    // 256 KiB
    static constexpr size_t kCodedTauxBytes = (size_t)16 * 3 * kKvqD * sizeof(float);                        // 24 KiB
    static constexpr size_t kHostCodedBytes =
        kvq_align256(kCodedKcBytes) + kvq_align256(kCodedVcBytes) + kvq_align256(kCodedTinvBytes) + kvq_align256(kCodedTauxBytes);

    bool enabled = false;
    bool exact_fallback_only = false; // STRATA_INK_KVQ_EXACT=1 diagnostic
    int max_ctx   = 0;
    int max_batch = 0;
    int ring_cap  = 2048;
    int res_cap   = kNSink + kDefaultRcap; // 4100
    int n_sm      = 128;

    int visit_to_gv[kInkVisits];
    int gv_to_visit[kNumGlobVisits];
    int gv_to_phys[kNumGlobVisits];
    int gv_to_phys_idx[kNumGlobVisits]; // 0..3 (maps 8 global visits -> 4 unique physical global layers)

    std::vector<HostPage>       host_pages[kNumGlobVisits];
    std::vector<HostCodedChunk> coded_host[kNumGlobVisits];
    int n_pos    = 0; // highest committed position + 1
    int n_coarse = 0; // rows [0, n_coarse) are coded & uploaded for decode
    int host_synced_pos[kNumGlobVisits] = {}; // [0..host_synced_pos[gv]) already flushed into host_pages[gv]

    // Static Wo^T Wo grams for the 4 physical global layers: [4][24][128*128]
    std::vector<float> wo_gram[4];
    bool wo_gram_ready = false;

    // Open-chunk metric accumulators (on GPU: 4.1 MiB total across 8 visits)
    float* d_qgram_slab = nullptr;
    float* d_qgram[kNumGlobVisits] = {}; // [8, 128, 128]
    float* d_gsum[kNumGlobVisits]  = {}; // [24, 128]
    int    open_chunk_idx[kNumGlobVisits] = {};
    int    open_stat_n[kNumGlobVisits]    = {};

    // Saved host metric stats per chunk (for full chunks completed during prefill & partial settle)
    std::vector<std::vector<float>> saved_qgram[kNumGlobVisits]; // [chunk][8*128*128]
    std::vector<std::vector<float>> saved_gsum[kNumGlobVisits];  // [chunk][24*128]
    std::vector<int>                saved_stat_n[kNumGlobVisits];

    // GPU codes + tables (allocated at settle, freed on reset/prefill-free-codes -> 0 B/tok in PP!)
    uint8_t*  d_codes_slab = nullptr;
    size_t    codes_slab_bytes = 0;
    int       dev_chunk_cap = 0;
    uint32_t* d_kc[kNumGlobVisits]   = {}; // [dev_chunk_cap, 8, 8192, 8]
    uint32_t* d_vc[kNumGlobVisits]   = {}; // [dev_chunk_cap, 8, 8192, 4]
    int8_t*   d_tinv[kNumGlobVisits] = {}; // [dev_chunk_cap, 16, 128, 128]
    float*    d_taux[kNumGlobVisits] = {}; // [dev_chunk_cap, 16, 3, 128]
    int       dev_chunks_uploaded = 0;

    // Resident exact FP8 LRU cache on GPU (allocated lazily on decode, ~72 MiB)
    uint8_t* d_res_slab = nullptr;
    size_t   res_slab_bytes = 0;
    uint8_t* d_res_k[kNumGlobVisits]  = {}; // [8, res_cap, 128]
    uint8_t* d_res_v[kNumGlobVisits]  = {}; // [8, res_cap, 128]
    float*   d_res_ks[kNumGlobVisits] = {}; // [8, res_cap]
    float*   d_res_vs[kNumGlobVisits] = {}; // [8, res_cap]
    int32_t* d_ridx[kNumGlobVisits]   = {}; // [8, res_cap]

    // Resident gather/scatter staging (UVA-mapped double-buffered host miss buffer + device top-K output)
    uint8_t*    d_stg_res_slab = nullptr;
    int32_t*    d_top_ids  = nullptr;
    float*      d_kvq_o    = nullptr;
    float*      d_kvq_l    = nullptr;
    uint8_t*    h_stg_res_slab = nullptr;
    KvqMissRow* h_miss_buf[2]     = {}; // [2][8 * kPrefetchN], UVA mapped!
    KvqMissRow* h_miss_buf_dev[2] = {}; // GPU device pointers to h_miss_buf[2]
    int32_t*    h_top_ids  = nullptr;

    HeadLru lru[kNumGlobVisits][kKvqG];
    bool    sinks_loaded[kNumGlobVisits] = {};

    // Lead-2 async prefetch state & persistent background CPU worker (zero main-stream sync!)
    bool          lead2_enabled = true; // STRATA_INK_KVQ_LEAD2=0 disables lookahead (uses exact q)
    cudaEvent_t   ev_top_ready  = nullptr;
    cudaEvent_t   ev_top_d2h    = nullptr;
    std::thread             pf_worker;
    std::mutex              pf_mtx;
    std::condition_variable pf_cv;
    bool                    pf_stop     = false;
    bool                    pf_has_job  = false;
    bool                    pf_job_done = false;
    int                     pf_job_gv   = -1;
    int                     pf_job_K    = 0;
    int                     pf_tot_miss = 0;
    bool                    pf_pending  = false;
    int                     pf_pending_gv = -1;

    // Opt-in KVQ per-op profiler (STRATA_INK_KVQ_PROF=1; works WITH CUDA graphs active!)
    struct KvqStepProf {
        enum Bucket {
            B_SWA = 0, B_EARLY_Q, B_SCORE, B_GLOB_PRE, B_SCATTER,
            B_ATTN_COARSE, B_ATTN_RES, B_ATTN_MCF, B_ATTN_TAIL,
            B_STATS, B_GLOB_POST, B_OUT_NORM, B_COUNT
        };
        struct Span { cudaEvent_t a, b; int bkt; };
        bool on = false;
        int  steps = 0;
        int  warmup = 16;
        int  cur_M = 0;
        int  cur_mode = 0;
        double gpu_ms[B_COUNT] = {};
        double step_gpu_ms = 0.0;
        double step_wall_ms = 0.0;
        double lru_wait_ms = 0.0;
        double lru_cpu_ms = 0.0;
        long long miss_sum = 0;
        long long miss_calls = 0;
        std::vector<cudaEvent_t> pool;
        std::vector<Span> spans;
        size_t used = 0;
        cudaEvent_t ev_step0 = nullptr, ev_step1 = nullptr;
        std::chrono::steady_clock::time_point t_step0;

        cudaEvent_t next_ev() {
            if (used == pool.size()) {
                cudaEvent_t e = nullptr;
                INK_CK(cudaEventCreate(&e));
                pool.push_back(e);
            }
            return pool[used++];
        }
        cudaEvent_t mark_begin(cudaStream_t st) {
            if (!on) return nullptr;
            cudaEvent_t e = next_ev();
            cudaEventRecord(e, st);
            return e;
        }
        void mark_end(cudaEvent_t a, int bkt, cudaStream_t st) {
            if (!on || !a) return;
            cudaEvent_t b = next_ev();
            cudaEventRecord(b, st);
            spans.push_back({a, b, bkt});
        }
        void begin_step(int M, int mode, cudaStream_t st) {
            if (!on) return;
            used = 0;
            spans.clear();
            cur_M = M;
            cur_mode = mode;
            if (!ev_step0) { INK_CK(cudaEventCreate(&ev_step0)); INK_CK(cudaEventCreate(&ev_step1)); }
            t_step0 = std::chrono::steady_clock::now();
            cudaEventRecord(ev_step0, st);
        }
        void end_step(int n_coarse_now, cudaStream_t st) {
            if (!on) return;
            cudaEventRecord(ev_step1, st);
            cudaStreamSynchronize(st);
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
            if (warmup > 0) { --warmup; return; }
            float tot_g = 0.0f;
            cudaEventElapsedTime(&tot_g, ev_step0, ev_step1);
            step_gpu_ms += tot_g;
            step_wall_ms += wall;
            for (const auto& sp : spans) {
                float dt = 0.0f;
                cudaEventElapsedTime(&dt, sp.a, sp.b);
                gpu_ms[sp.bkt] += dt;
            }
            if (++steps % 50 == 0) {
                const double inv = 1.0 / (double)steps;
                double sum_g = 0.0;
                for (int i = 0; i < B_COUNT; ++i) sum_g += gpu_ms[i];
                std::fprintf(stderr,
                    "[KVQ-PROF M=%d mode=%d nc=%d / %d steps] wall=%.2fms gpu=%.2fms (gap=%.2f) | "
                    "swa=%.2f earlyQ=%.2f score=%.2f gPre=%.2f scat=%.2f | "
                    "aCoarse=%.2f aRes=%.2f aMCF=%.2f aTail=%.2f stats=%.2f gPost=%.2f out=%.2f | "
                    "lruWait=%.2fms lruCPU=%.2fms miss=%.1f/visit\n",
                    cur_M, cur_mode, n_coarse_now, steps,
                    step_wall_ms * inv, step_gpu_ms * inv, (step_wall_ms - sum_g) * inv,
                    gpu_ms[B_SWA] * inv, gpu_ms[B_EARLY_Q] * inv, gpu_ms[B_SCORE] * inv,
                    gpu_ms[B_GLOB_PRE] * inv, gpu_ms[B_SCATTER] * inv,
                    gpu_ms[B_ATTN_COARSE] * inv, gpu_ms[B_ATTN_RES] * inv, gpu_ms[B_ATTN_MCF] * inv,
                    gpu_ms[B_ATTN_TAIL] * inv, gpu_ms[B_STATS] * inv, gpu_ms[B_GLOB_POST] * inv,
                    gpu_ms[B_OUT_NORM] * inv,
                    lru_wait_ms * inv, lru_cpu_ms * inv,
                    (miss_calls > 0) ? ((double)miss_sum / (double)miss_calls) : 0.0);
                std::memset(gpu_ms, 0, sizeof(gpu_ms));
                step_gpu_ms = step_wall_ms = lru_wait_ms = lru_cpu_ms = 0.0;
                miss_sum = miss_calls = 0;
                steps = 0;
            }
        }
        void destroy() {
            for (auto e : pool) if (e) cudaEventDestroy(e);
            pool.clear();
            spans.clear();
            if (ev_step0) { cudaEventDestroy(ev_step0); ev_step0 = nullptr; }
            if (ev_step1) { cudaEventDestroy(ev_step1); ev_step1 = nullptr; }
        }
    };
    KvqStepProf prof;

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

    // Shared GPU workspace (aliases ping-pong prefill tiles, chunk fitter, and decode kvq_attn scratch)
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
        for (int g = 0; g < kNumGlobVisits; ++g) { gv_to_visit[g] = -1; gv_to_phys[g] = -1; gv_to_phys_idx[g] = -1; }
    }

    ~InkKvqStore() { destroy(); }

    static size_t fit_ws_total_bytes() noexcept {
        return align256(InkKvqFitWorkspace::required_bytes(kKvqChunkRows, kKvqG))
             + align256(kTileKBytes) + align256(kTileScBytes)
             + align256((size_t)kKvqG * kKvqD * kKvqD * sizeof(float))
             + align256(kCodedTinvBytes) + align256(kCodedTauxBytes) + align256(kCodedKcBytes);
    }

    static size_t estimate_vram_bytes(int chunk_max_batch, int ctx = 131072, int dec_max_m = 16) noexcept {
        const int rcap = (chunk_max_batch <= 1024) ? 2048 : (chunk_max_batch + kRelKeep);
        const size_t ring_b = (size_t)kNumGlobVisits * (align256((size_t)rcap * kInkKVHeads * kInkHeadDim) * 2
                                                      + align256((size_t)rcap * kInkKVHeads * sizeof(float)) * 2);
        const size_t wr_b   = align256((size_t)chunk_max_batch * kInkKVHeads * kInkHeadDim) * 2
                            + align256((size_t)chunk_max_batch * kInkKVHeads * sizeof(float)) * 2;
        const size_t stat_b = (size_t)kNumGlobVisits * (align256((size_t)kKvqG * kKvqD * kKvqD * sizeof(float))
                                                      + align256((size_t)kKvqHeads * kKvqD * sizeof(float)));
        const size_t pf_ws  = 2 * kHostPageBytes
                            + align256((size_t)chunk_max_batch * kInkHeads * sizeof(float)) * 2
                            + align256((size_t)chunk_max_batch * kInkHeads * kInkHeadDim * sizeof(float))
                            + align256((size_t)32 * kInkHeads * kKvqDecSplits * (kInkHeadDim + 2) * sizeof(float));
        const size_t att_ws = KvqAttnScratchLayout::required_bytes(std::max(ctx, 131072), std::max(1, dec_max_m), kNSink + kDefaultRcap);
        const size_t ws_b   = std::max({ pf_ws, fit_ws_total_bytes(), att_ws });
        return ring_b + wr_b + stat_b + ws_b;
    }

    bool init(int ctx, int chunk_max_batch, const std::vector<int>& is_swa_phys, int sm_count = 128, int dec_max_m = 16) {
        destroy();
        max_ctx   = std::max(256, ctx);
        max_batch = std::max(64, chunk_max_batch);
        ring_cap  = (max_batch <= 1024) ? 2048 : (max_batch + kRelKeep);
        n_sm      = std::max(1, sm_count);
        if (const char* rc = std::getenv("STRATA_INK_KVQ_RCAP"); rc && std::atoi(rc) >= 0) {
            res_cap = kNSink + std::atoi(rc);
        } else {
            res_cap = kNSink + kDefaultRcap;
        }
        exact_fallback_only = (std::getenv("STRATA_INK_KVQ_EXACT") && std::getenv("STRATA_INK_KVQ_EXACT")[0] == '1');

        int gv = 0;
        int phys_list[4] = { -1, -1, -1, -1 };
        int n_phys_glob = 0;
        for (int v = 0; v < kInkVisits; ++v) {
            const int ip = ink_visit_phys(v);
            if (ip < (int)is_swa_phys.size() && !is_swa_phys[ip]) {
                if (gv >= kNumGlobVisits) return false;
                visit_to_gv[v] = gv;
                gv_to_visit[gv] = v;
                gv_to_phys[gv] = ip;
                int pi = -1;
                for (int k = 0; k < n_phys_glob; ++k) if (phys_list[k] == ip) { pi = k; break; }
                if (pi < 0 && n_phys_glob < 4) { pi = n_phys_glob; phys_list[n_phys_glob++] = ip; }
                gv_to_phys_idx[gv] = pi;
                ++gv;
            } else {
                visit_to_gv[v] = -1;
            }
        }
        if (gv != kNumGlobVisits || n_phys_glob != 4) return false;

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

        // 3. Open-chunk metric accumulators (d_qgram + d_gsum: 4.1 MiB total)
        const size_t qg_b = align256((size_t)kKvqG * kKvqD * kKvqD * sizeof(float));
        const size_t gs_b = align256((size_t)kKvqHeads * kKvqD * sizeof(float));
        const size_t stat_total = (size_t)kNumGlobVisits * (qg_b + gs_b);
        INK_CK(cudaMalloc(&d_qgram_slab, stat_total));
        INK_CK(cudaMemset(d_qgram_slab, 0, stat_total));
        off = 0;
        for (int g = 0; g < kNumGlobVisits; ++g) {
            d_qgram[g] = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_qgram_slab) + off); off += qg_b;
            d_gsum[g]  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_qgram_slab) + off); off += gs_b;
            open_chunk_idx[g] = 0;
            open_stat_n[g]    = 0;
        }

        // 4. Shared GPU workspace (aliases ping-pong prefill tiles, chunk fitter, and kvq_attn scratch)
        const size_t pf_m_b  = align256((size_t)max_batch * kInkHeads * sizeof(float));
        const size_t pf_o_b  = align256((size_t)max_batch * kInkHeads * kInkHeadDim * sizeof(float));
        const size_t dec_m_b = align256((size_t)32 * kInkHeads * kKvqDecSplits * sizeof(float));
        const size_t dec_o_b = align256((size_t)32 * kInkHeads * kKvqDecSplits * kInkHeadDim * sizeof(float));
        const size_t pf_ws   = 2 * kHostPageBytes + pf_m_b * 2 + pf_o_b + dec_m_b * 2 + dec_o_b;
        const size_t att_ws  = KvqAttnScratchLayout::required_bytes(max_ctx, std::max(1, dec_max_m), res_cap);
        ws_slab_bytes = std::max({ pf_ws, fit_ws_total_bytes(), att_ws });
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

        // 5. Small decode staging buffers (~0.4 MiB GPU + ~4.6 MiB UVA-mapped pinned host)
        const size_t miss_b = align256((size_t)kKvqG * kPrefetchN * sizeof(KvqMissRow));
        const size_t top_b  = align256((size_t)kKvqG * kPrefetchN * sizeof(int32_t));
        const size_t ko_b   = align256((size_t)32 * kKvqHeads * kKvqD * sizeof(float));
        const size_t kl_b   = align256((size_t)32 * kKvqHeads * sizeof(float));
        const size_t dstg_tot = top_b + ko_b + kl_b;
        INK_CK(cudaMalloc(&d_stg_res_slab, dstg_tot));
        off = 0;
        d_top_ids  = reinterpret_cast<int32_t*>(d_stg_res_slab + off);    off += top_b;
        d_kvq_o    = reinterpret_cast<float*>(d_stg_res_slab + off);      off += ko_b;
        d_kvq_l    = reinterpret_cast<float*>(d_stg_res_slab + off);      off += kl_b;

        const size_t hstg_tot = 2 * miss_b + top_b;
        INK_CK(cudaHostAlloc(&h_stg_res_slab, hstg_tot, cudaHostAllocPortable | cudaHostAllocMapped));
        off = 0;
        for (int b = 0; b < 2; ++b) {
            h_miss_buf[b] = reinterpret_cast<KvqMissRow*>(h_stg_res_slab + off); off += miss_b;
            INK_CK(cudaHostGetDevicePointer(&h_miss_buf_dev[b], h_miss_buf[b], 0));
        }
        h_top_ids = reinterpret_cast<int32_t*>(h_stg_res_slab + off); off += top_b;

        // 6. Dedicated DMA stream & events
        INK_CK(cudaStreamCreateWithFlags(&st_dma, cudaStreamNonBlocking));
        INK_CK(cudaEventCreateWithFlags(&ev_wr_ready, cudaEventDisableTiming));
        INK_CK(cudaEventCreateWithFlags(&ev_d2h_done, cudaEventDisableTiming));
        INK_CK(cudaEventCreateWithFlags(&ev_top_ready, cudaEventDisableTiming));
        INK_CK(cudaEventCreateWithFlags(&ev_top_d2h, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            INK_CK(cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming));
            INK_CK(cudaEventCreateWithFlags(&ev_tile_done[b], cudaEventDisableTiming));
        }

        lead2_enabled = !(std::getenv("STRATA_INK_KVQ_LEAD2") && std::getenv("STRATA_INK_KVQ_LEAD2")[0] == '0');
        prof.on = (std::getenv("STRATA_INK_KVQ_PROF") && std::getenv("STRATA_INK_KVQ_PROF")[0] == '1');
        prof.warmup = 16;
        prof.steps = 0;
        pf_stop = false;
        pf_has_job = false;
        pf_job_done = false;
        pf_pending = false;
        pf_pending_gv = -1;
        pf_worker = std::thread([this]() { pf_worker_loop(); });

        enabled = true;
        n_pos = 0;
        n_coarse = 0;
        d2h_in_flight = false;
        for (int g = 0; g < kNumGlobVisits; ++g) {
            sinks_loaded[g] = false;
            host_synced_pos[g] = 0;
            for (int h = 0; h < kKvqG; ++h) lru[g][h].reset(res_cap, max_ctx, kNSink);
        }
        std::fprintf(stderr,
            "[InkKVQ] initialized: 8 global visits, max_ctx=%d, ring_cap=%d (%.1f MiB), shared_ws=%.1f MiB, rcap=%d, exact_only=%d (0 B/tok PP VRAM)\n",
            max_ctx, ring_cap, (double)ring_slab_bytes / 1048576.0, (double)ws_slab_bytes / 1048576.0, res_cap, (int)exact_fallback_only);
        return true;
    }

    void free_dev_codes_and_res() {
        if (d_codes_slab) { cudaFree(d_codes_slab); d_codes_slab = nullptr; }
        codes_slab_bytes = 0;
        dev_chunk_cap = 0;
        dev_chunks_uploaded = 0;
        for (int g = 0; g < kNumGlobVisits; ++g) {
            d_kc[g] = nullptr; d_vc[g] = nullptr; d_tinv[g] = nullptr; d_taux[g] = nullptr;
        }
        if (d_res_slab) { cudaFree(d_res_slab); d_res_slab = nullptr; }
        res_slab_bytes = 0;
        for (int g = 0; g < kNumGlobVisits; ++g) {
            d_res_k[g] = nullptr; d_res_v[g] = nullptr;
            d_res_ks[g] = nullptr; d_res_vs[g] = nullptr; d_ridx[g] = nullptr;
            sinks_loaded[g] = false;
            for (int h = 0; h < kKvqG; ++h) lru[g][h].reset(res_cap, max_ctx, kNSink);
        }
    }

    void destroy() {
        if (pf_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mtx);
                pf_stop = true;
            }
            pf_cv.notify_all();
            pf_worker.join();
        }
        pf_pending = false;
        pf_pending_gv = -1;
        prof.destroy();
        if (st_dma) { cudaStreamSynchronize(st_dma); cudaStreamDestroy(st_dma); st_dma = nullptr; }
        if (ev_wr_ready)  { cudaEventDestroy(ev_wr_ready);  ev_wr_ready  = nullptr; }
        if (ev_d2h_done)  { cudaEventDestroy(ev_d2h_done);  ev_d2h_done  = nullptr; }
        if (ev_top_ready) { cudaEventDestroy(ev_top_ready); ev_top_ready = nullptr; }
        if (ev_top_d2h)   { cudaEventDestroy(ev_top_d2h);   ev_top_d2h   = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (ev_h2d[b]) { cudaEventDestroy(ev_h2d[b]); ev_h2d[b] = nullptr; }
            if (ev_tile_done[b]) { cudaEventDestroy(ev_tile_done[b]); ev_tile_done[b] = nullptr; }
        }
        free_dev_codes_and_res();
        if (d_ring_slab)    { cudaFree(d_ring_slab);    d_ring_slab = nullptr; }
        if (d_wr_slab)      { cudaFree(d_wr_slab);      d_wr_slab   = nullptr; }
        if (d_ws_slab)      { cudaFree(d_ws_slab);      d_ws_slab   = nullptr; }
        if (d_qgram_slab)   { cudaFree(d_qgram_slab);   d_qgram_slab = nullptr; }
        if (d_stg_res_slab) { cudaFree(d_stg_res_slab); d_stg_res_slab = nullptr; }
        if (h_stg_res_slab) { cudaFreeHost(h_stg_res_slab); h_stg_res_slab = nullptr; }
        for (int g = 0; g < kNumGlobVisits; ++g) {
            for (auto& pg : host_pages[g]) if (pg.raw) cudaFreeHost(pg.raw);
            host_pages[g].clear();
            for (auto& cc : coded_host[g]) if (cc.raw) cudaFreeHost(cc.raw);
            coded_host[g].clear();
            saved_qgram[g].clear();
            saved_gsum[g].clear();
            saved_stat_n[g].clear();
        }
        enabled = false;
        n_pos = 0;
        n_coarse = 0;
        d2h_in_flight = false;
    }

    void reset_seq() {
        if (!enabled) return;
        if (pf_pending) finish_prefetch_wait();
        cudaDeviceSynchronize();
        n_pos = 0;
        n_coarse = 0;
        d2h_in_flight = false;
        free_dev_codes_and_res();
        if (d_qgram_slab) {
            const size_t qg_b = align256((size_t)kKvqG * kKvqD * kKvqD * sizeof(float));
            const size_t gs_b = align256((size_t)kKvqHeads * kKvqD * sizeof(float));
            INK_CK(cudaMemset(d_qgram_slab, 0, (size_t)kNumGlobVisits * (qg_b + gs_b)));
        }
        for (int g = 0; g < kNumGlobVisits; ++g) {
            open_chunk_idx[g] = 0;
            open_stat_n[g]    = 0;
            host_synced_pos[g] = 0;
            for (auto& cc : coded_host[g]) cc.n_rows_fitted = 0;
            saved_qgram[g].clear();
            saved_gsum[g].clear();
            saved_stat_n[g].clear();
        }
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

    // Bulk-flush deferred ring rows [host_synced_pos[gv], upto_pos) -> pinned host_pages[gv] on st_dma
    void flush_ring_to_host(int gv, int upto_pos, cudaStream_t st) {
        if (gv < 0 || upto_pos <= host_synced_pos[gv]) return;
        const int start_p = std::max(host_synced_pos[gv], upto_pos - ring_cap);
        ensure_host_pages(gv, upto_pos);
        INK_CK(cudaEventRecord(ev_wr_ready, st));
        INK_CK(cudaStreamWaitEvent(st_dma, ev_wr_ready, 0));
        int cur = start_p;
        while (cur < upto_pos) {
            const int pg_i  = cur / kKvqChunkRows;
            const int pg_o  = cur % kKvqChunkRows;
            const int r_o   = cur % ring_cap;
            const int len   = std::min({ upto_pos - cur, kKvqChunkRows - pg_o, ring_cap - r_o });
            const HostPage& pg = host_pages[gv][pg_i];
            const size_t k_off_dst = (size_t)pg_o * kInkKVHeads * kInkHeadDim;
            const size_t k_off_src = (size_t)r_o  * kInkKVHeads * kInkHeadDim;
            const size_t k_bytes   = (size_t)len  * kInkKVHeads * kInkHeadDim;
            const size_t s_off_dst = (size_t)pg_o * kInkKVHeads;
            const size_t s_off_src = (size_t)r_o  * kInkKVHeads;
            const size_t s_bytes   = (size_t)len  * kInkKVHeads * sizeof(float);
            INK_CK(cudaMemcpyAsync(pg.k_f8 + k_off_dst, ring_k[gv]  + k_off_src, k_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.v_f8 + k_off_dst, ring_v[gv]  + k_off_src, k_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.k_sc + s_off_dst, ring_ks[gv] + s_off_src, s_bytes, cudaMemcpyDeviceToHost, st_dma));
            INK_CK(cudaMemcpyAsync(pg.v_sc + s_off_dst, ring_vs[gv] + s_off_src, s_bytes, cudaMemcpyDeviceToHost, st_dma));
            cur += len;
        }
        INK_CK(cudaEventRecord(ev_d2h_done, st_dma));
        d2h_in_flight = true;
        host_synced_pos[gv] = upto_pos;
    }

    // Graph-capturable write into GPU trailing ring ONLY (zero host D2H per token!)
    void write_ring_dpos(int visit, const float* d_k, const float* d_v, const int32_t* d_pos, int M, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        if (gv < 0 || M <= 0) return;
        k_kvq_write_ring_dpos<<<dim3(kInkKVHeads, M), 128, 0, st>>>(
            d_k, d_v, d_pos, M, ring_cap,
            ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv]);
    }

    void write_kv_batch(int visit, const float* d_k, const float* d_v, int p0, int M, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        if (gv < 0 || M <= 0) return;
        if (p0 > host_synced_pos[gv]) {
            flush_ring_to_host(gv, p0, st);
        }
        if (d2h_in_flight) {
            INK_CK(cudaStreamWaitEvent(st, ev_d2h_done, 0));
        }
        k_kvq_write_ring_and_stage<<<dim3(kInkKVHeads, M), 128, 0, st>>>(
            d_k, d_v, p0, M, ring_cap,
            ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv],
            wr_k, wr_v, wr_ks, wr_vs);
        enqueue_stage_d2h(gv, p0, M, st);
        if (p0 + M > host_synced_pos[gv]) host_synced_pos[gv] = p0 + M;
        if (p0 + M > n_pos) n_pos = p0 + M;
    }

    void commit_tree(
        const float* d_stage_k, const float* d_stage_v, const int32_t* d_acc_path,
        int anchor_pos, int n_emit, int tree_cap, cudaStream_t st) {
        if (!enabled || n_emit <= 0) return;
        for (int gv = 0; gv < kNumGlobVisits; ++gv) {
            const int v = gv_to_visit[gv];
            if (anchor_pos + n_emit - host_synced_pos[gv] >= ring_cap - 128) {
                flush_ring_to_host(gv, anchor_pos, st);
            }
            k_kvq_commit_tree_visit<<<dim3(kInkKVHeads, n_emit), 128, 0, st>>>(
                d_stage_k + (size_t)v * tree_cap * kInkKVDim,
                d_stage_v + (size_t)v * tree_cap * kInkKVDim,
                d_acc_path, anchor_pos, n_emit, ring_cap,
                ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv]);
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

        // Wait on st_dma until st has finished any prior d_ws_slab use (accum_stats / previous visit's prefill tiles)
        INK_CK(cudaEventRecord(ev_wr_ready, st));
        INK_CK(cudaStreamWaitEvent(st_dma, ev_wr_ready, 0));

        // Issue first tile H2D on st_dma (in-order after any prior D2H on st_dma and after ev_wr_ready!)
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
        if (host_synced_pos[gv] < ring_lo) {
            flush_ring_to_host(gv, total_k, st);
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

    // ========================================================================
    // 5. Step 3b: Metric Stats, Chunk Fitting, GPU Codes/Tables, Resident LRU & kvq_attn
    // ========================================================================

    void snapshot_open_chunk_stats(int gv, int c_idx, cudaStream_t st) {
        if ((int)saved_qgram[gv].size() <= c_idx) {
            saved_qgram[gv].resize((size_t)c_idx + 1);
            saved_gsum[gv].resize((size_t)c_idx + 1);
            saved_stat_n[gv].resize((size_t)c_idx + 1, 0);
        }
        saved_qgram[gv][c_idx].resize((size_t)kKvqG * kKvqD * kKvqD);
        saved_gsum[gv][c_idx].resize((size_t)kKvqHeads * kKvqD);
        INK_CK(cudaMemcpyAsync(saved_qgram[gv][c_idx].data(), d_qgram[gv],
                               (size_t)kKvqG * kKvqD * kKvqD * sizeof(float), cudaMemcpyDeviceToHost, st));
        INK_CK(cudaMemcpyAsync(saved_gsum[gv][c_idx].data(), d_gsum[gv],
                               (size_t)kKvqHeads * kKvqD * sizeof(float), cudaMemcpyDeviceToHost, st));
        INK_CK(cudaStreamSynchronize(st));
        saved_stat_n[gv][c_idx] = open_stat_n[gv];
    }

    // Accumulate M_K (Q^T Q) and M_V (sum sigmoid(gate)) for positions [p0, p0 + M) on global visit `visit`.
    // Splits cleanly at 8,192-row chunk boundaries so each chunk gets its own exact metric statistics.
    void accum_stats(int visit, const float* d_q, const float* d_gate, int p0, int M, cublasHandle_t cublas, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        if (gv < 0 || M <= 0 || exact_fallback_only) return;

        int done = 0;
        while (done < M) {
            const int cur_p = p0 + done;
            const int c_idx = cur_p / kKvqChunkRows;
            const int c_off = cur_p % kKvqChunkRows;
            const int len   = std::min(M - done, kKvqChunkRows - c_off);

            // If we moved into a new chunk, snapshot & reset the previous open chunk
            if (c_idx != open_chunk_idx[gv]) {
                if (open_stat_n[gv] > 0) {
                    snapshot_open_chunk_stats(gv, open_chunk_idx[gv], st);
                }
                INK_CK(cudaMemsetAsync(d_qgram[gv], 0, (size_t)kKvqG * kKvqD * kKvqD * sizeof(float), st));
                INK_CK(cudaMemsetAsync(d_gsum[gv],  0, (size_t)kKvqHeads * kKvqD * sizeof(float), st));
                open_chunk_idx[gv] = c_idx;
                open_stat_n[gv]    = 0;
            }

            // Fast single-kernel path for M == 1 decode (zero cuBLAS, zero d_ws_slab!)
            if (len == 1) {
                k_kvq_accum_stats_m1<<<dim3(kKvqG, 4), kKvqD, 0, st>>>(
                    d_q + (size_t)done * kKvqHeads * kKvqD,
                    d_gate ? (d_gate + (size_t)done * kKvqHeads * kKvqD) : nullptr,
                    d_qgram[gv], d_gsum[gv]);
            } else {
                // Pack q [len, 24, 128] -> d_ws_slab (safe: accum_stats runs before attention or after prefill!)
                float* d_qpack = reinterpret_cast<float*>(d_ws_slab);
                k_kvq_pack_q_for_gram<<<dim3(kKvqG, 3 * len), kKvqD, 0, st>>>(d_q, d_qpack, done, len);
                const float f_one = 1.0f;
                cublasSetStream(cublas, st);
                cublasSgemmStridedBatched(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_T, kKvqD, kKvqD, 3 * len,
                    &f_one, d_qpack, kKvqD, (long long)kKvqD * (3 * len),
                    d_qpack, kKvqD, (long long)kKvqD * (3 * len),
                    &f_one, d_qgram[gv], kKvqD, (long long)kKvqD * kKvqD, kKvqG);

                if (d_gate) {
                    k_kvq_accum_gsum<<<kKvqHeads, kKvqD, 0, st>>>(d_gate, d_gsum[gv], done, len);
                }
            }
            open_stat_n[gv] += len;

            // If this chunk just completed 8,192 rows, snapshot immediately!
            if (c_off + len == kKvqChunkRows) {
                snapshot_open_chunk_stats(gv, c_idx, st);
                INK_CK(cudaMemsetAsync(d_qgram[gv], 0, (size_t)kKvqG * kKvqD * kKvqD * sizeof(float), st));
                INK_CK(cudaMemsetAsync(d_gsum[gv],  0, (size_t)kKvqHeads * kKvqD * sizeof(float), st));
                open_chunk_idx[gv] = c_idx + 1;
                open_stat_n[gv]    = 0;
            }
            done += len;
        }
    }

    bool ensure_coded_host(int gv, int n_chunks) {
        auto& vec = coded_host[gv];
        while ((int)vec.size() < n_chunks) {
            HostCodedChunk cc{};
            cudaError_t e = cudaHostAlloc(&cc.raw, kHostCodedBytes, cudaHostAllocPortable);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[InkKVQ] cudaHostAlloc(coded %.2f MiB) failed: %s\n",
                             (double)kHostCodedBytes / 1048576.0, cudaGetErrorString(e));
                return false;
            }
            size_t off = 0;
            cc.kc   = reinterpret_cast<uint32_t*>(cc.raw + off); off += align256(kCodedKcBytes);
            cc.vc   = reinterpret_cast<uint32_t*>(cc.raw + off); off += align256(kCodedVcBytes);
            cc.tinv = reinterpret_cast<int8_t*>  (cc.raw + off); off += align256(kCodedTinvBytes);
            cc.taux = reinterpret_cast<float*>   (cc.raw + off); off += align256(kCodedTauxBytes);
            cc.n_rows_fitted = 0;
            vec.push_back(cc);
        }
        return true;
    }

    void build_host_metrics(
        int gv, int c_idx, int n_rows,
        std::vector<float>& mk_out, std::vector<float>& mv_out) {
        constexpr int D = kKvqD;
        mk_out.assign((size_t)kKvqG * D * D, 0.0f);
        mv_out.assign((size_t)kKvqG * D * D, 0.0f);

        const bool has_saved = (c_idx < (int)saved_stat_n[gv].size() && saved_stat_n[gv][c_idx] > 0);
        const float* qg_ptr = has_saved ? saved_qgram[gv][c_idx].data() : nullptr;
        const float* gs_ptr = has_saved ? saved_gsum[gv][c_idx].data() : nullptr;
        const int    stat_n = has_saved ? saved_stat_n[gv][c_idx] : n_rows;

        // K metric
        for (int g = 0; g < kKvqG; ++g) {
            float* mk = mk_out.data() + (size_t)g * D * D;
            double tr = 0.0;
            if (qg_ptr) {
                const float* src = qg_ptr + (size_t)g * D * D;
                for (int i = 0; i < D; ++i) tr += (double)src[i * D + i];
                if (tr > 0.0) std::memcpy(mk, src, (size_t)D * D * sizeof(float));
            }
            if (!(tr > 0.0)) {
                for (int i = 0; i < D; ++i) mk[i * D + i] = 1.0f;
            }
        }

        // V metric: sum_{r=0..2} D_r * (Wo_r^T Wo_r) * D_r
        const int pi = gv_to_phys_idx[gv];
        for (int g = 0; g < kKvqG; ++g) {
            float* mv = mv_out.data() + (size_t)g * D * D;
            if (!wo_gram_ready || pi < 0 || wo_gram[pi].empty()) {
                for (int i = 0; i < D; ++i) mv[i * D + i] = 1.0f;
                continue;
            }
            for (int r = 0; r < kKvqRep; ++r) {
                const int h = g * kKvqRep + r;
                float gbar[D];
                double tot = 0.0;
                if (gs_ptr && stat_n > 0) {
                    const float* gs = gs_ptr + (size_t)h * D;
                    for (int i = 0; i < D; ++i) {
                        gbar[i] = gs[i] / (float)stat_n;
                        tot += gbar[i];
                    }
                }
                if (!(tot > 0.0)) {
                    for (int i = 0; i < D; ++i) gbar[i] = 1.0f;
                }
                const float* wg = wo_gram[pi].data() + (size_t)h * D * D;
                for (int i = 0; i < D; ++i) {
                    const float di = gbar[i];
                    float* mvi = mv + (size_t)i * D;
                    const float* wgi = wg + (size_t)i * D;
                    for (int j = 0; j < D; ++j) mvi[j] += di * wgi[j] * gbar[j];
                }
            }
            // Fallback guard if degenerate
            double tr = 0.0;
            for (int i = 0; i < D; ++i) tr += (double)mv[i * D + i];
            if (!(tr > 0.0)) {
                std::memset(mv, 0, (size_t)D * D * sizeof(float));
                for (int i = 0; i < D; ++i) mv[i * D + i] = 1.0f;
            }
        }
    }

    // Fit one chunk (c_idx, n_rows <= 8192) for global visit gv on GPU using d_ws_slab -> coded_host[gv][c_idx]
    bool fit_chunk_to_host(int gv, int c_idx, int n_rows, cublasHandle_t cublas, cudaStream_t st) {
        if (n_rows < 1 || c_idx >= (int)host_pages[gv].size()) return false;
        if (!ensure_coded_host(gv, c_idx + 1)) return false;
        HostCodedChunk& cc = coded_host[gv][c_idx];
        if (cc.n_rows_fitted == n_rows) return true; // already fitted for exact row count

        // Ensure host page D2H is complete
        if (st_dma) INK_CK(cudaStreamSynchronize(st_dma));

        // If this chunk is currently open on GPU, snapshot its stats first
        if (c_idx == open_chunk_idx[gv] && open_stat_n[gv] > 0) {
            snapshot_open_chunk_stats(gv, c_idx, st);
        }

        std::vector<float> h_mk, h_mv;
        build_host_metrics(gv, c_idx, n_rows, h_mk, h_mv);

        // Partition d_ws_slab for fitting (exclusive with prefill/decode)
        size_t off = 0;
        const size_t fit_core_b = align256(InkKvqFitWorkspace::required_bytes(kKvqChunkRows, kKvqG));
        void*     d_fit_core = d_ws_slab + off; off += fit_core_b;
        uint8_t*  d_src_f8   = d_ws_slab + off; off += align256(kTileKBytes);
        float*    d_src_sc   = reinterpret_cast<float*>(d_ws_slab + off); off += align256(kTileScBytes);
        float*    d_met      = reinterpret_cast<float*>(d_ws_slab + off); off += align256((size_t)kKvqG * kKvqD * kKvqD * sizeof(float));
        int8_t*   d_ti       = reinterpret_cast<int8_t*>(d_ws_slab + off); off += align256(kCodedTinvBytes);
        float*    d_ta       = reinterpret_cast<float*>(d_ws_slab + off); off += align256(kCodedTauxBytes);
        uint32_t* d_cd       = reinterpret_cast<uint32_t*>(d_ws_slab + off); off += align256(kCodedKcBytes);

        const HostPage& pg = host_pages[gv][c_idx];
        const size_t k_b  = (size_t)n_rows * kInkKVHeads * kInkHeadDim;
        const size_t sc_b = (size_t)n_rows * kInkKVHeads * sizeof(float);

        // 1. Fit & pack K (2-bit, 8 words/row)
        INK_CK(cudaMemcpyAsync(d_src_f8, pg.k_f8, k_b,  cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_src_sc, pg.k_sc, sc_b, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_met,    h_mk.data(), h_mk.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemsetAsync(d_cd, 0, kCodedKcBytes, st));
        if (!InkKvqFitWorkspace::fit_and_pack_gpu(
                d_fit_core, fit_core_b, cublas, st,
                d_src_f8, d_src_sc, nullptr, d_met, n_rows, false,
                d_ti, d_ta, d_cd, kKvqChunkRows)) {
            return false;
        }
        INK_CK(cudaMemcpyAsync(cc.kc, d_cd, kCodedKcBytes, cudaMemcpyDeviceToHost, st));

        // 2. Fit & pack V (1-bit, 4 words/row, NO_VGAIN)
        INK_CK(cudaMemcpyAsync(d_src_f8, pg.v_f8, k_b,  cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_src_sc, pg.v_sc, sc_b, cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemcpyAsync(d_met,    h_mv.data(), h_mv.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemsetAsync(d_cd, 0, kCodedVcBytes, st));
        if (!InkKvqFitWorkspace::fit_and_pack_gpu(
                d_fit_core, fit_core_b, cublas, st,
                d_src_f8, d_src_sc, nullptr, d_met, n_rows, true,
                d_ti, d_ta, d_cd, kKvqChunkRows)) {
            return false;
        }
        INK_CK(cudaMemcpyAsync(cc.vc,   d_cd, kCodedVcBytes,   cudaMemcpyDeviceToHost, st));
        INK_CK(cudaMemcpyAsync(cc.tinv, d_ti, kCodedTinvBytes, cudaMemcpyDeviceToHost, st));
        INK_CK(cudaMemcpyAsync(cc.taux, d_ta, kCodedTauxBytes, cudaMemcpyDeviceToHost, st));
        INK_CK(cudaStreamSynchronize(st));
        cc.n_rows_fitted = n_rows;
        return true;
    }

    bool ensure_dev_codes_and_res(int need_chunks, cudaStream_t st) {
        // 1. Resident exact FP8 cache slab (~72 MiB across 8 visits)
        if (!d_res_slab) {
            const size_t rk_b   = align256((size_t)kKvqG * res_cap * kKvqD);
            const size_t rsc_b  = align256((size_t)kKvqG * res_cap * sizeof(float));
            const size_t ridx_b = align256((size_t)kKvqG * res_cap * sizeof(int32_t));
            res_slab_bytes = (size_t)kNumGlobVisits * (rk_b * 2 + rsc_b * 2 + ridx_b);
            if (cudaMalloc(&d_res_slab, res_slab_bytes) != cudaSuccess) {
                d_res_slab = nullptr;
                res_slab_bytes = 0;
                return false;
            }
            size_t off = 0;
            for (int g = 0; g < kNumGlobVisits; ++g) {
                d_res_k[g]  = d_res_slab + off; off += rk_b;
                d_res_v[g]  = d_res_slab + off; off += rk_b;
                d_res_ks[g] = reinterpret_cast<float*>(d_res_slab + off); off += rsc_b;
                d_res_vs[g] = reinterpret_cast<float*>(d_res_slab + off); off += rsc_b;
                d_ridx[g]   = reinterpret_cast<int32_t*>(d_res_slab + off); off += ridx_b;
                INK_CK(cudaMemsetAsync(d_ridx[g], 0xFF, ridx_b, st)); // -1 = empty
                sinks_loaded[g] = false;
                for (int h = 0; h < kKvqG; ++h) lru[g][h].reset(res_cap, max_ctx, kNSink);
            }
        }

        // 2. GPU codes + tables slab (tight cap at long context to stay inside 16 GB!)
        if (need_chunks > dev_chunk_cap) {
            if (d_codes_slab) { cudaFree(d_codes_slab); d_codes_slab = nullptr; }
            const int new_cap = need_chunks + ((need_chunks < 8) ? 1 : 0);
            const size_t per_v_kc = align256((size_t)new_cap * kCodedKcBytes);
            const size_t per_v_vc = align256((size_t)new_cap * kCodedVcBytes);
            const size_t per_v_ti = align256((size_t)new_cap * kCodedTinvBytes);
            const size_t per_v_ta = align256((size_t)new_cap * kCodedTauxBytes);
            codes_slab_bytes = (size_t)kNumGlobVisits * (per_v_kc + per_v_vc + per_v_ti + per_v_ta);
            if (cudaMalloc(&d_codes_slab, codes_slab_bytes) != cudaSuccess) {
                d_codes_slab = nullptr;
                codes_slab_bytes = 0;
                dev_chunk_cap = 0;
                dev_chunks_uploaded = 0;
                return false;
            }
            size_t off = 0;
            for (int g = 0; g < kNumGlobVisits; ++g) {
                d_kc[g]   = reinterpret_cast<uint32_t*>(d_codes_slab + off); off += per_v_kc;
                d_vc[g]   = reinterpret_cast<uint32_t*>(d_codes_slab + off); off += per_v_vc;
                d_tinv[g] = reinterpret_cast<int8_t*>  (d_codes_slab + off); off += per_v_ti;
                d_taux[g] = reinterpret_cast<float*>   (d_codes_slab + off); off += per_v_ta;
            }
            dev_chunk_cap = new_cap;
            dev_chunks_uploaded = 0;
        }
        return true;
    }

    // Settle all completed chunks + optional partial remainder up to `target_pos - kRelKeep` before decode
    void settle_for_decode(int cur_total_k, cublasHandle_t cublas, cudaStream_t st) {
        if (exact_fallback_only) return;
        const bool need_reupload = (!d_codes_slab || !d_res_slab);
        // Once settled & resident on device, keep generating into the trailing GPU ring until it approaches ring_cap!
        if (!need_reupload && n_coarse > 0 && cur_total_k - n_coarse <= ring_cap - 64) return;
        const int target_n = cur_total_k - kRelKeep;
        if (target_n < kNSink + kPrefetchN) return; // too short for coarse region; exact ring handles it

        // Compute target coarse boundary: full chunks + partial remainder if >= kMinRemRows
        const int n_full = target_n / kKvqChunkRows;
        const int rem    = target_n - n_full * kKvqChunkRows;
        int want_coarse  = n_full * kKvqChunkRows + ((rem >= kMinRemRows) ? rem : 0);
        if (want_coarse < kNSink + kPrefetchN) return;
        if (cur_total_k - want_coarse > ring_cap) {
            // Must cover everything older than ring_cap so trailing ring has all [n_coarse..cur_total_k)
            want_coarse = target_n;
        }
        if (want_coarse < n_coarse) want_coarse = n_coarse;
        if (!need_reupload && want_coarse <= n_coarse) return;

        const int n_chunks = (want_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
        const int old_full = n_coarse / kKvqChunkRows;
        const int first_dirty = need_reupload ? 0 : std::min(old_full, dev_chunks_uploaded);

        // Flush any deferred ring-only decode rows to pinned host_pages before fitting!
        for (int gv = 0; gv < kNumGlobVisits; ++gv) {
            if (host_synced_pos[gv] < want_coarse) {
                flush_ring_to_host(gv, cur_total_k, st);
            }
        }

        for (int gv = 0; gv < kNumGlobVisits; ++gv) {
            for (int c = first_dirty; c < n_chunks; ++c) {
                const int nr = std::min(kKvqChunkRows, want_coarse - c * kKvqChunkRows);
                if (!fit_chunk_to_host(gv, c, nr, cublas, st)) {
                    std::fprintf(stderr, "[InkKVQ] warning: fit_chunk_to_host(gv=%d, c=%d, nr=%d) failed\n", gv, c, nr);
                    return;
                }
            }
        }

        if (!ensure_dev_codes_and_res(n_chunks, st)) {
            std::fprintf(stderr, "[InkKVQ] warning: ensure_dev_codes_and_res(%d chunks) OOM; using host-exact fallback\n", n_chunks);
            return;
        }

        // Upload dirty/new chunks from pinned coded_host -> GPU codes+tables
        const int up_from = (dev_chunks_uploaded == 0) ? 0 : first_dirty;
        const int64_t kc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsK;
        const int64_t vc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsV;
        for (int gv = 0; gv < kNumGlobVisits; ++gv) {
            for (int c = up_from; c < n_chunks; ++c) {
                const HostCodedChunk& cc = coded_host[gv][c];
                INK_CK(cudaMemcpyAsync(d_kc[gv]   + (int64_t)c * kc_cs,             cc.kc,   kCodedKcBytes,   cudaMemcpyHostToDevice, st));
                INK_CK(cudaMemcpyAsync(d_vc[gv]   + (int64_t)c * vc_cs,             cc.vc,   kCodedVcBytes,   cudaMemcpyHostToDevice, st));
                INK_CK(cudaMemcpyAsync(d_tinv[gv] + (int64_t)c * 16 * kKvqD * kKvqD, cc.tinv, kCodedTinvBytes, cudaMemcpyHostToDevice, st));
                INK_CK(cudaMemcpyAsync(d_taux[gv] + (int64_t)c * 16 * 3 * kKvqD,     cc.taux, kCodedTauxBytes, cudaMemcpyHostToDevice, st));
            }
        }
        dev_chunks_uploaded = n_chunks;
        n_coarse = want_coarse;
    }

    // Load pinned attention sinks [0..kNSink-1] into resident slots [0..kNSink-1] for global visit gv
    void ensure_sinks_loaded(int gv, cudaStream_t st) {
        if (sinks_loaded[gv] || n_coarse < kNSink) return;
        if (host_synced_pos[gv] < kNSink) {
            flush_ring_to_host(gv, kNSink, st);
            INK_CK(cudaStreamSynchronize(st_dma));
        }
        const HostPage& pg0 = host_pages[gv][0];
        const int mb = gv & 1;
        KvqMissRow* h_mb = h_miss_buf[mb];
        int tot = 0;
        for (int g = 0; g < kKvqG; ++g) {
            auto& L = lru[gv][g];
            for (int s = 0; s < kNSink; ++s) {
                const size_t src_hb = (size_t)s * kInkKVHeads + g;
                KvqMissRow& mr = h_mb[tot++];
                std::memcpy(mr.k, pg0.k_f8 + src_hb * kKvqD, kKvqD);
                std::memcpy(mr.v, pg0.v_f8 + src_hb * kKvqD, kKvqD);
                mr.ks  = pg0.k_sc[src_hb];
                mr.vs  = pg0.v_sc[src_hb];
                mr.g   = g;
                mr.sl  = s;
                mr.row = s;
                L.slot_to_row[s] = s;
                if (s < (int)L.row_to_slot.size()) L.row_to_slot[s] = (int16_t)s;
                L.slot_age[s]    = UINT64_MAX;
            }
        }
        k_kvq_scatter_res_flat<<<(tot + 3) / 4, 128, 0, st>>>(
            h_miss_buf_dev[mb], tot, res_cap, d_res_k[gv], d_res_v[gv], d_res_ks[gv], d_res_vs[gv], d_ridx[gv]);
        sinks_loaded[gv] = true;
    }

    // CPU-only true O(1) DLL LRU deduplication + gather missing rows into h_miss_buf[gv & 1]
    int prepare_lru_misses(int gv, const int32_t* top_ids, int K) {
        int tot_miss = 0;
        int32_t miss_rows[kPrefetchN];
        KvqMissRow* h_mb = h_miss_buf[gv & 1];
        for (int g = 0; g < kKvqG; ++g) {
            auto& L = lru[gv][g];
            ++L.tick;
            const uint64_t now = L.tick;
            const int32_t* ids = top_ids + (size_t)g * K;
            int16_t* r2s = L.row_to_slot.data();
            const int r2s_len = (int)L.row_to_slot.size();

            int n_miss = 0;
            for (int i = 0; i < K; ++i) {
                const int32_t r = ids[i];
                if (r < kNSink || r >= n_coarse || r >= r2s_len) continue;
                const int16_t sl = r2s[r];
                if (sl >= 0) {
                    L.slot_age[sl] = now;
                    L.move_to_front(sl);
                } else {
                    miss_rows[n_miss++] = r;
                }
            }

            if (n_miss > 0 && res_cap > kNSink) {
                for (int j = 0; j < n_miss; ++j) {
                    const int sl = L.alloc_or_evict(now);
                    if (sl < 0) break;

                    const int32_t row = miss_rows[j];
                    const int32_t old_row = L.slot_to_row[sl];
                    if (old_row >= 0 && old_row < r2s_len) r2s[old_row] = (int16_t)-1;
                    L.slot_to_row[sl] = row;
                    r2s[row] = (int16_t)sl;
                    L.slot_age[sl] = now;

                    const int pg_i = row / kKvqChunkRows;
                    const int pg_o = row % kKvqChunkRows;
                    const HostPage& pg = host_pages[gv][pg_i];
                    const size_t src_hb = (size_t)pg_o * kInkKVHeads + g;
                    KvqMissRow& mr = h_mb[tot_miss++];
                    std::memcpy(mr.k, pg.k_f8 + src_hb * kKvqD, kKvqD);
                    std::memcpy(mr.v, pg.v_f8 + src_hb * kKvqD, kKvqD);
                    mr.ks  = pg.k_sc[src_hb];
                    mr.vs  = pg.v_sc[src_hb];
                    mr.g   = g;
                    mr.sl  = sl;
                    mr.row = row;
                }
            }
        }
        return tot_miss;
    }

    void pf_worker_loop() {
        while (true) {
            int gv = -1, K = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_cv.wait(lk, [&]() { return pf_stop || pf_has_job; });
                if (pf_stop) return;
                gv = pf_job_gv;
                K  = pf_job_K;
                pf_has_job = false;
            }
            // Wait ONLY for the tiny 32 KiB D2H event on st_dma (main GPU stream keeps running SegB!)
            cudaEventSynchronize(ev_top_d2h);
            const auto t_c0 = prof.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int tot_miss = prepare_lru_misses(gv, h_top_ids, K);
            if (prof.on && prof.warmup == 0) {
                prof.lru_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
            }
            {
                std::lock_guard<std::mutex> lk(pf_mtx);
                pf_tot_miss = tot_miss;
                pf_job_done = true;
            }
            pf_cv.notify_one();
        }
    }

    int finish_prefetch_wait() {
        if (!pf_pending) return 0;
        const auto t_w0 = prof.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        int tot = 0;
        {
            std::unique_lock<std::mutex> lk(pf_mtx);
            pf_cv.wait(lk, [&]() { return pf_job_done; });
            tot = pf_tot_miss;
            pf_job_done = false;
        }
        if (prof.on && prof.warmup == 0) {
            prof.lru_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_w0).count();
        }
        pf_pending = false;
        pf_pending_gv = -1;
        return tot;
    }

    // Launch Lead-2 early lookahead score_topk on main stream `st` + async D2H on `st_dma` + wake CPU worker!
    void start_async_prefetch(int target_visit, const float* d_q_early, int M, cudaStream_t st) {
        const int gv = visit_to_gv[target_visit];
        if (gv < 0 || !lead2_enabled || exact_fallback_only || n_coarse <= kNSink || !d_codes_slab || !d_res_slab || res_cap <= kNSink) {
            return;
        }
        if (pf_pending) finish_prefetch_wait();
        ensure_sinks_loaded(gv, st);

        const int64_t kc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsK;
        const int64_t vc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsV;
        const int K = std::min(kPrefetchN, n_coarse - kNSink);

        KvqAttnArgs a{};
        a.M               = M;
        a.n_coarse        = n_coarse;
        a.res_cap         = res_cap;
        a.n_sink          = kNSink;
        a.q               = d_q_early;
        a.kc              = d_kc[gv];
        a.vc              = d_vc[gv];
        a.kc_chunk_stride = kc_cs;
        a.vc_chunk_stride = vc_cs;
        a.tinv            = d_tinv[gv];
        a.taux            = d_taux[gv];

        const int n_ch = (n_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
        static const int score_m_cap = [] { const char* e = std::getenv("STRATA_INK_KVQ_SCORE_M"); return e ? std::atoi(e) : 2; }();
        const int eff_m = (score_m_cap > 0 && M > score_m_cap) ? score_m_cap : M;
        a.M = eff_m;
        int sc = 4;
        if (KvqAttnScratchLayout::required_bytes(n_coarse, eff_m, res_cap, n_ch) <= ws_slab_bytes) sc = n_ch;
        else if (KvqAttnScratchLayout::required_bytes(n_coarse, eff_m, res_cap, 16) <= ws_slab_bytes) sc = 16;

        cudaEvent_t ev_sc = prof.mark_begin(st);
        launch_kvq_score_topk(a, d_ws_slab, d_top_ids, K, st, sc, n_sm);
        prof.mark_end(ev_sc, KvqStepProf::B_SCORE, st);
        INK_CK(cudaEventRecord(ev_top_ready, st));
        INK_CK(cudaStreamWaitEvent(st_dma, ev_top_ready, 0));
        INK_CK(cudaMemcpyAsync(h_top_ids, d_top_ids, (size_t)kKvqG * K * sizeof(int32_t), cudaMemcpyDeviceToHost, st_dma));
        INK_CK(cudaEventRecord(ev_top_d2h, st_dma));

        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_job_gv   = gv;
            pf_job_K    = K;
            pf_job_done = false;
            pf_has_job  = true;
        }
        pf_pending = true;
        pf_pending_gv = gv;
        pf_cv.notify_one();
    }

    void scatter_prepared_misses(int gv, int tot_miss, cudaStream_t st) {
        if (prof.on && prof.warmup == 0) {
            prof.miss_sum += tot_miss;
            prof.miss_calls += 1;
        }
        if (tot_miss <= 0) return;
        cudaEvent_t ev_s = prof.mark_begin(st);
        k_kvq_scatter_res_flat<<<(tot_miss + 3) / 4, 128, 0, st>>>(
            h_miss_buf_dev[gv & 1], tot_miss, res_cap,
            d_res_k[gv], d_res_v[gv], d_res_ks[gv], d_res_vs[gv], d_ridx[gv]);
        prof.mark_end(ev_s, KvqStepProf::B_SCATTER, st);
    }

    // Zero-alloc O(1) flat-array LRU + clock eviction + ONE single contiguous H2D scatter!
    void update_lru_and_scatter(int gv, const int32_t* top_ids, int K, cudaStream_t st) {
        const int tot_miss = prepare_lru_misses(gv, top_ids, K);
        scatter_prepared_misses(gv, tot_miss, st);
    }

    // Two-tier KVQ decode / verify attention (M = 1..32, mode = 0/1/2)
    void decode_attn(
        int visit, const float* d_q, const float* d_rel_table, const float* d_sinks, const float* d_gate,
        const int32_t* d_pos, int p0_val, int cur_max_pos, int M, int mode,
        const float* d_tree_k, const float* d_tree_v, const uint8_t* d_tree_anc, int tree_anc_stride,
        float* d_attn_out, cublasHandle_t cublas, cudaStream_t st) {
        const int gv = visit_to_gv[visit];
        const bool is_tree = (mode == 2);
        const int total_k = is_tree ? p0_val : (cur_max_pos + 1);
        if (!is_tree && total_k > n_pos) n_pos = total_k;
        if (!is_tree && total_k - host_synced_pos[gv] >= ring_cap - 128) {
            flush_ring_to_host(gv, total_k, st);
        }

        // Settle coarse chunks on first global visit (gv == 0) if needed
        if (gv == 0 && !exact_fallback_only) {
            settle_for_decode(total_k, cublas, st);
        }

        // Fall back to exact host-tiled decode when sequence is short (n_coarse == 0) or exact_fallback_only
        if (exact_fallback_only || n_coarse <= 0 || !d_codes_slab || !d_res_slab) {
            exact_decode_attn(visit, d_q, d_rel_table, d_sinks, d_gate, d_pos, p0_val, cur_max_pos, M, mode,
                              d_tree_k, d_tree_v, d_tree_anc, tree_anc_stride, d_attn_out, st);
            return;
        }

        ensure_sinks_loaded(gv, st);

        const int64_t kc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsK;
        const int64_t vc_cs = (int64_t)kKvqG * kKvqChunkRows * kKvqWordsV;

        KvqAttnArgs a{};
        a.M               = M;
        a.n_coarse        = n_coarse;
        a.res_cap         = res_cap;
        a.n_sink          = kNSink;
        a.q               = d_q;
        a.kc              = d_kc[gv];
        a.vc              = d_vc[gv];
        a.kc_chunk_stride = kc_cs;
        a.vc_chunk_stride = vc_cs;
        a.tinv            = d_tinv[gv];
        a.taux            = d_taux[gv];
        a.res_k           = d_res_k[gv];
        a.res_v           = d_res_v[gv];
        a.res_ks          = d_res_ks[gv];
        a.res_vs          = d_res_vs[gv];
        a.ridx            = d_ridx[gv];
        a.dst_o           = d_kvq_o;
        a.dst_l           = d_kvq_l;

        // 1. Score coarse rows -> top-K (K=1024) -> LRU gather & scatter missing exact FP8 rows
        //    If Lead-2 async prefetch is already in flight for this gv, just join worker (0 GPU sync!) and scatter!
        if (res_cap > kNSink) {
            if (pf_pending && pf_pending_gv == gv) {
                const int tot_miss = finish_prefetch_wait();
                scatter_prepared_misses(gv, tot_miss, st);
            } else {
                if (pf_pending) finish_prefetch_wait();
                const int K = std::min(kPrefetchN, n_coarse - kNSink);
                const int n_ch = (n_coarse + kKvqChunkRows - 1) / kKvqChunkRows;
                int sc = 4;
                if (KvqAttnScratchLayout::required_bytes(n_coarse, M, res_cap, n_ch) <= ws_slab_bytes) {
                    sc = n_ch;
                } else if (KvqAttnScratchLayout::required_bytes(n_coarse, M, res_cap, 16) <= ws_slab_bytes) {
                    sc = 16;
                }
                cudaEvent_t ev_sc = prof.mark_begin(st);
                launch_kvq_score_topk(a, d_ws_slab, d_top_ids, K, st, sc, n_sm);
                prof.mark_end(ev_sc, KvqStepProf::B_SCORE, st);
                INK_CK(cudaMemcpyAsync(h_top_ids, d_top_ids, (size_t)kKvqG * K * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                INK_CK(cudaStreamSynchronize(st));
                update_lru_and_scatter(gv, h_top_ids, K, st);
            }
        }

        // 2. Mixed coarse K2V1 + resident exact FP8 attention over [0, n_coarse) -> (d_kvq_o, d_kvq_l)
        if (prof.on) {
            KvqAttnProf ap{};
            for (int k = 0; k < 4; ++k) ap.ev[k] = prof.next_ev();
            launch_kvq_attn(a, d_ws_slab, st, n_sm, &ap);
            prof.spans.push_back({ap.ev[0], ap.ev[1], KvqStepProf::B_ATTN_COARSE});
            prof.spans.push_back({ap.ev[1], ap.ev[2], KvqStepProf::B_ATTN_RES});
            prof.spans.push_back({ap.ev[2], ap.ev[3], KvqStepProf::B_ATTN_MCF});
        } else {
            launch_kvq_attn(a, d_ws_slab, st, n_sm);
        }

        // 3. Exact trailing GPU ring [n_coarse, total_k) (+ tree ancestors when mode==2) with rel_table
        const int tail_len = std::max(0, total_k - n_coarse);
        const dim3 gsp(kInkKVHeads, kKvqDecSplits, M);
        const dim3 gmg(kInkHeads, M);
        cudaEvent_t ev_tl = prof.mark_begin(st);
        k_kvq_exact_decode_split<<<gsp, 128, 0, st>>>(
            d_q, d_rel_table, ring_k[gv], ring_v[gv], ring_ks[gv], ring_vs[gv], d_pos,
            n_coarse, tail_len, ring_cap,
            is_tree ? d_tree_k : nullptr,
            is_tree ? d_tree_v : nullptr,
            is_tree ? d_tree_anc : nullptr,
            tree_anc_stride, p0_val,
            d_dec_pm, d_dec_pl, d_dec_po, M);

        // 4. Final merge: coarse+resident (d_kvq_o, d_kvq_l) + exact tail splits + sinks + sigmoid(gate) -> d_attn_out
        k_kvq_merge_coarse_tail_sink_gate<<<gmg, 128, 0, st>>>(
            d_kvq_o, d_kvq_l, d_dec_pm, d_dec_pl, d_dec_po, d_sinks, d_gate, d_attn_out, M);
        prof.mark_end(ev_tl, KvqStepProf::B_ATTN_TAIL, st);
    }
};

} // namespace strata::ink::kvq
