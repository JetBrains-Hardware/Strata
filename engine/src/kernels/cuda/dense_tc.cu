// src/kernels/cuda/dense_tc.cu - Persistent cp.async.bulk + PDL INT8 Tensor Core dense GEMM (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
// Built WITHOUT --use_fast_math.
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef STRATA_MID_DEV_ONLY
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kMaxCols = 8;
constexpr int kQ81 = 36;  // bytes of a q8_1 block: half2 (d, sum), 32 codes

__device__ __forceinline__ void dtc_pdl_launch_dependents() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int TYPE>
struct Fmt;
template <>
struct Fmt<8> {
    static constexpr int SB = 272;  // eight 34-byte Q8_0 blocks
};
template <>
struct Fmt<11> {
    static constexpr int SB = 110;  // Q3_K
};
template <>
struct Fmt<12> {
    static constexpr int SB = 144;  // Q4_K
};
template <>
struct Fmt<13> {
    static constexpr int SB = 176;  // Q5_K
};
template <>
struct Fmt<14> {
    static constexpr int SB = 210;  // Q6_K
};
template <>
struct Fmt<21> {
    static constexpr int SB = 110;  // IQ3_S
};
template <>
struct Fmt<23> {
    static constexpr int SB = 136;  // IQ4_XS
};
template <>
struct Fmt<42> {
    static constexpr int SB = 72;  // four 64-value Q2_0 blocks
};

__host__ __device__ constexpr int row_stride(int sb) {
    const int r = (2 * sb + 15 + 15) & ~15;
    return ((r / 16) & 1) ? r : r + 16;
}

__host__ __device__ constexpr int one_row_stride(int row_bytes) {
    return ((row_bytes / 16) & 1) ? row_bytes : row_bytes + 16;
}

__device__ __align__(4) int8_t dtc_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                1,    13,   25,  38,  53,  69,  89,  113};

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mma_k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_k16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ int byte_of(uint32_t w, int b) { return (int) ((w >> (8 * b)) & 0xffu); }
__device__ __forceinline__ int sbyte_of(uint32_t w, int b) { return (int) (int8_t) (uint8_t) (w >> (8 * b)); }

__device__ __forceinline__ uint2 iq4_lookup(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    const uint32_t r0 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
    const uint32_t r1 = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
    return make_uint2(__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531));
}

__device__ __forceinline__ uint32_t iq3s_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

struct XFrag {
    uint32_t b0[4], b1[4];
    float d8[4][2];
};

template <int TYPE>
__device__ __forceinline__ void half_sb_terms(float (&acc)[4], const uint8_t* const (&p)[2], int n, int t,
                                              const XFrag& x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                              const uint32_t* grid = nullptr) {
    if constexpr (TYPE == 12 || TYPE == 13) {
        uint32_t qw[2][4], hw[2][2], sw[2][3];
        float2 dm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qs = p[h] + (TYPE == 12 ? 16 : 48) + 64 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(qs + 16 * i + 4 * t);
            if constexpr (TYPE == 13) {
                hw[h][0] = ld32(p[h] + 16 + 4 * t);
                hw[h][1] = ld32(p[h] + 32 + 4 * t);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) sw[h][i] = ld32(p[h] + 4 + 4 * i);
            dm[h] = __half22float2(*reinterpret_cast<const half2*>(p[h]));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i, pp = i >> 1, sh = 4 * (i & 1);
            uint32_t lo[2], hi[2];
            float f1[2], f2[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = (qw[h][2 * pp] >> sh) & 0x0f0f0f0fu;
                hi[h] = (qw[h][2 * pp + 1] >> sh) & 0x0f0f0f0fu;
                if constexpr (TYPE == 13) {
                    lo[h] |= ((hw[h][0] >> j) & 0x01010101u) << 4;
                    hi[h] |= ((hw[h][1] >> j) & 0x01010101u) << 4;
                }
                int sc, m;
                if (n == 0) {
                    sc = byte_of(sw[h][0], i) & 63;
                    m = byte_of(sw[h][1], i) & 63;
                } else {
                    sc = (byte_of(sw[h][2], i) & 0xF) | ((byte_of(sw[h][0], i) >> 6) << 4);
                    m = (byte_of(sw[h][2], i) >> 4) | ((byte_of(sw[h][1], i) >> 6) << 4);
                }
                f1[h] = dm[h].x * (float) sc;
                f2[h] = dm[h].y * (float) m;
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
            int is = __dp4a(0x01010101, (int) x.b0[i], __dp4a(0x01010101, (int) x.b1[i], 0));
            is += __shfl_xor_sync(0xffffffffu, is, 1);
            is += __shfl_xor_sync(0xffffffffu, is, 2);
            const int isum[2] = {__shfl_sync(0xffffffffu, is, 8 * t), __shfl_sync(0xffffffffu, is, 8 * t + 4)};
#pragma unroll
            for (int q = 0; q < 4; ++q)
                acc[q] += x.d8[i][q & 1] * (f1[q >> 1] * (float) d[q] - f2[q >> 1] * (float) isum[q & 1]);
        }
    } else if constexpr (TYPE == 14) {
        uint32_t lw[2][4], hw[2][2], sw[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = p[h] + 64 * n;
            const uint8_t* qh = p[h] + 128 + 32 * n;
#pragma unroll
            for (int i = 0; i < 4; ++i) lw[h][i] = ld32_b2(ql + 16 * i + 4 * t);
            hw[h][0] = ld32_b2(qh + 4 * t);
            hw[h][1] = ld32_b2(qh + 16 + 4 * t);
            sw[h][0] = ld32_b2(p[h] + 192 + 8 * n);
            sw[h][1] = ld32_b2(p[h] + 196 + 8 * n);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 208));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sh = 4 * (i >> 1), sq = 2 * i, li = 2 * (i & 1);
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((lw[h][li] >> sh) & 0x0f0f0f0fu) | (((hw[h][0] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                hi[h] = __vsub4(((lw[h][li + 1] >> sh) & 0x0f0f0f0fu) | (((hw[h][1] >> sq) & 0x03030303u) << 4),
                                0x20202020u);
                sc0[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1));
                sc1[h] = sbyte_of(sw[h][i >> 1], 2 * (i & 1) + 1);
            }
            int e0[4], e1[4];
            mma_k16(e0, lo[0], lo[1], x.b0[i]);
            mma_k16(e1, hi[0], hi[1], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                part[q] += x.d8[i][q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dd[q >> 1] * part[q];
    } else if constexpr (TYPE == 11) {
        uint32_t qw[2][2], hw[2][2], sc[2][2];
        float dd[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            qw[h][0] = ld32_b2(p[h] + 32 + 32 * n + 4 * t);
            qw[h][1] = ld32_b2(p[h] + 48 + 32 * n + 4 * t);
            hw[h][0] = ld32_b2(p[h] + 4 * t);
            hw[h][1] = ld32_b2(p[h] + 16 + 4 * t);
            const uint32_t a0 = ld32_b2(p[h] + 96), a1 = ld32_b2(p[h] + 100), a2 = ld32_b2(p[h] + 104);
            sc[h][0] = ((n ? a0 >> 4 : a0) & 0x0f0f0f0fu) | (((a2 >> (4 * n)) & 0x03030303u) << 4);
            sc[h][1] = ((n ? a1 >> 4 : a1) & 0x0f0f0f0fu) | (((a2 >> (4 * n + 2)) & 0x03030303u) << 4);
            dd[h] = __half2float(*reinterpret_cast<const __half*>(p[h] + 108));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int sc0[2], sc1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                lo[h] = __vsub4(((qw[h][0] >> (2 * i)) & 0x03030303u) | (((hw[h][0] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                hi[h] = __vsub4(((qw[h][1] >> (2 * i)) & 0x03030303u) | (((hw[h][1] >> j) & 0x01010101u) << 2),
                                0x04040404u);
                sc0[h] = byte_of(sc[h][i >> 1], 2 * (i & 1)) - 32;
                sc1[h] = byte_of(sc[h][i >> 1], 2 * (i & 1) + 1) - 32;
            }
            int e0[4], e1[4];
            mma_k16(e0, lo[0], lo[1], x.b0[i]);
            mma_k16(e1, hi[0], hi[1], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                part[q] += x.d8[i][q & 1] * (float) (sc0[q >> 1] * e0[q] + sc1[q >> 1] * e1[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dd[q >> 1] * part[q];
    } else if constexpr (TYPE == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h] + 34 * j;
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
                lo[h] = (i & 1) ? ld32(bp + 2 + 4 * t) : ld32_b2(bp + 2 + 4 * t);
                hi[h] = (i & 1) ? ld32(bp + 18 + 4 * t) : ld32_b2(bp + 18 + 4 * t);
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += x.d8[i][q & 1] * (dw[q >> 1] * (float) d[q]);
        }
    } else if constexpr (TYPE == 42) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float dw[2];
            uint32_t qb[2][2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h] + 18 * (2 * n + b);
                dw[h] = __half2float(*reinterpret_cast<const __half*>(bp));
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    qb[h][k][0] = bp[2 + 8 * k + t];
                    qb[h][k][1] = bp[6 + 8 * k + t];
                }
            }
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = 2 * b + k;
                uint32_t v[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t q = qb[h][k][e];
                        v[h][e] = __vsub4((q | q << 6 | q << 12 | q << 18) & 0x03030303u, 0x01010101u);
                    }
                int d[4];
                mma_k32(d, v[0][0], v[1][0], v[0][1], v[1][1], x.b0[i], x.b1[i]);
#pragma unroll
                for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) d[q];
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
        }
    } else if constexpr (TYPE == 21) {
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int ib = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = p[h];
                const uint32_t qh = bp[66 + ib];
                const uint32_t sg = ld32_b2(bp + 74 + 4 * ib);
                lo[h] = iq3s_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
                hi[h] = iq3s_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
                ls[h] = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) (d[q] * ls[q >> 1]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
    } else {  // IQ4_XS (23)
        uint32_t qw[2][4];
        int sl[2], shh[2];
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) qw[h][i] = ld32(p[h] + 8 + 16 * (4 * n + i) + 4 * t);
            sl[h] = *reinterpret_cast<const uint16_t*>(p[h] + 4 + 2 * n);
            shh[h] = *reinterpret_cast<const uint16_t*>(p[h] + 2);
            dw[h] = __half2float(*reinterpret_cast<const __half*>(p[h]));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 4 * n + i;
            uint32_t lo[2], hi[2];
            int ls[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint2 v = iq4_lookup(qw[h][i], t0, t1, t2, t3);
                lo[h] = v.x;
                hi[h] = v.y;
                ls[h] = (((sl[h] >> (4 * i)) & 0xf) | (((shh[h] >> (2 * j)) & 3) << 4)) - 32;
            }
            int d[4];
            mma_k32(d, lo[0], lo[1], hi[0], hi[1], x.b0[i], x.b1[i]);
#pragma unroll
            for (int q = 0; q < 4; ++q) part[q] += x.d8[i][q & 1] * (float) (d[q] * ls[q >> 1]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] += dw[q >> 1] * part[q];
    }
}
#endif

__host__ __device__ constexpr int sb_bytes(int type) {
    return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 21 ? 110 : type == 8 ? 272 : 136;
}

__host__ __device__ constexpr int sb_bytes_lq(int type) {
    return type == 11 ? 110 : type == 42 ? 72 : type == 8 ? 272 : sb_bytes(type);
}

template <bool LQ>
__host__ __device__ constexpr int pair_sb(int type) {
    if constexpr (LQ) return sb_bytes_lq(type);
    else return sb_bytes(type);
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <int TYPE>
__device__ __forceinline__ void pair_terms(float (&acc)[4], const uint8_t* rowA, const uint8_t* rowB, int wp, int hb,
                                           int n, int g, int t, const uint8_t* x, int nb32, int nchunk,
                                           int ncols, const uint32_t* grid) {
    constexpr int CB = 2 * Fmt<TYPE>::SB;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) {
        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
    }
    rowA += (hb >> 1) * Fmt<TYPE>::SB;
    rowB += (hb >> 1) * Fmt<TYPE>::SB;
    for (int c = wp >> 2; c < nchunk; c += 2) {
        XFrag xf;
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * c + 4 * hb + k4;
            xf.b0[k4] = xf.b1[k4] = 0;
            if (g < ncols) {
                const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                 x + ((size_t) col * nb32 + k) * kQ81)))
                                           : 0.0f;
            }
        }
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
    }
}

__device__ __forceinline__ void pair_xfrag(XFrag& xf, int c, int hb, int g, int t, const uint8_t* x,
                                           int nb32, int ncols) {
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        const int k = 16 * c + 4 * hb + k4;
        xf.b0[k4] = xf.b1[k4] = 0;
        if (g < ncols) {
            const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
            xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
            xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = 2 * t + e;
            xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                             x + ((size_t) col * nb32 + k) * kQ81)))
                                       : 0.0f;
        }
    }
}

template <int TYPE>
__device__ __forceinline__ void pair_terms_xr(float (&acc)[4], const uint8_t* rowA, const uint8_t* rowB, int wp,
                                              int hb, int n, int t, int nchunk, const XFrag (&xs)[3],
                                              const uint32_t* grid) {
    constexpr int CB = 2 * Fmt<TYPE>::SB;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) {
        const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
        t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
    }
    rowA += (hb >> 1) * Fmt<TYPE>::SB;
    rowB += (hb >> 1) * Fmt<TYPE>::SB;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c = (wp >> 2) + 2 * j;
        if (c >= nchunk) break;
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<TYPE>(acc, p, n, t, xs[j], t0, t1, t2, t3, grid);
    }
}
#endif

#ifndef STRATA_MID_DEV_ONLY

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <int TYPE, int S, int MT, int KS>
__device__ __forceinline__ void dense_tc_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                               const uint8_t* x, float* y, int n_in, int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * KS * SB, RS = row_stride(KS * SB), R = 16 * MT, SLOT = R * RS;
    constexpr int NU = RS / 16, NT = MT * KS * 128;
    uint8_t* ring = smem;
    float* red = reinterpret_cast<float*>(smem + S * SLOT);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int mt = (wp >> 2) % MT, ks = wp / (4 * MT), hb = wp & 3, sbi = 2 * ks + (hb >> 1), n = hb & 1;
    const int nchunk = n_in / (512 * KS), nb32 = n_in / 32;
    const size_t row_bytes = (size_t) (n_in / 256) * SB;
    const int ntiles = (n_out + R - 1) / R;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    const int nunits = mine * nchunk;
    auto issue = [&](int u) {
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        uint8_t* dst = ring + (u % S) * SLOT;
        for (int q = tid; q < R * NU; q += NT) {
            const int r = q / NU, k = q - r * NU;
            const int row = min(tile * R + r, n_out - 1);
            const uintptr_t src = (uintptr_t) (w + (size_t) row * row_bytes + (size_t) c * CB);
            const uintptr_t a0 = src & ~(uintptr_t) 15;
            if (k * 16 < (int) (src - a0) + CB)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             ::"r"((unsigned) __cvta_generic_to_shared(dst + r * RS + 16 * k)), "l"(a0 + 16 * k)
                             : "memory");
        }
    };
    auto commit = [] { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
#pragma unroll
    for (int q = 0; q < S - 1; ++q) {
        if (q < nunits) issue(q);
        commit();
    }
    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {
        uint32_t* gw = reinterpret_cast<uint32_t*>(red + (NT / 32) * 16 * kMaxCols);
        for (int i = tid; i < 512; i += NT) gw[i] = iq3s_grid[i];
        grid = gw;
    }
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int u = 0; u < nunits; ++u) {
        const int tile = blk + (u / nchunk) * nblk, c = u % nchunk;
        XFrag xf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = 16 * (KS * c + ks) + 4 * hb + i;
            xf.b0[i] = xf.b1[i] = 0;
            if (g < ncols) {
                const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                xf.b0[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xf.b1[i] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                xf.d8[i][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                x + ((size_t) col * nb32 + k) * kQ81)))
                                          : 0.0f;
            }
        }
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2) : "memory");
        __syncthreads();
        if (u + S - 1 < nunits) issue(u + S - 1);
        commit();
        const int row0 = tile * R;
        const int rA = min(row0 + 16 * mt + g, n_out - 1), rB = min(row0 + 16 * mt + g + 8, n_out - 1);
        const uint8_t* slot = ring + (u % S) * SLOT;
        const uint8_t* const p[2] = {
            slot + (16 * mt + g) * RS + ((uintptr_t) (w + (size_t) rA * row_bytes + (size_t) c * CB) & 15) + sbi * SB,
            slot + (16 * mt + g + 8) * RS + ((uintptr_t) (w + (size_t) rB * row_bytes + (size_t) c * CB) & 15) +
                sbi * SB};
        half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        if (c == nchunk - 1) {
            float* rw = red + wp * 16 * kMaxCols;
            rw[g * kMaxCols + 2 * t] = acc[0];
            rw[g * kMaxCols + 2 * t + 1] = acc[1];
            rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
            rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
            acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
            if (u == nunits - 1) dtc_pdl_launch_dependents();
            __syncthreads();
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (tid < R * kMaxCols && col < ncols && row0 + row < n_out) {
                float v = 0.0f;
#pragma unroll
                for (int q = 0; q < KS; ++q) {
                    const float* rr = red + ((4 * (q * MT + row / 16)) * 16 + row % 16) * kMaxCols + col;
                    const float vq = ((rr[0] + rr[16 * kMaxCols]) + rr[32 * kMaxCols]) + rr[48 * kMaxCols];
                    v = q == 0 ? vq : v + vq;
                }
                y[(size_t) col * n_out + row0 + row] = v;
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

template <int TYPE, int S, int MT, int KS>
__global__ void __launch_bounds__(MT * KS * 128) dense_tc_kernel(const uint8_t* __restrict__ w,
                                                                 const uint8_t* x, float* y,
                                                                 int n_in, int n_out, int ncols) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_block<TYPE, S, MT, KS>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <int TYPE>
__device__ __forceinline__ void dense_tc_tile_block(int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w,
                                                    const uint8_t* x, float* y, int n_in,
                                                    int n_out, int ncols, int rs) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* red = reinterpret_cast<float*>(smem + 128);
    uint32_t* gw = reinterpret_cast<uint32_t*>(smem + 128 + 8 * 16 * kMaxCols * 4);
    uint8_t* slots = reinterpret_cast<uint8_t*>(gw) + (TYPE == 21 ? 2048 : 0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, tb = 16 * row_bytes, ts = 16 * rs;
    const int ntiles = (n_out + 15) / 16;
    const int full = ntiles >= nblk ? ntiles / nblk : 0, left = ntiles - full * nblk;
    int split = 1;
    if (left > 0 && rs == row_bytes && row_bytes % 16 == 0)
        while (split < 16 && left * split * 2 <= nblk) split *= 2;
    const int prow = 16 / split, part_tile = full * nblk + blk / split, part_lo = (blk % split) * prow;
    const bool has_part = left > 0 && blk < left * split && part_tile * 16 + part_lo < n_out;
    const int mine = full + (has_part ? 1 : 0);
    auto item = [&](int i, int& tile, int& lo, int& rows) {
        if (i < full) { tile = blk + i * nblk; lo = 0; rows = min(16, n_out - tile * 16); return; }
        tile = part_tile; lo = part_lo; rows = min(prow, n_out - tile * 16 - lo);
    };
    auto issue = [&](int i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i & 1) * ts);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1));
        if (rs == row_bytes) {
            const uint32_t bytes = (uint32_t) ((rows * row_bytes + 15) & ~15);
            if (lane == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lo * row_bytes)),
                             "l"(w + (size_t) tile * tb + (size_t) lo * row_bytes), "r"(bytes), "r"(bb)
                             : "memory");
            }
        } else {
            if (lane == 0)
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                             "r"((uint32_t) (rows * row_bytes)) : "memory");
            __syncwarp();
            if (lane < rows)
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             ::"r"(sb + (uint32_t) (lane * rs)), "l"(w + (size_t) tile * tb + (size_t) lane * row_bytes),
                             "r"((uint32_t) row_bytes), "r"(bb) : "memory");
        }
    };
    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {
        for (int i = tid; i < 512; i += 256) gw[i] = iq3s_grid[i];
        grid = gw;
    }
    if (wp == 0) {
        if (lane == 0) {
            for (int q = 0; q < 2; ++q)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
        for (int i = 0; i < 2 && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    for (int i = 0; i < mine; ++i) {
        int tile, lo, rows;
        item(i, tile, lo, rows);
        const int row0 = tile * 16;
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1)), par = (uint32_t) (i >> 1) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        const uint8_t* slot = slots + (size_t) (i & 1) * ts;
        const uint8_t* rowA = slot + g * rs + sbi * SB;
        const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = wp >> 2; c < nchunk; c += 2) {
            XFrag xf;
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                const int k = 16 * c + 4 * hb + k4;
                xf.b0[k4] = xf.b1[k4] = 0;
                if (g < ncols) {
                    const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                    xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                    xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = 2 * t + e;
                    xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                     x + ((size_t) col * nb32 + k) * kQ81)))
                                               : 0.0f;
                }
            }
            const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
            half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        }
        float* rw = red + wp * 16 * kMaxCols;
        rw[g * kMaxCols + 2 * t] = acc[0];
        rw[g * kMaxCols + 2 * t + 1] = acc[1];
        rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
        rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
        if (i == mine - 1) dtc_pdl_launch_dependents();
        __syncthreads();
        if (wp == 0 && i + 2 < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + 2);
        }
        if (tid < 16 * kMaxCols) {
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (col < ncols && row >= lo && row < lo + rows) {
                const float* rr = red + row * kMaxCols + col;
                constexpr int WS = 16 * kMaxCols;
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                y[(size_t) col * n_out + row0 + row] = v;
            }
        }
        __syncthreads();
    }
}
#endif

template <int TYPE>
__global__ void __launch_bounds__(256) dense_tc_tile_kernel(const uint8_t* __restrict__ w,
                                                            const uint8_t* x, float* y,
                                                            int n_in, int n_out, int ncols, int rs) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_tile_block<TYPE>((int) blockIdx.x, (int) gridDim.x, smem, w, x, y, n_in, n_out, ncols, rs);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <int TYPE, int NW>
__device__ __forceinline__ void dense_tc_one_block(int blk, int split, uint8_t* smem, const uint8_t* __restrict__ w,
                                                   const uint8_t* x, float* y, int n_in, int n_out, int ncols) {
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB, NG = NW / 4;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    uint8_t* slot = smem + 128;
    float* red = reinterpret_cast<float*>(slot);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, rs = one_row_stride(row_bytes);
    const int row0 = blk / split * 16, lo = blk % split * (16 / split), rows = min(16 / split, n_out - row0 - lo);
    const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar);
    uint32_t* grid = reinterpret_cast<uint32_t*>(slot + max(NW * 16 * kMaxCols * 4, 16 * rs));
    if constexpr (TYPE == 21)
        for (int i = tid; i < 512; i += NW * 32) grid[i] = iq3s_grid[i];
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bb));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb),
                     "r"((uint32_t) (max(rows, 0) * row_bytes)) : "memory");
    }
    __syncthreads();
    if (tid >= lo && tid < lo + rows)
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"((uint32_t) __cvta_generic_to_shared(slot + tid * rs)),
                     "l"(w + (size_t) (row0 + tid) * row_bytes), "r"((uint32_t) row_bytes), "r"(bb) : "memory");
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    auto load_x = [&](XFrag& xf, int c) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * c + 4 * hb + k4;
            xf.b0[k4] = xf.b1[k4] = 0;
            if (g < ncols) {
                const uint8_t* xb = x + ((size_t) g * nb32 + k) * kQ81;
                xf.b0[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                xf.b1[k4] = __ldg(reinterpret_cast<const unsigned int*>(xb + 20) + t);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                xf.d8[k4][e] = col < ncols ? __low2float(__ldg(reinterpret_cast<const half2*>(
                                                 x + ((size_t) col * nb32 + k) * kQ81)))
                                           : 0.0f;
            }
        }
    };
    XFrag xf;
    int c = wp >> 2;
    if (c < nchunk) load_x(xf, c);
    {
        uint32_t done = 0;
        do {
            asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                         " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(0u) : "memory");
        } while (!done);
    }
    dtc_pdl_launch_dependents();
    const uint8_t* rowA = slot + g * rs + sbi * SB;
    const uint8_t* rowB = slot + (g + 8) * rs + sbi * SB;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (; c < nchunk; c += NG) {
        XFrag xn;
        if (c + NG < nchunk) load_x(xn, c + NG);
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<TYPE>(acc, p, n, t, xf, t0, t1, t2, t3, grid);
        xf = xn;
    }
    __syncthreads();
    float* rw = red + wp * 16 * kMaxCols;
    rw[g * kMaxCols + 2 * t] = acc[0];
    rw[g * kMaxCols + 2 * t + 1] = acc[1];
    rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
    rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
    __syncthreads();
    if (tid < 16 * kMaxCols) {
        const int row = tid / kMaxCols, col = tid % kMaxCols;
        if (col < ncols && row >= lo && row < lo + rows) {
            constexpr int WS = 16 * kMaxCols;
            const float* rr = red + row * kMaxCols + col;
            float h[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float v = rr[q * WS];
#pragma unroll
                for (int j = 1; j < NG; ++j) v += rr[(4 * j + q) * WS];
                h[q] = v;
            }
            y[(size_t) col * n_out + row0 + row] = (h[0] + h[1]) + (h[2] + h[3]);
        }
    }
}
#endif

template <int TYPE, int NW>
__global__ void __launch_bounds__(NW * 32) dense_tc_one_kernel(const uint8_t* __restrict__ w,
                                                               const uint8_t* x, float* y,
                                                               int n_in, int n_out, int ncols, int split) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_one_block<TYPE, NW>((int) blockIdx.x, split, smem, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template <int TYPE, int NW>
constexpr int one_smem_bytes(int n_in) {
    return 128 + std::max(NW * 16 * kMaxCols * 4, 16 * one_row_stride((n_in / 256) * Fmt<TYPE>::SB)) +
           (TYPE == 21 ? 2048 : 0);
}

struct PairMat {
    const uint8_t* w;
    float* y;
    int type, n_out;
};

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <bool XR, bool DB, bool LQ>
__device__ __forceinline__ void dense_tc_pair_block(int blk, int nblk, uint8_t* smem, PairMat m0, PairMat m1,
                                                    const uint8_t* x, int n_in, int ncols) {
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    constexpr int RB = (DB ? 2 : 1) * 8 * 16 * kMaxCols * 4;
    float* red0 = reinterpret_cast<float*>(smem + 128);
    uint32_t* grid = reinterpret_cast<uint32_t*>(smem + 128 + RB);
    uint8_t* slots = smem + 128 + RB + 2048;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int nt0 = (m0.n_out + 15) / 16, ntiles = nt0 + (m1.n_out + 15) / 16;
    const int tb0 = 16 * (n_in / 256) * pair_sb<LQ>(m0.type), tb1 = 16 * (n_in / 256) * pair_sb<LQ>(m1.type);
    const int slot_bytes = tb0 > tb1 ? tb0 : tb1;
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    if (m0.type == 21 || m1.type == 21)
        for (int i = tid; i < 512; i += 256) grid[i] = iq3s_grid[i];
    auto issue = [&](int i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int lt = second ? tile - nt0 : tile;
        const int row_bytes = (n_in / 256) * pair_sb<LQ>(m.type);
        const int rows = min(16, m.n_out - lt * 16);
        const uint32_t bytes = (uint32_t) ((rows * row_bytes + 15) & ~15);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i & 1) * slot_bytes);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(sb), "l"(m.w + (size_t) lt * 16 * row_bytes), "r"(bytes), "r"(bb) : "memory");
    };
    if (tid == 0) {
        for (int q = 0; q < 2; ++q)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < 2 && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    XFrag xs[3];
    if constexpr (XR) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if ((wp >> 2) + 2 * j < nchunk) pair_xfrag(xs[j], (wp >> 2) + 2 * j, hb, g, t, x, nb32, ncols);
    }
    for (int i = 0; i < mine; ++i) {
        const int tile = blk + i * nblk;
        const bool second = tile >= nt0;
        const PairMat& m = second ? m1 : m0;
        const int row0 = (second ? tile - nt0 : tile) * 16;
        const int row_bytes = (n_in / 256) * pair_sb<LQ>(m.type);
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i & 1)), par = (uint32_t) (i >> 1) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        const uint8_t* slot = slots + (size_t) (i & 1) * slot_bytes;
        const uint8_t* rowA = slot + g * row_bytes;
        const uint8_t* rowB = slot + (g + 8) * row_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (XR && LQ) {
            switch (m.type) {
                case 12: pair_terms_xr<12>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 13: pair_terms_xr<13>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 14: pair_terms_xr<14>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 21: pair_terms_xr<21>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 11: pair_terms_xr<11>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 42: pair_terms_xr<42>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 8: pair_terms_xr<8>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                default: pair_terms_xr<23>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
            }
        } else if constexpr (XR) {
            switch (m.type) {
                case 12: pair_terms_xr<12>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 13: pair_terms_xr<13>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 14: pair_terms_xr<14>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                case 21: pair_terms_xr<21>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
                default: pair_terms_xr<23>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, grid); break;
            }
        } else if constexpr (LQ) {
            switch (m.type) {
                case 12: pair_terms<12>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 13: pair_terms<13>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 14: pair_terms<14>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 21: pair_terms<21>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 11: pair_terms<11>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 42: pair_terms<42>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 8: pair_terms<8>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                default: pair_terms<23>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
            }
        } else {
            switch (m.type) {
                case 12: pair_terms<12>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 13: pair_terms<13>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 14: pair_terms<14>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                case 21: pair_terms<21>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
                default: pair_terms<23>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, grid); break;
            }
        }
        float* red = red0 + (DB ? (i & 1) * 8 * 16 * kMaxCols : 0);
        float* rw = red + wp * 16 * kMaxCols;
        rw[g * kMaxCols + 2 * t] = acc[0];
        rw[g * kMaxCols + 2 * t + 1] = acc[1];
        rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
        rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
        if (i == mine - 1) dtc_pdl_launch_dependents();
        __syncthreads();
        if (tid == 0 && i + 2 < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + 2);
        }
        if (tid < 16 * kMaxCols) {
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (col < ncols && row0 + row < m.n_out) {
                const float* rr = red + row * kMaxCols + col;
                constexpr int WS = 16 * kMaxCols;
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                m.y[(size_t) col * m.n_out + row0 + row] = v;
            }
        }
        if (!DB) __syncthreads();
    }
}
#endif

template <bool XR, bool DB, bool LQ>
__global__ void __launch_bounds__(256) dense_tc_pair_kernel(PairMat m0, PairMat m1, const uint8_t* x,
                                                            int n_in, int ncols) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    dense_tc_pair_block<XR, DB, LQ>((int) blockIdx.x, (int) gridDim.x, smem, m0, m1, x, n_in, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template <int TYPE, int S, int MT, int KS>
size_t smem_bytes() {
    return (size_t) S * 16 * MT * row_stride(KS * Fmt<TYPE>::SB) + (size_t) MT * KS * 4 * 16 * kMaxCols * 4 +
           (TYPE == 21 ? 2048 : 0);
}

template <int TYPE>
constexpr int tile_smem_bytes(int rs) {
    return 128 + 8 * 16 * kMaxCols * 4 + (TYPE == 21 ? 2048 : 0) + 2 * 16 * rs;
}

int sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 1;
    }
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms < 1) sms = 1;
        cached[dev].store(sms, std::memory_order_relaxed);
        v = sms;
    }
    return v;
}

bool sm90_dev_ok() noexcept {
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int major = 0, optin = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(major) >= 9 &&
                        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                        optin >= 99 * 1024 &&
                        cudaFuncGetAttributes(&fa, dense_tc_tile_kernel<8>) == cudaSuccess &&
                        fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        (void) cudaGetLastError();
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

bool q8_inplace_conflict(int t, const void* w) noexcept {
    if (t != 8 || !native_q8_0_inplace_enabled()) return false;
    if (w == nullptr) return true;
    const int8_t* qs = nullptr;
    const void* dh = nullptr;
    int ni = 0, no = 0;
    return native_q8_0_packed_lookup(w, &qs, &dh, &ni, &no) && (const void*) qs == w;
}

int opt_in_device(const char* who) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        std::fprintf(stderr, "strata: %s: device %d out of range\n", who, dev);
        std::abort();
    }
    return dev;
}

void opt_in_check(cudaError_t e, const char* who) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: %s: shared-memory opt-in failed: %s\n", who, cudaGetErrorString(e));
        std::abort();
    }
}

template <int TYPE, int S, int MT, int KS>
void launch_s(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const size_t smem = smem_bytes<TYPE, S, MT, KS>();
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_kernel<TYPE, S, MT, KS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          (int) smem),
                     "dense_tc");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_kernel<TYPE, S, MT, KS>, MT * KS * 128, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 16 * MT - 1) / (16 * MT);
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_kernel<TYPE, S, MT, KS>, dim3((unsigned) grid), dim3(MT * KS * 128), smem, s,
               (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, ncols);
}

template <int TYPE>
void launch_tile(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int row_bytes = (n_in / 256) * Fmt<TYPE>::SB;
    const int rs = row_bytes;
    const int smem = tile_smem_bytes<TYPE>(rs);
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_tile");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_tile_kernel<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          99 * 1024),
                     "dense_tc_tile");
        attr[dev].store(true, std::memory_order_release);
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_tile_kernel<TYPE>, 256, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    launch_pdl(dense_tc_tile_kernel<TYPE>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, rs);
}

template <int TYPE>
bool one_ok(const void* w, int n_in, int n_out) {
    return ((uintptr_t) w & 15) == 0 && (n_in / 256) * Fmt<TYPE>::SB % 16 == 0 &&
           (n_out + 15) / 16 <= sm_count() && one_smem_bytes<TYPE, 24>(n_in) <= 99 * 1024;
}

template <int TYPE, int NW>
void launch_one(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_one");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(dense_tc_one_kernel<TYPE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          99 * 1024),
                     "dense_tc_one");
        attr[dev].store(true, std::memory_order_release);
    }
    const int smem = one_smem_bytes<TYPE, NW>(n_in);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dense_tc_one_kernel<TYPE, NW>, NW * 32, smem);
    if (occ < 1) occ = 1;
    const int ntiles = (n_out + 15) / 16;
    int split = 1;
    if (ncols > 1)
        while (split < 8 && ntiles * split * 2 <= occ * sm_count()) split *= 2;
    launch_pdl(dense_tc_one_kernel<TYPE, NW>, dim3((unsigned) (ntiles * split)), dim3(NW * 32), (size_t) smem, s,
               (const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, ncols, split);
}

template <int TYPE>
DenseTcLayout layout_of(const void* w, int n_in, int n_out) {
    if (one_ok<TYPE>(w, n_in, n_out)) return DenseTcLayout::one;
    if (((uintptr_t) w & 15) == 0 && 2 * 16 * (n_in / 256) * Fmt<TYPE>::SB <= 90 * 1024) return DenseTcLayout::tile;
    return n_in % 1024 == 0 && (n_out + 15) / 16 < sm_count() ? DenseTcLayout::split2 : DenseTcLayout::split1;
}

template <int TYPE>
void launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    static_assert(tile_smem_bytes<TYPE>(90 * 1024 / 32) <= 99 * 1024, "two tiles fit opt-in");
    const DenseTcLayout l = layout_of<TYPE>(w, n_in, n_out);
    if (l == DenseTcLayout::one) launch_one<TYPE, 24>(w, x, y, n_in, n_out, ncols, s);
    else if (l == DenseTcLayout::tile) launch_tile<TYPE>(w, x, y, n_in, n_out, ncols, s);
    else if (l == DenseTcLayout::split2) launch_s<TYPE, 3, 1, 2>(w, x, y, n_in, n_out, ncols, s);
    else launch_s<TYPE, 3, 1, 1>(w, x, y, n_in, n_out, ncols, s);
}

#endif  // !STRATA_MID_DEV_ONLY
}  // namespace

#ifndef STRATA_MID_DEV_ONLY

bool dense_tc_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DENSE_TC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on && sm90_dev_ok();
}

bool dense_tc_type_on(int t) noexcept {
    return t == 8 || t == 11 || t == 12 || t == 13 || t == 14 || t == 21 || t == 23 || t == 42;
}

bool dense_tc_supported(int t, int n_in) noexcept {
    return sm90_dev_ok() && n_in > 0 && n_in % 512 == 0 && dense_tc_type_on(t);
}

bool dense_tc_supported(int t, int n_in, int n_out, const void* w) noexcept {
    if (w == nullptr || n_out < 1 || ((uintptr_t) w & 3) != 0 || q8_inplace_conflict(t, w)) return false;
    return dense_tc_supported(t, n_in);
}

DenseTcLayout dense_tc_layout(int type, int n_in, int n_out, const void* w) noexcept {
    if (!dense_tc_supported(type, n_in, n_out, w)) return DenseTcLayout::none;
    switch (type) {
        case 12: return layout_of<12>(w, n_in, n_out);
        case 13: return layout_of<13>(w, n_in, n_out);
        case 14: return layout_of<14>(w, n_in, n_out);
        case 21: return layout_of<21>(w, n_in, n_out);
        case 11: return layout_of<11>(w, n_in, n_out);
        case 42: return layout_of<42>(w, n_in, n_out);
        case 8: return layout_of<8>(w, n_in, n_out);
        default: return layout_of<23>(w, n_in, n_out);
    }
}

static void dense_tc_tile_run(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols,
                              void* stream) {
    if (!dense_tc_supported(type, n_in, n_out, w) || ncols < 1 || ncols > kMaxCols || ((uintptr_t) x & 3) != 0) {
        std::fprintf(stderr, "strata: dense_tc: type %d n_in %d n_out %d ncols %d not supported\n", type, n_in, n_out,
                     ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    switch (type) {
        case 12: launch<12>(w, x, y, n_in, n_out, ncols, s); break;
        case 13: launch<13>(w, x, y, n_in, n_out, ncols, s); break;
        case 14: launch<14>(w, x, y, n_in, n_out, ncols, s); break;
        case 21: launch<21>(w, x, y, n_in, n_out, ncols, s); break;
        case 11: launch<11>(w, x, y, n_in, n_out, ncols, s); break;
        case 42: launch<42>(w, x, y, n_in, n_out, ncols, s); break;
        case 8: launch<8>(w, x, y, n_in, n_out, ncols, s); break;
        default: launch<23>(w, x, y, n_in, n_out, ncols, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: dense_tc: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dense_tc(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += kMaxCols)
        dense_tc_tile_run(type, w, (const uint8_t*) x + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in, n_out,
                          std::min(kMaxCols, ncols - c0), stream);
}

bool dense_tc_pair_supported(int t0, int t1, int n_in) noexcept {
    if (!sm90_dev_ok() || !dense_tc_type_on(t0) || !dense_tc_type_on(t1) || n_in <= 0 || n_in % 512 != 0) return false;
    const int tb = 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    return 128 + 8 * 16 * kMaxCols * 4 + 2048 + 2 * tb <= 99 * 1024;
}

static void dense_tc_pair_tile(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1,
                               int n_out1, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (!dense_tc_pair_supported(t0, t1, n_in) || ncols < 1 || ncols > kMaxCols || n_out0 < 1 || n_out1 < 1 ||
        ((uintptr_t) w0 & 15) != 0 || ((uintptr_t) w1 & 15) != 0 || ((uintptr_t) x_q8_1 & 3) != 0 ||
        q8_inplace_conflict(t0, w0) || q8_inplace_conflict(t1, w1)) {
        std::fprintf(stderr, "strata: dense_tc_pair: types %d/%d n_in %d not supported\n", t0, t1, n_in);
        std::exit(1);
    }
    int smem = 128 + 8 * 16 * kMaxCols * 4 + 2048 + 2 * 16 * (n_in / 256) * std::max(sb_bytes_lq(t0), sb_bytes_lq(t1));
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("dense_tc_pair");
    if (!attr[dev].load(std::memory_order_acquire)) {
        void (*const pair_kernels[])(PairMat, PairMat, const uint8_t*, int, int) = {
            dense_tc_pair_kernel<false, false, false>, dense_tc_pair_kernel<true, false, false>,
            dense_tc_pair_kernel<true, true, false>, dense_tc_pair_kernel<false, false, true>,
            dense_tc_pair_kernel<true, false, true>, dense_tc_pair_kernel<true, true, true>};
        for (auto k : pair_kernels)
            opt_in_check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                         "dense_tc_pair");
        attr[dev].store(true, std::memory_order_release);
    }
    auto lq_type = [](int t) { return t == 11 || t == 42 || t == 8; };
    const bool lq = lq_type(t0) || lq_type(t1);
    const bool xr = n_in <= 3072;
    auto kern = lq ? (xr ? dense_tc_pair_kernel<true, false, true> : dense_tc_pair_kernel<false, false, true>)
                   : (xr ? dense_tc_pair_kernel<true, false, false> : dense_tc_pair_kernel<false, false, false>);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem);
    if (xr && occ == 1 && smem + 4096 <= 99 * 1024) {
        kern = lq ? dense_tc_pair_kernel<true, true, true> : dense_tc_pair_kernel<true, true, false>;
        smem += 4096;
    }
    if (occ < 1) occ = 1;
    const int ntiles = (n_out0 + 15) / 16 + (n_out1 + 15) / 16;
    const int grid = ntiles < occ * sm_count() ? ntiles : occ * sm_count();
    const PairMat m0{(const uint8_t*) w0, y0, t0, n_out0}, m1{(const uint8_t*) w1, y1, t1, n_out1};
    launch_pdl(kern, dim3((unsigned) grid), dim3(256), (size_t) smem, (cudaStream_t) stream, m0, m1,
               (const uint8_t*) x_q8_1, n_in, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: dense_tc_pair: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dense_tc_pair(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream) {
    const size_t xrow = (size_t) (n_in / 32) * 36;
    for (int c0 = 0; c0 < std::max(ncols, 1); c0 += kMaxCols)
        dense_tc_pair_tile(t0, w0, y0 + (size_t) c0 * n_out0, n_out0, t1, w1, y1 + (size_t) c0 * n_out1, n_out1,
                           (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, n_in, std::min(kMaxCols, ncols - c0), stream);
}

#endif  // !STRATA_MID_DEV_ONLY
}  // namespace strata::kernels
