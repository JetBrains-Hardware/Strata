// src/kernels/cuda/qsa_dec_fused.cu - see include/strata/kernels/qsa_dec_fused.hpp.
//
// Ported/adapted from jesdga95/basalt (MIT License).
// Built WITH --use_fast_math like native_qsa.cu, native_rope.cu and native_qsa_indexer.cu, whose expressions this
// matches; the INT8 / Q4_0 appends (kv_q8.cu / kv_q4.cu, built without fast math) use explicit IEEE PTX instructions.
#include "strata/kernels/qsa_dec_fused.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)

namespace strata::kernels {
namespace {

constexpr int HD = (int) strata::core::kCompiledGeometry.head_dim;
constexpr int ID = (int) strata::core::kCompiledGeometry.idx_key_dim;
constexpr int R = (int) strata::core::kCompiledGeometry.idx_block;
constexpr int ROT = (int) strata::core::kCompiledGeometry.n_rot;
constexpr int THREADS = 256;

static_assert(HD == 256 && R == 4 && ROT == 64 && ID <= THREADS,
              "qsa_dec_fused expects head_dim=256, idx_block=4, n_rot=64, idx_key_dim<=256");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// IEEE single-precision operations without flush-to-zero, matching non-fast-math kv_q8.cu / kv_q4.cu.
__device__ __forceinline__ float abs_ieee(float x) { float y; asm("abs.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float max_ieee(float a, float b) { float y; asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float div_ieee(float a, float b) { float y; asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

// native_qsa.cu's norm<256> for one row of n_cols <= 256 (thread d holds column d, x = 0 past n_cols): the scale.
__device__ __forceinline__ float norm_scale256(float x, int d, int n_cols, float epsilon, float* sums) {
    float partial = 0.0f;
    if (d < n_cols) partial += x * x;
    partial = warp_sum(partial);
    const int lane = d % 32;
    if (lane == 0) sums[d / 32] = partial;
    __syncthreads();
    partial = lane < THREADS / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    return rsqrtf(mean + epsilon);
}

struct RopeArgs {
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    const int32_t* mtab;
    RopeTab rt;
};

// native_rope.cu's apply<TAB> on a row held in shared memory (pairs below n_rot/2 rotate in place).
template <bool TAB>
__device__ __forceinline__ void rope_row(float* row, int pos, int d, const RopeArgs& ra) {
    float r0 = 0.0f, r1 = 0.0f;
    const int pair = d;
    if (pair < ROT / 2) {
        float c, s;
        if (!(TAB && rope_tab_cs(ra.rt, mrope_pos(ra.mtab, pos, pair), pair, c, s))) {
            const float theta_extrap = mrope_pos(ra.mtab, pos, pair) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, s);
        }
        const float a = row[pair], b = row[pair + ROT / 2];
        r0 = a * c - b * s;
        r1 = a * s + b * c;
    }
    __syncthreads();
    if (pair < ROT / 2) {
        row[pair] = r0;
        row[pair + ROT / 2] = r1;
    }
    __syncthreads();
}

// kv_q8.cu's kv_append_q8_kernel for one row of one KV head: thread d holds value d; groups of 64 are warp pairs.
__device__ __forceinline__ void append_q8_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size,
                                              const int32_t* table, int8_t* codes, uint16_t* scales, int8_t* host_codes,
                                              uint16_t* host_scales, float* wmax) {
    const int groups = HD / KV_Q8_GROUP, g = d / KV_Q8_GROUP, t = d % KV_Q8_GROUP;
    float a = abs_ieee(x);
    for (int o = 16; o > 0; o >>= 1) a = max_ieee(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((d & 31) == 0) wmax[d >> 5] = a;
    __syncthreads();
    const float amax = max_ieee(wmax[2 * g], wmax[2 * g + 1]);
    const uint16_t sbits = f16_from_f32(div_ieee(amax, 127.0f));
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(div_ieee(x, sf));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * n_kv_heads + h) * page_size + (pos % page_size);
        codes[row * HD + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) scales[row * groups + g] = sbits;
    }
    if (host_codes != nullptr) {
        const long long row = ((pos / page_size) * n_kv_heads + h) * page_size + (pos % page_size);
        host_codes[row * HD + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) host_scales[row * groups + g] = sbits;
    }
    __syncthreads();
}

// native_qsa_indexer.cu's append_body<TAB> for one row (pos_base = 0).
template <bool TAB>
__device__ __forceinline__ void indexer_append_row(const float* raw, int pos, const float* gamma, float epsilon,
                                                   float* tail, float* dead, float* pooled, int32_t* block_pos,
                                                   int max_cells, const RopeArgs& ra, float* values, float* partials) {
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    const bool fold = pos == 0 || slot == R - 1;
    float incoming = 0.0f, tl[R - 1] = {}, g = 0.0f, dd = 0.0f;
    if (d < ID) {
        incoming = raw[d];
        if (fold) {
#pragma unroll
            for (int j = 0; j < R - 1; ++j) tl[j] = tail[j * ID + d];
            g = gamma[d];
            if (pos != 0) dd = dead[d];
        }
    }
    if (d < ID) {
        incoming = __half2float(__float2half_rn(incoming));
        if (slot < R - 1) tail[slot * ID + d] = incoming;
    }
    if (!fold) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : R * b;
    float c = 0.0f, sn = 0.0f;
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        if (!(TAB && rope_tab_cs(ra.rt, pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos, pair), pair, c, sn))) {
            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(ra.mtab, rope_pos, pair)) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, sn);
        }
    }
    float mean = 0.0f;
    if (d < ID) {
        float sum = pos == 0 ? incoming : tl[0];
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tl[j]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float square_sum = 0.0f;
    if (d < ID) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / ID + epsilon);
    if (d < ID) values[d] = scale * mean * g;
    __syncthreads();
    if (d < ID) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? a * c - z * sn : a * sn + z * c;
        }
        pooled[std::size_t(b) * ID + d] = y;
        if (pos == 0) dead[d] = y;
        else pooled[std::size_t(b + 1) * ID + d] = dd;
        if (d == 0 && pos != 0) *block_pos = rope_pos;
    }
    __syncthreads();
}

// Orthonormal 256-point FWHT matching fwht256_cuda (scale 1/16, ascending index bits).
template <int N>
__device__ __forceinline__ void fwht_row(float (&value)[N], float* scratch, int d) {
#pragma unroll
    for (int i = 0; i < N; ++i) value[i] *= 1.0f / 16.0f;
#pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, value[i], bit);
            value[i] = (d & bit) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
        }
    }
#pragma unroll
    for (int bit = 32; bit < HD; bit <<= 1) {
        if (bit != 32) __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i) scratch[i * HD + d] = value[i];
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float peer = scratch[i * HD + (d ^ bit)];
            value[i] = (d & bit) ? __fsub_rn(peer, value[i]) : __fadd_rn(value[i], peer);
        }
    }
}

// kv_q4.cu's q4_group for one 32-value group (one warp: lane = element within the group), packed into the pool.
__device__ __forceinline__ void append_q4_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size,
                                              const int32_t* table, uint8_t* pool, uint8_t* host_pool) {
    const int lane = d & 31, b = d >> 5;
    float amax = abs_ieee(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float scale = div_ieee(mval, -8.0f);
    const float inv = scale != 0.0f ? div_ieee(1.0f, scale) : 0.0f;
    int q = __float2int_rz(__fmaf_rn(x, inv, 8.5f));
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    const int qhi = __shfl_down_sync(0xffffffffu, q, 16);
    const uint8_t byte = (uint8_t) (q | (qhi << 4));
    const uint16_t sbits = f16_from_f32(scale);
    constexpr int blocks = HD / QK4_0;
    constexpr int bytes = blocks * (int) sizeof(block_q4_0);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * n_kv_heads + h) * page_size + (pos % page_size);
        block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * bytes) + b;
        if (lane == 0) blk->d = sbits;
        if (lane < 16) blk->qs[lane] = byte;
    }
    if (host_pool != nullptr) {
        const long long row = ((pos / page_size) * n_kv_heads + h) * page_size + (pos % page_size);
        block_q4_0* blk = reinterpret_cast<block_q4_0*>(host_pool + row * bytes) + b;
        if (lane == 0) blk->d = sbits;
        if (lane < 16) blk->qs[lane] = byte;
    }
}

// One block per token and KV head, followed by a block for the indexer snapshot and appends.
template <bool TAB, bool KV8>
__device__ __forceinline__ void kv_post_dev(const QsaDecKvPost& a, int n, int n_kv, int page_size, const RopeArgs& ra,
                                            int b) {
    __shared__ float row[2 * HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    pdl_wait();
    if (b < n * n_kv) {
        const int t = b / n_kv, h = b % n_kv;
        const long long pos = (long long) a.steps[(size_t) t * kStepCount + kStepPos];
        float* kp = a.kcur + ((size_t) t * n_kv + h) * HD;
        const float x = kp[d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.k_norm[d];
        __syncthreads();
        rope_row<TAB>(row, a.pos_k[t * (a.pos_stride > 0 ? a.pos_stride : n_kv) + h], d, ra);
        const float y = row[d];
        const float v = a.vcur[((size_t) t * n_kv + h) * HD + d];
        if (a.k_q4 != nullptr) {
            float kv[] = {y, v};
            fwht_row(kv, row, d);
            kp[d] = kv[0];
            append_q4_row(kv[0], d, pos, h, n_kv, page_size, a.page_table, a.k_q4, a.host.k_q4);
            append_q4_row(kv[1], d, pos, h, n_kv, page_size, a.page_table, a.v_q4, a.host.v_q4);
        } else if constexpr (KV8) {
            kp[d] = y;
            append_q8_row(y, d, pos, h, n_kv, page_size, a.page_table, a.k_q, a.k_scale, a.host.k_q,
                          a.host.k_scale, sums);
            append_q8_row(v, d, pos, h, n_kv, page_size, a.page_table, a.v_q, a.v_scale, a.host.v_q,
                          a.host.v_scale, sums);
        } else {
            kp[d] = y;
            const long long page = (long long) a.page_table[pos / page_size];
            if (page >= 0) {
                const long long rowp = (page * n_kv + h) * page_size + (pos % page_size);
                a.k_pool[rowp * HD + d] = f16_from_f32(y);
                a.v_pool[rowp * HD + d] = f16_from_f32(v);
            }
            if (a.host.k_pool != nullptr) {
                const long long rowp = ((pos / page_size) * n_kv + h) * page_size + (pos % page_size);
                a.host.k_pool[rowp * HD + d] = f16_from_f32(y);
                a.host.v_pool[rowp * HD + d] = f16_from_f32(v);
            }
        }
        pdl_trigger();
        return;
    }
    if (a.tail_snap != nullptr && d < ID)
        for (int j = 0; j < R - 1; ++j) a.tail_snap[j * ID + d] = a.tail[j * ID + d];
    for (int t = 0; t < n; ++t) {
        const int pos = a.steps[(size_t) t * kStepCount + kStepPos];
        indexer_append_row<TAB>(a.idx_raw + (size_t) t * ID, pos, a.idx_k_norm, a.eps, a.tail, a.dead, a.pooled,
                                a.block_pos, a.max_cells, ra, row, sums);
        __syncthreads();
    }
    pdl_trigger();
}

// blocks [0, n * n_head): query heads; then n * idx_n_head blocks: indexer query heads.
template <bool TAB>
__device__ __forceinline__ void q_post_dev(const QsaDecQPost& a, int n, int n_head, int idx_heads, const RopeArgs& ra,
                                           int b) {
    __shared__ float row[HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    pdl_wait();
    if (b < n * n_head) {
        const float x = a.q_full[(size_t) b * 2 * HD + d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.q_norm[d];
        __syncthreads();
        rope_row<TAB>(row, a.pos_q[b], d, ra);
        float q[] = {row[d]};
        if (a.rot) fwht_row(q, row, d);
        a.qcur[(size_t) b * HD + d] = q[0];
        pdl_trigger();
        return;
    }
    b -= n * n_head;
    float* qp = a.q_idx + (size_t) b * ID;
    const float x = d < ID ? qp[d] : 0.0f;
    const float scale = norm_scale256(x, d, ID, a.eps, sums);
    if (d < ID) row[d] = scale * x * a.idx_q_norm[d];
    __syncthreads();
    rope_row<TAB>(row, a.pos_i[b], d, ra);
    if (d < ID) qp[d] = row[d];
    pdl_trigger();
}

template <bool TAB, bool KV8>
__global__ void __launch_bounds__(THREADS) kv_post_kernel(QsaDecKvPost a, int n, int n_kv, int page_size, RopeArgs ra) {
    kv_post_dev<TAB, KV8>(a, n, n_kv, page_size, ra, (int) blockIdx.x + (a.part == 2 ? n * n_kv : 0));
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS) q_post_kernel(QsaDecQPost a, int n, int n_head, int idx_heads, RopeArgs ra) {
    q_post_dev<TAB>(a, n, n_head, idx_heads, ra, (int) blockIdx.x + (a.part == 2 ? n * n_head : 0));
}

RopeArgs rope_args(const RopeScaling& scaling) {
    RopeArgs ra;
    ra.theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    ra.freq_scale = k.freq_scale; ra.corr_low = k.corr_low; ra.corr_high = k.corr_high;
    ra.ext_factor = k.ext_factor; ra.mscale = k.attn_factor;
    ra.mtab = mrope_table();
    ra.rt = rope_table_for(scaling);
    return ra;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool qsa_dec_fused_supported(const QsaShapes& s) {
    return s.head_dim == HD && s.idx_dim == ID && s.idx_block == R && s.n_rot == ROT && s.n_head_kv > 0 &&
           s.page_size > 0 && KV_Q8_GROUP == 64;
}

void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr) {
        std::fprintf(stderr, "strata: qsa_dec_kv_post: unsupported geometry or scaling\n");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned kv_blocks = a.part == 2 ? 0u : (unsigned) (n * s.n_head_kv);
    const unsigned blocks = kv_blocks + (a.idx_raw != nullptr && a.part != 1 ? 1u : 0u);
    if (blocks == 0) return;
    const bool kv8 = a.k_q != nullptr;
    const auto st = (cudaStream_t) stream;
    if (ra.rt.cos != nullptr) {
        if (kv8)
            launch_pdl(kv_post_kernel<true, true>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head_kv,
                       (int) s.page_size, ra);
        else
            launch_pdl(kv_post_kernel<true, false>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head_kv,
                       (int) s.page_size, ra);
    } else {
        if (kv8)
            launch_pdl(kv_post_kernel<false, true>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head_kv,
                       (int) s.page_size, ra);
        else
            launch_pdl(kv_post_kernel<false, false>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head_kv,
                       (int) s.page_size, ra);
    }
    check("qsa_dec_kv_post");
}

void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr) {
        std::fprintf(stderr, "strata: qsa_dec_q_post: unsupported geometry or scaling\n");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned blocks =
        (unsigned) (n * ((a.part != 2 ? s.n_head : 0) + (a.q_idx != nullptr && a.part != 1 ? s.idx_n_head : 0)));
    if (blocks == 0) return;
    const auto st = (cudaStream_t) stream;
    if (ra.rt.cos != nullptr)
        launch_pdl(q_post_kernel<true>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head, (int) s.idx_n_head, ra);
    else
        launch_pdl(q_post_kernel<false>, dim3(blocks), dim3(THREADS), 0, st, a, n, (int) s.n_head, (int) s.idx_n_head, ra);
    check("qsa_dec_q_post");
}

}  // namespace strata::kernels

#endif  // !__HIPCC__
