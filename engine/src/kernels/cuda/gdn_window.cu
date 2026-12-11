// src/kernels/cuda/gdn_window.cu - Single-launch fused GDN recurrence + gated RMSNorm + q8_1 (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
// Built WITHOUT --use_fast_math, matching verify_kernels.cu.
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/gdn_window.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/core/emulate.hpp"

#ifndef STRATA_MID_DEV_ONLY
#ifndef CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING 1
#endif
#include <cooperative_groups.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

#ifndef STRATA_MID_DEV_ONLY
namespace cg = cooperative_groups;
#endif

namespace strata::kernels {
namespace {

constexpr int S = 128;
constexpr int RG = 4;
constexpr int RPG = S / RG;

struct GdnWinQ81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ void gdn_win_pdl_launch_dependents() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int MAXT>
__device__ __forceinline__ float conv_silu(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int t) {
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        win[j] = src < 3 ? hist[src] : xv[src - 3];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = xv[t];
    float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
    return sum / (1.0f + __expf(-sum));
}

template <int MAXT>
__device__ __forceinline__ float conv_silu_tree(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT],
                                                int t, const int32_t* par) {
    const int p1 = par[t];
    const int p2 = p1 >= 0 ? par[p1] : -1;
    const int p3 = p2 >= 0 ? par[p2] : -1;
    const float v2 = p1 >= 0 ? xv[p1] : hist[2];
    const float v1 = p2 >= 0 ? xv[p2] : (p1 >= 0 ? hist[2] : hist[1]);
    const float v0 = p3 >= 0 ? xv[p3] : (p2 >= 0 ? hist[2] : (p1 >= 0 ? hist[1] : hist[0]));
    float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xv[t] * w[3];
    return sum / (1.0f + __expf(-sum));
}

__host__ __device__ constexpr int rec_rows(int maxt) { return maxt <= 8 ? 8 : maxt; }

template <int M>
struct RecSmemCore {
    float qn[M][S], kn[M][S];
    float v[M][32];
    float red_kv[RG][32], red_o[RG][32];
    float part[2][M][RG];
    float g[M], b[M];
};

template <int NJ, int M = 8, bool SPLIT = false>
struct RecSmem : RecSmemCore<M> {
    float oc[M][32];
    float wsum[M][4];
    uint4 wab[2][32 * NJ];
};

template <int NJ, int M>
struct RecSmem<NJ, M, true> : RecSmemCore<M> {
    uint4 wab[2][32 * NJ];
};

template <int NJ>
__device__ __forceinline__ void ab_pair(const DecRecArgs& a, const uint4 (&w_sm)[2][32 * NJ], int t, int lane, float dt,
                                        float sa, float& alpha, float& beta) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float u = 0.0f, v = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
        const uint4 w = w_sm[0][j], z = w_sm[1][j];
        u = fmaf(__uint_as_float(w.x << 16), xa.x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
        u = fmaf(__uint_as_float(w.y << 16), xa.z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
        u = fmaf(__uint_as_float(w.z << 16), xb.x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
        u = fmaf(__uint_as_float(w.w << 16), xb.z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
        v = fmaf(__uint_as_float(z.x << 16), xa.x, v); v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
        v = fmaf(__uint_as_float(z.y << 16), xa.z, v); v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
        v = fmaf(__uint_as_float(z.z << 16), xb.x, v); v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
        v = fmaf(__uint_as_float(z.w << 16), xb.z, v); v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, o);
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    beta = 1.0f / (1.0f + __expf(-v));
    const float g = u + dt;
    const float sp = g > 20.0f ? g : log1pf(__expf(g));
    alpha = sp * sa;
}

__device__ __forceinline__ bool gdn_head_owns_qk(int head, int h_k, int h_v) {
#if defined(STRATA_GDN_PAIR_GROUPED)
    return (head % (h_v / h_k)) == 0;
#else
    (void) h_v;
    return head < h_k;
#endif
}

__device__ __forceinline__ void norm_q8(const DecRecArgs& a, int t, int head, int nvl, int rank, int lane, float oc,
                                        float ss, float gam, float z) {
    const int value_dim = S * nvl, col = rank * 32 + lane;
    const float scale = rsqrtf(ss / (float) S + a.eps);
    const float act = a.gate_act == GdnGate::Silu ? z / (1.0f + __expf(-z)) : 1.0f / (1.0f + __expf(-z));
    const float yv = oc * scale * gam * act;
    if (a.y) a.y[(size_t) t * value_dim + head * S + col] = yv;
    if (a.y16) a.y16[(size_t) t * value_dim + head * S + col] = __bfloat16_as_ushort(__float2bfloat16_rn(yv));
    float amax = fabsf(yv), sum = yv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    }
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    GdnWinQ81* blk = reinterpret_cast<GdnWinQ81*>(a.yq) + (size_t) t * (value_dim / 32) + head * (S / 32) + rank;
    blk->qs[lane] = q8_1_quant(yv, d, amax);
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ float sq32(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

#ifndef STRATA_MID_DEV_ONLY

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define GDN_WIN_NO_CLUSTERS 1
using GdnClusterPtr = void*;
#else
#define GDN_WIN_NO_CLUSTERS 0
using GdnClusterPtr = cg::cluster_group*;
#endif

#if !GDN_WIN_NO_CLUSTERS
template <int MAXT, int NJ, bool SPLIT, class Smem = RecSmem<NJ, rec_rows(MAXT), SPLIT>>
__device__ __forceinline__ void rec_block(const DecRecArgs& a, int T, int head, int rank, Smem& sm,
                                          GdnClusterPtr cluster) {
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    const int col = rank * 32 + lane;
    const int qh = STRATA_GDN_QH(head, a.h_k, a.h_v);
    const int qk = S * a.h_k;
    const int value_dim = S * a.h_v;
    const int C = a.C;

    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + head * S + col;
    float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wq[j] = a.conv_w[cq * 4 + j];
        wk[j] = a.conv_w[ck * 4 + j];
        wv[j] = a.conv_w[cv * 4 + j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        hq[j] = hist[cq * 3 + j];
        hk[j] = hist[ck * 3 + j];
        hv[j] = hist[cv * 3 + j];
    }
    for (int i = tid; i < 2 * 32 * NJ; i += S) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) head * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(&sm.wab[r][k])),
                     "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    [[maybe_unused]] const float gam = a.gamma[col];
    if (a.early_trigger) gdn_win_pdl_launch_dependents();
    {
        const float dt = a.dt[head], sa = a.ssm_a[head];
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if constexpr (SPLIT) {
            for (int t = rg; t < T; t += RG) {
                float al, be;
                ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
                if (lane == 0) { sm.g[t] = al; sm.b[t] = be; }
            }
#if !GDN_WIN_NO_CLUSTERS
        } else {
            asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
            asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
            for (int t = rank * RG + rg; t < T; t += 4 * RG) {
                float al, be;
                ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
                if (lane < 4) {
                    *cluster->map_shared_rank(&sm.g[t], lane) = al;
                    *cluster->map_shared_rank(&sm.b[t], lane) = be;
                }
            }
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
        }
    }
    pdl_wait();
#if !GDN_WIN_NO_CLUSTERS
    if constexpr (!SPLIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif

    float xq[MAXT], xk[MAXT], xv[MAXT];
    [[maybe_unused]] float zz[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * C + cv] : 0.0f;
        if constexpr (!SPLIT) zz[t] = t < T && rg == 0 ? a.z[(size_t) t * value_dim + head * S + col] : 0.0f;
    }

    float yq[MAXT], yk[MAXT];
    const bool is_tree = a.tree_parent != nullptr;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        yq[t] = is_tree ? conv_silu_tree<MAXT>(hq, wq, xq, t, a.tree_parent) : conv_silu<MAXT>(hq, wq, xq, t);
        yk[t] = is_tree ? conv_silu_tree<MAXT>(hk, wk, xk, t, a.tree_parent) : conv_silu<MAXT>(hk, wk, xk, t);
        float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        if (rg == 1) {
            const float yv = is_tree ? conv_silu_tree<MAXT>(hv, wv, xv, t, a.tree_parent) : conv_silu<MAXT>(hv, wv, xv, t);
            sm.v[t][lane] = yv;
            a.h[(size_t) t * C + cv] = yv;
        }
    }
    __syncthreads();
    const bool write_qk = rank == 0 && gdn_head_owns_qk(head, a.h_k, a.h_v);
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk) {
            a.h[(size_t) t * C + cq] = yq[t];
            a.h[(size_t) t * C + ck] = yk[t];
        }
    }
    if (tid < T) {
        if (rank == 0) a.gate[(size_t) tid * a.h_v + head] = sm.g[tid];
        if (rank == 1) a.beta[(size_t) tid * a.h_v + head] = sm.b[tid];
    }
    __syncthreads();

    [[maybe_unused]] float wsum_t = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[rg][lane] = kv;
        __syncthreads();
        const float kv_col = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[rg][lane] = o;
        __syncthreads();
        if (rg == 0) {
            const float oc = (sm.red_o[0][lane] + sm.red_o[1][lane] + sm.red_o[2][lane] + sm.red_o[3][lane]) *
                             rsqrtf((float) S);
            if constexpr (SPLIT) {
                a.o[(size_t) t * value_dim + head * S + col] = oc;
            } else {
                const float sq_part = sq32(oc);
                sm.oc[t][lane] = oc;
                if (lane == t) wsum_t = sq_part;
            }
        }
    }
    if constexpr (SPLIT) {
        if (a.single_in_place && T == 1) {
            float* sb = const_cast<float*>(a.state) + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) sb[r * row_stride] = s[r];
        }
    }
    if constexpr (!SPLIT) {
#if !GDN_WIN_NO_CLUSTERS
        if (rg == 0) {
#pragma unroll
            for (int t0 = 0; t0 < MAXT; t0 += 8) {
                const int t = t0 + lane / 4, r = lane % 4;
                const float v = __shfl_sync(0xffffffffu, wsum_t, t & 31);
                if (t < T) *cluster->map_shared_rank(&sm.wsum[t][rank], r) = v;
            }
        }
        cluster->sync();
        if (rg == 0) {
#pragma unroll
            for (int t = 0; t < MAXT; ++t) {
                if (t >= T) break;
                const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
                norm_q8(a, t, head, a.h_v, rank, lane, sm.oc[t][lane], ss, gam, zz[t]);
            }
        }
#endif
    }
}
#endif  // !GDN_WIN_NO_CLUSTERS

template <int MAXT, int NJ>
__global__ void
#if !GDN_WIN_NO_CLUSTERS
__cluster_dims__(4, 1, 1)
#endif
__launch_bounds__(S) rec_kernel(const DecRecArgs a, int T) {
#if !GDN_WIN_NO_CLUSTERS
    __shared__ RecSmem<NJ, rec_rows(MAXT)> sm;
    cg::cluster_group cl = cg::this_cluster();
    rec_block<MAXT, NJ, false>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
#elif defined(__CUDA_ARCH__)
    (void) a;
    (void) T;
    __trap();
#endif
}

template <int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_split_kernel(const DecRecArgs a, int T) {
#if !GDN_WIN_NO_CLUSTERS
    __shared__ RecSmem<NJ, rec_rows(MAXT), true> sm;
    rec_block<MAXT, NJ, true>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, nullptr);
#elif defined(__CUDA_ARCH__)
    (void) a;
    (void) T;
    __trap();
#endif
}

__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) gdn_win_pdl_launch_dependents();
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}

bool gdn_win_sm90_ok() noexcept {
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, rec_kernel<4, 8>) == cudaSuccess &&
                        fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        (void) cudaGetLastError();
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

template <template <int, int> class K, int NJ, class L>
void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f);
    else if (max_t <= 4) launch(K<4, NJ>::f);
    else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}

template <template <int, int> class K, class L>
void by_width(int n_embd, int max_t, L launch) {
    if (n_embd == 2048) by_rows<K, 8>(max_t, launch);
    else if (n_embd == 2560) by_rows<K, 10>(max_t, launch);
    else by_rows<K, 20>(max_t, launch);
}

template <int MAXT, int NJ>
struct RecK {
    static constexpr auto f = rec_kernel<MAXT, NJ>;
};
template <int MAXT, int NJ>
struct SplitK {
    static constexpr auto f = rec_split_kernel<MAXT, NJ>;
};

#endif  // !STRATA_MID_DEV_ONLY
}  // namespace

#ifndef STRATA_MID_DEV_ONLY

bool dec_gdn_rec_supported(int n_embd) {
    return gdn_win_sm90_ok() && (n_embd == 2048 || n_embd == 2560 || n_embd == 5120);
}

bool dec_gdn_rec_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_FUSED_REC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on && gdn_win_sm90_ok();
}

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0) {
        std::fprintf(stderr, "strata: dec_gdn_rec: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: dec_gdn_rec: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 ||
        !a.o) {
        std::fprintf(stderr, "strata: dec_gdn_rec_split: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: dec_gdn_rec_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * a.h_v + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: dec_gdn_rec_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

#endif  // !STRATA_MID_DEV_ONLY
}  // namespace strata::kernels
