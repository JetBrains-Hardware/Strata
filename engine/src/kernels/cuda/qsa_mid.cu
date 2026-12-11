// src/kernels/cuda/qsa_mid.cu - see include/strata/kernels/qsa_mid.hpp.
//
// Ported/adapted from jesdga95/basalt (MIT License).
// Its own translation unit: dense_tc.cu's device code without its host side. Built WITHOUT --use_fast_math.
#include "strata/kernels/qsa_mid.hpp"
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/pdl.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#define STRATA_MID_DEV_ONLY 1
#include "dense_tc.cu"
#undef STRATA_MID_DEV_ONLY

namespace strata::kernels {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// dense_tc_tile_block over the tiles of one half: the block's tile i is the half's tile j = blk + i * nblk, which is
// the projection's tile 32 * (j / 16) + 16 * half + j % 16; every step of a tile matches dense_tc_tile_block. Two tiles
// in flight per block. early: dependents are released at the start, else once the last tile is read.
template <int TYPE>
__device__ __forceinline__ void qproj_half_block(int blk, int nblk, int half, bool early, uint8_t* smem,
                                                 const uint8_t* __restrict__ w, const uint8_t* x,
                                                 float* y, int n_in, int n_out, int ncols) {
    constexpr int NS = 2;
    constexpr int SB = Fmt<TYPE>::SB, CB = 2 * SB;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
    float* red = reinterpret_cast<float*>(smem + 128);  // [warp][row][column]
    uint32_t* gw = reinterpret_cast<uint32_t*>(smem + 128 + 8 * 16 * kMaxCols * 4);
    uint8_t* slots = reinterpret_cast<uint8_t*>(gw) + (TYPE == 21 ? 2048 : 0);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, sbi = hb >> 1, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, tb = 16 * row_bytes, ts = 16 * row_bytes;
    const int ntiles = n_out / 32;  // the half's tiles
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    if (early) dtc_pdl_launch_dependents();
    auto tile_of = [&](int i) {
        const int j = blk + i * nblk;
        return 32 * (j / 16) + 16 * half + j % 16;
    };
    auto issue = [&](int i) {
        const int tile = tile_of(i);
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(slots + (size_t) (i % NS) * ts);
        const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % NS));
        const uint32_t bytes = (uint32_t) ((16 * row_bytes + 15) & ~15);
        if (lane == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"(bytes) : "memory");
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(sb), "l"(w + (size_t) tile * tb), "r"(bytes), "r"(bb) : "memory");
        }
    };
    const uint32_t* grid = nullptr;
    if constexpr (TYPE == 21) {
        for (int i = tid; i < 512; i += 256) gw[i] = iq3s_grid[i];
        grid = gw;
    }
    if (wp == 0) {
        if (lane == 0) {
            for (int q = 0; q < NS; ++q)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t) __cvta_generic_to_shared(bar + q)));
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncwarp();
        for (int i = 0; i < NS && i < mine; ++i) issue(i);
    }
    __syncthreads();
    pdl_wait();
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if constexpr (TYPE == 23) { t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3]; }
    for (int i = 0; i < mine; ++i) {
        const int row0 = tile_of(i) * 16;
        {
            uint32_t done = 0;
            const uint32_t bb = (uint32_t) __cvta_generic_to_shared(bar + (i % NS)), par = (uint32_t) (i / NS) & 1u;
            do {
                asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                             " selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb), "r"(par) : "memory");
            } while (!done);
        }
        const uint8_t* slot = slots + (size_t) (i % NS) * ts;
        const uint8_t* rowA = slot + g * row_bytes + sbi * SB;
        const uint8_t* rowB = slot + (g + 8) * row_bytes + sbi * SB;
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
        if (!early && i == mine - 1) dtc_pdl_launch_dependents();
        __syncthreads();  // the slot is read and the warp sums are in
        if (wp == 0 && i + NS < mine) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + NS);
        }
        if (tid < 16 * kMaxCols) {
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (col < ncols) {
                const float* rr = red + row * kMaxCols + col;
                constexpr int WS = 16 * kMaxCols;  // one warp's sums
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                y[(size_t) col * n_out + row0 + row] = v;
            }
        }
        __syncthreads();  // the sums are read
    }
    if (!early && mine == 0) dtc_pdl_launch_dependents();
}
#endif

template <int TYPE>
__global__ void __launch_bounds__(256) qproj_half_kernel(const uint8_t* __restrict__ w, const uint8_t* x,
                                                         float* y, int n_in, int n_out, int ncols, int half) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem_qh[];
    qproj_half_block<TYPE>((int) blockIdx.x, (int) gridDim.x, half, half == 1, smem_qh, w, x, y, n_in, n_out, ncols);
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

int sb_of(int type) {
    switch (type) {
        case 8: return Fmt<8>::SB;
        case 11: return Fmt<11>::SB;
        case 12: return Fmt<12>::SB;
        case 13: return Fmt<13>::SB;
        case 14: return Fmt<14>::SB;
        case 21: return Fmt<21>::SB;
        case 23: return Fmt<23>::SB;
        case 42: return Fmt<42>::SB;
        default: return 0;
    }
}

int qh_sms_now() {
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

int qh_opt_in_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        std::fprintf(stderr, "strata: qsa_qproj_half: device %d out of range\n", dev);
        std::abort();
    }
    return dev;
}

template <int TYPE>
void launch_half(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half, int blocks,
                 cudaStream_t s) {
    const int smem = 128 + 8 * 16 * kMaxCols * 4 + (TYPE == 21 ? 2048 : 0) + 2 * 16 * ((n_in / 256) * Fmt<TYPE>::SB);
    static std::atomic<bool> attr[64];
    const int dev = qh_opt_in_device();
    if (!attr[dev].load(std::memory_order_acquire)) {
        const cudaError_t ae =
            cudaFuncSetAttribute(qproj_half_kernel<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
        if (ae != cudaSuccess) {
            std::fprintf(stderr, "strata: qsa_qproj_half: shared-memory opt-in failed: %s\n", cudaGetErrorString(ae));
            std::abort();
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const int ntiles = n_out / 32;
    const int sms = qh_sms_now();
    // the gate half's share of the SMs leaves the attention's selection and chunk blocks the rest
    int grid = blocks > 0 ? blocks : (half == 0 ? sms : (3 * sms + 4) / 8);
    if (grid > ntiles) grid = ntiles;
    launch_pdl(qproj_half_kernel<TYPE>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, half);
}

}  // namespace

bool qsa_qproj_half_supported(int type, const void* w, int n_in, int n_out) {
    if (!dense_tc_enabled() || !dense_tc_supported(type, n_in, n_out, w)) return false;
    const int sb = sb_of(type);
    if (sb == 0 || n_in % 512 != 0 || n_out % 512 != 0 || ((uintptr_t) w & 15) != 0) return false;
    // dense_tc's whole-tile layout for this shape: more tiles than SMs (not the one-tile path), two tiles in 90 KB,
    // and enough SMs to run the gate half beside the attention
    const int sms = qh_sms_now();
    return sms >= 128 && (n_out + 15) / 16 > sms && 2 * 16 * (n_in / 256) * sb <= 90 * 1024;
}

void qsa_qproj_half(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half,
                    int blocks, void* stream) {
    if (!qsa_qproj_half_supported(type, w, n_in, n_out) || ncols < 1 || ncols > kMaxCols || (half != 0 && half != 1) ||
        ((uintptr_t) x & 3) != 0) {
        std::fprintf(stderr, "strata: qsa_qproj_half: type %d n_in %d n_out %d ncols %d not supported\n", type, n_in,
                     n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    switch (type) {
        case 8: launch_half<8>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 11: launch_half<11>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 12: launch_half<12>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 13: launch_half<13>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 14: launch_half<14>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 21: launch_half<21>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 23: launch_half<23>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        default: launch_half<42>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: qsa_qproj_half: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels

#endif  // !__HIPCC__
