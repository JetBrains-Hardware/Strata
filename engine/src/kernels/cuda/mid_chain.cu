// src/kernels/cuda/mid_chain.cu - Persistent cooperative GDN middle kernel (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
// Built WITHOUT --use_fast_math, matching dense_tc.cu and gdn_window.cu.
#include "strata/core/geometry.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/mid_chain.hpp"
#include "strata/kernels/dense_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if !defined(__HIPCC__)

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#define STRATA_MID_DEV_ONLY 1
#include "dense_tc.cu"
#include "gdn_window.cu"
#undef STRATA_MID_DEV_ONLY

#include "mid_chain_tma.cuh"
#include "mid_chain_bound.cuh"

// Select compiled geometry variant so no unused geometry SASS is loaded into VRAM.
static constexpr int kMidGeomN = (int) strata::core::kCompiledGeometry.n_embd;
static constexpr int kMidGeomHV = (int) strata::core::kCompiledGeometry.ssm_v_heads;
static constexpr int kMidGeomHK = (int) strata::core::kCompiledGeometry.ssm_k_heads;
static constexpr int kMidGeomS = (int) strata::core::kCompiledGeometry.ssm_state_size;

#if defined(STRATA_GEOMETRY_FILE)
// Unknown custom geometry: fall back cleanly unless matched below.
#endif

// Determine compile-time MID_N / MID_HV for supported geometries (q4_lite: 2048/32, flash_next: 2560/48).
namespace strata_mid_select {
constexpr bool kIsA3B = (kMidGeomN == 2048 && kMidGeomHV == 32 && kMidGeomHK == 16 && kMidGeomS == 128);
constexpr bool kIsFN = (kMidGeomN == 2560 && kMidGeomHV == 48 && kMidGeomHK == 16 && kMidGeomS == 128);
constexpr bool kSupportedGeom = kIsA3B || kIsFN;
constexpr int kN = kIsA3B ? 2048 : 2560;
constexpr int kHV = kIsA3B ? 32 : 48;
constexpr int kTuned = kIsFN ? 1 : 0;
constexpr int kSplit = kIsA3B ? -4 : -1;
}  // namespace strata_mid_select

#define MID_N strata_mid_select::kN
#define MID_HV strata_mid_select::kHV
#define MID_TUNED strata_mid_select::kTuned
#define MID_SPLIT strata_mid_select::kSplit

using namespace strata::kernels;
#include "mid_chain_kernel.cuh"

namespace mkmid {

struct MP {
    Geo geo;
    int T;
    const uint8_t* xq;
    const uint8_t *wq, *wz, *wo;
    DecRecArgs rec;
    float *qkv, *z;
    float* bo;
    float* abv;
    unsigned* cnt;
    unsigned par;
    int out;
    TmaDesc stm;
    int in_place;
    int rflag;
};

constexpr int NFLG = P_NTQ + 1;
constexpr int FLG0 = 2 * NCTR + 1;

struct MPerm {
    uint64_t slot[P_SLOTS], ofull, oxbar, rbar;
    uint32_t grid[512];
    const uint8_t *lwq, *lwz, *lwo, *lyq;
    float* lbo;
    DecRecArgs ra;
    Geo geo;
    int vb;
};
static_assert(sizeof(MPerm) <= 4096, "MPerm exceeds tail");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void m_tile(const MP& p, const MPerm& L, int tile, const uint8_t*& src, int& bytes,
                                       int& type, float*& y, int& n_out, int& row0) {
    if (tile < P_NTQ) {
        src = L.lwq + (size_t) tile * L.geo.tbq;
        bytes = L.geo.tbq;
        type = L.geo.tq;
        y = p.qkv;
        n_out = P_NQ;
        row0 = tile * 16;
    } else {
        const int t = tile - P_NTQ;
        src = L.lwz + (size_t) t * L.geo.tbz;
        bytes = L.geo.tbz;
        type = L.geo.tz;
        y = p.z;
        n_out = P_NZ;
        row0 = t * 16;
    }
}

__device__ __forceinline__ void m_fill(const MP& p, MPerm& P, const PSplit& ps, int k, char* sm) {
    const uint8_t* s;
    int by, ty, no, r0;
    float* y;
    m_tile(p, P, ps.tile(k), s, by, ty, y, no, r0);
    const int sl = k % P.geo.ns;
    mbar_expect_tx(&P.slot[sl], by);
    bulk_w2s(sm + (size_t) sl * P.geo.slotb, s, by, &P.slot[sl]);
}
#endif

template <int TM, int FQ, int FZ, int FO>
__global__ void __launch_bounds__(CT, 1) k_mid(const __grid_constant__ MP p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int T = TM <= RXT ? TM : p.T;
    extern __shared__ __align__(128) char sm_dyn[];
    char* sm = sm_dyn;
    MPerm& P = *reinterpret_cast<MPerm*>(sm + OFF_PERM);
    RecS& RS_ = *reinterpret_cast<RecS*>(sm + OFF_REC);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, G = gridDim.x;
    unsigned tk = 0;
    if (tid == 0) tk = atomicInc(&p.cnt[2 * NCTR], (unsigned) (G - 1));
    if (tid == 0) {
        for (int s = 0; s < P_SLOTS; ++s) mbar_init(&P.slot[s], 1);
        mbar_init(&P.ofull, 1);
        mbar_init(&P.oxbar, 1);
        mbar_init(&P.rbar, 1);
    }
    {
        constexpr int NR = (int) (sizeof(DecRecArgs) / 4);
        static_assert(NR <= CT, "argument batch");
        int v = 0;
        if (tid < NR) v = reinterpret_cast<const int*>(&p.rec)[tid];
        for (int i = tid; i < 512; i += CT) P.grid[i] = iq3s_grid[i];
        if (tid < NR) reinterpret_cast<int*>(&P.ra)[tid] = v;
        if (tid == 0) {
            P.geo = p.geo;
            P.lwq = p.wq;
            P.lwz = p.wz;
            P.lwo = p.wo;
            P.lyq = static_cast<const uint8_t*>(p.rec.yq);
            P.lbo = p.bo;
        }
    }
    if (tid == 0) P.vb = (int) (tk % (unsigned) G);
    __syncthreads();
    const int b = P.vb;
    unsigned PH = 0;
    unsigned* c = p.cnt + (size_t) p.par * NCTR;
    unsigned* flg = p.cnt + FLG0 + (size_t) p.par * NFLG;
    const bool full = MID_TUNED && G == R_CTA0 + R_HV;
    const bool split = G == R_CTA0 + R_HV || (MID_SPLIT == -4 && G >= 2 * R_HV);
    const PSplit ps = full ? p_split(b, G, -3) : p_split(b, G, split ? MID_SPLIT : -1);
    const int mine = ps.n;
    const int rec_n = G < R_HV ? G : R_HV, rec0 = G - rec_n;
    const bool rec_role = b >= rec0;
    const int nab_tot = (R_HV * 2 * T + 7) / 8;
    const int nab = full ? (nab_tot < 40 ? nab_tot : 40) : (nab_tot < G ? nab_tot : G);
    const int n_heads = rec_role ? (R_HV - (b - rec0) + rec_n - 1) / rec_n : 0;
    constexpr int O_TILES = O_NOUT / 16;
    const int n_out = p.out != 0 && b < O_TILES ? (O_TILES - b + G - 1) / G : 0;
    const bool out_role = n_out > 0;

    if (tid == 0) {
        pfence();
        for (int k = 0; k < P.geo.ns && k < mine; ++k) m_fill(p, P, ps, k, sm);
    }
    if (rec_role && tid == 96) {
        const int head = b - rec0, qh = STRATA_GDN_QH(head, R_HK, R_HV), qk = S * R_HK;
        const float* st0 = p.rec.state;
        const float* hist = st0 + (size_t) S * R_HV * S;
        pf_l2(st0 + (size_t) head * S * S, (size_t) S * S * 4);
        pf_l2(hist + (size_t) qh * S * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (qk + qh * S) * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (2 * qk + head * S) * 3, (size_t) S * 3 * 4);
    }
    auto out_req = [&](int ot) {
        pfence();
        mbar_expect_tx(&P.ofull, 16 * P.geo.orb);
        for (int r = 0; r < 16; ++r)
            bulk_w2s(sm + r * P.geo.ors, P.lwo + (size_t) (ot * 16 + r) * P.geo.orow, P.geo.orb, &P.ofull);
        if constexpr (FO == 8) {
            if (P.geo.orow > P.geo.orb)
                for (int r = 0; r < 16; ++r)
                    pf_l2(P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + P.geo.orb, P.geo.orow - P.geo.orb);
        }
        if (ot + G < O_TILES) pf_l2(P.lwo + (size_t) ((ot + G) * 16) * P.geo.orow, (size_t) 16 * P.geo.orow);
    };
    pdl_wait();
    if (b == 0 && tid == 0)
        for (int k = 0; k < NCTR; ++k) p.cnt[(1 - p.par) * NCTR + k] = 0;
    if (b == 0 && p.rflag != 0)
        for (int k = tid; k < NFLG; k += CT) p.cnt[FLG0 + (1 - p.par) * NFLG + k] = 0;
    dtc_pdl_launch_dependents();

    // ======== pair (qkv + z projections + alpha/beta gates)
    {
        const int gi = wp >> 3, lw = wp & 7, ltid = tid & 255, g = lane >> 2, t = lane & 3;
        const int hb = lw & 3, n = hb & 1, nchunk = P_NIN / 512, nb32 = P_NIN / 32;
        float* gred = reinterpret_cast<float*>(sm + OFF_PRED) + gi * 1024;
        XFrag xs[3];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (mine > 0 && (lw >> 2) + 2 * j < nchunk)
                pair_xfrag_cg(xs[j], (lw >> 2) + 2 * j, hb, g, t, p.xq, nb32, T);
        auto ab_jobs = [&]() {
            const int j0 = full ? (b - Q3_0) * 8 : b * 8, js = full ? 320 : G * 8;
            for (int j = j0 + lw; j < R_HV * 2 * T; j += js) {
                const int head = j / (2 * T), r = j % (2 * T);
                const float v = ab_one_g(P.ra, head, (r & 1) != 0, r >> 1, lane);
                if (lane == 0) p.abv[head * 2 * XT + r] = v;
            }
            barn(2 + gi, 256);
            if (p.rflag != 0 && ltid == 0 && j0 < R_HV * 2 * T) redrel(&flg[P_NTQ]);
        };
        const bool no_qkv = gi >= mine || ps.tile(gi) >= P_NTQ;
        if (!full && gi == 1 && no_qkv) ab_jobs();
        if (ltid == 0 && no_qkv) redrel(&c[C_PAIR]);
        for (int k = gi; k < mine; k += 2) {
            const int ns = P.geo.ns, slot = k % ns;
            const uint8_t* s;
            int by, ty, no, row0;
            float* y;
            m_tile(p, P, ps.tile(k), s, by, ty, y, no, row0);
            mwait(&P.slot[slot], ((PH >> (PB_SLOT + slot)) ^ (unsigned) (k / ns)) & 1u);
            const uint8_t* sl = reinterpret_cast<const uint8_t*>(sm) + (size_t) slot * P.geo.slotb;
            const int row_bytes = (P_NIN / 256) * sb_bytes(ty);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            by_tq_tz<FQ, FZ>(ty, P.geo.tq, [&](auto TY) {
                pair_terms_xr<decltype(TY)::value>(acc, sl + g * row_bytes, sl + (g + 8) * row_bytes, lw, hb, n, t,
                                                   nchunk, xs, P.grid);
            });
            float* rw = gred + lw * 16 * kMaxCols;
            rw[g * kMaxCols + 2 * t] = acc[0];
            rw[g * kMaxCols + 2 * t + 1] = acc[1];
            rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
            rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
            barn(2 + gi, 256);
            const bool qrel = ps.tile(k) < P_NTQ && (k + 2 >= mine || ps.tile(k + 2) >= P_NTQ);
            if (ltid == 0 && k + ns < mine && !qrel) {
                pfence();
                m_fill(p, P, ps, k + ns, sm);
            }
            if (ltid < 16 * kMaxCols) {
                const int row = ltid / kMaxCols, col = ltid % kMaxCols;
                if (col < T) {
                    const float* rr2 = gred + row * kMaxCols + col;
                    constexpr int WS = 16 * kMaxCols;
                    const float v = ((rr2[0] + rr2[4 * WS]) + (rr2[WS] + rr2[5 * WS])) +
                                    ((rr2[2 * WS] + rr2[6 * WS]) + (rr2[3 * WS] + rr2[7 * WS]));
                    y[(size_t) col * no + row0 + row] = v;
                }
            }
            barn(2 + gi, 256);
            if (gi == 1 && (full ? (b >= Q3_0 && b < Q3_0 + 40 && k == 1) : qrel)) ab_jobs();
            if (ltid == 0 && qrel) redrel(&c[C_PAIR]);
            if (p.rflag != 0 && ltid == 0 && ps.tile(k) < P_NTQ) redrel(&flg[ps.tile(k)]);
            if (ltid == 0 && k + ns < mine && qrel) {
                pfence();
                m_fill(p, P, ps, k + ns, sm);
            }
        }
        if (ltid == 0) redrel(&c[C_PZ]);
        for (int k = 0; k < mine; ++k) PH ^= 1u << (PB_SLOT + k % P.geo.ns);
        cbar();
    }

    // ======== stage out tile into smem while rec heads run
    if (out_role && !rec_role && tid == 32) out_req(b);

    // ======== rec (conv1d + SiLU + L2 norm + TMA state + recurrence + gated RMSNorm + q8_1)
    for (int hi = 0; hi < n_heads; ++hi) {
        const DecRecArgs& a = P.ra;
        const int head = b - rec0 + hi * rec_n;
        const int rank = tid / 128, ltid = tid % 128, rg = ltid / 32, bid = 8 + rank, col = rank * 32 + lane;
        const int qh = STRATA_GDN_QH(head, a.h_k, a.h_v);
        const int qk = S * a.h_k, value_dim = S * a.h_v, Cc = a.C;
        const int cq = qh * S + ltid, ck = qk + qh * S + ltid, cv = 2 * qk + head * S + col;
        float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
        {
            const float* hist = a.state + (size_t) S * a.h_v * S;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wq[j] = __ldg(a.conv_w + cq * 4 + j);
                wk[j] = __ldg(a.conv_w + ck * 4 + j);
                wv[j] = __ldg(a.conv_w + cv * 4 + j);
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                hq[j] = hist[cq * 3 + j];
                hk[j] = hist[ck * 3 + j];
                hv[j] = hist[cv * 3 + j];
            }
        }
        const float gam = __ldg(a.gamma + col);
        if (p.rflag != 0) {
            if (wp == 0) {
                const int sec = lane >> 3;
                const int tl = (sec == 0 ? qh * S : sec == 1 ? qk + qh * S : 2 * qk + head * S) / 16 + (lane & 7);
                const unsigned* w = lane < 24 ? flg + tl : flg + P_NTQ;
                const unsigned need = lane < 24 ? 1u : (unsigned) nab;
                const bool act = lane <= 24;
                if (!__all_sync(0xffffffffu, !act || ldacq(w) >= need)) {
                    const unsigned long long t0_ = mid_mkb_now();
                    while (!__all_sync(0xffffffffu, !act || ldacq(w) >= need))
                        if (mid_mkb_now() - t0_ > strata::kernels::kWaitPollNs && mid_mkb_give_up(t0_, 2, __LINE__))
                            break;
                }
            }
        } else if (tid == 0) {
            spin_ge(&c[C_PAIR], (unsigned) (2 * G));
        }
        cbar();
        if (rg == 0 && lane < 2 * T) {
            const float v = __uint_as_float(ldca32(p.abv + head * 2 * XT + lane));
            ((lane & 1) ? RS_.b[rank] : RS_.g[rank])[lane >> 1] = v;
        }
        float xq[TM], xk[TM], xv[TM], zz[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * Cc + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * Cc + ck] : 0.0f;
            xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * Cc + cv] : 0.0f;
            zz[t] = 0.0f;
        }
        if (tid == 0) {
            pfence();
            mbar_expect_tx(&P.rbar, S * S * 4);
            tma_2d(sm, reinterpret_cast<const CUtensorMap*>(&p.stm), head * S, 0, &P.rbar);
        }
        float yq[TM], yk[TM], yv[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            yq[t] = conv_silu_x(hq, wq, xq, t);
            yk[t] = conv_silu_x(hk, wk, xk, t);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) {
                RS_.part[rank][0][t][rg] = sq;
                RS_.part[rank][1][t][rg] = sk;
            }
            if (rg == 1) {
                yv[t] = conv_silu_x(hv, wv, xv, t);
                if (t < RXT) RS_.v[rank][t][lane] = yv[t];
                a.h[(size_t) t * Cc + cv] = yv[t];
            }
        }
        barn(bid, 128);
        const bool write_qk = rank == 0 && gdn_head_owns_qk(head, a.h_k, a.h_v);
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t >= T) break;
            const float ssq =
                RS_.part[rank][0][t][0] + RS_.part[rank][0][t][1] + RS_.part[rank][0][t][2] + RS_.part[rank][0][t][3];
            const float ssk =
                RS_.part[rank][1][t][0] + RS_.part[rank][1][t][1] + RS_.part[rank][1][t][2] + RS_.part[rank][1][t][3];
            yq[t] *= rsqrtf(ssq + a.eps);
            yk[t] *= rsqrtf(ssk + a.eps);
            if (rank == 0 && t < RXT) {
                RS_.qn[t][ltid] = yq[t];
                RS_.kn[t][ltid] = yk[t];
            }
            if (write_qk) {
                a.h[(size_t) t * Cc + cq] = yq[t];
                a.h[(size_t) t * Cc + ck] = yk[t];
            }
        }
        if (ltid < T) {
            if (rank == 0) a.gate[(size_t) ltid * a.h_v + head] = RS_.g[rank][ltid];
            if (rank == 1) a.beta[(size_t) ltid * a.h_v + head] = RS_.b[rank][ltid];
        }
        MW(&P.rbar, PB_REC);
        float sreg[RPG];
        {
            const float* stile = reinterpret_cast<const float*>(sm);
#pragma unroll
            for (int r = 0; r < RPG; ++r) sreg[r] = stile[(rg * RPG + r) * S + col];
        }
        cbar();
        if (out_role && hi == n_heads - 1 && tid == 32) out_req(b);
        float wsum_t = 0.0f;
        for (int t = 0; t < T; ++t) {
            if (TM > RXT && t == RXT) {
                cbar();
#pragma unroll
                for (int u = RXT; u < TM; ++u) {
                    if (u >= T) break;
                    if (rank == 0) {
                        RS_.qn[u - RXT][ltid] = yq[u];
                        RS_.kn[u - RXT][ltid] = yk[u];
                    }
                    if (rg == 1) RS_.v[rank][u - RXT][lane] = yv[u];
                }
                cbar();
            }
            const int ts = TM > RXT && t >= RXT ? t - RXT : t;
            const float gg = __expf(RS_.g[rank][t]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(sreg[r], RS_.kn[ts][rg * RPG + r], kv);
            RS_.red_kv[rank][rg][lane] = kv;
            barn(bid, 128);
            const float kv_col = RS_.red_kv[rank][0][lane] + RS_.red_kv[rank][1][lane] + RS_.red_kv[rank][2][lane] +
                                 RS_.red_kv[rank][3][lane];
            const float delta = (RS_.v[rank][ts][lane] - gg * kv_col) * RS_.b[rank][t];
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                sreg[r] = fmaf(gg, sreg[r], RS_.kn[ts][rg * RPG + r] * delta);
                o = fmaf(sreg[r], RS_.qn[ts][rg * RPG + r], o);
            }
            RS_.red_o[rank][rg][lane] = o;
            barn(bid, 128);
            if (rg == 0)
                RS_.oc[rank][t][lane] =
                    (RS_.red_o[rank][0][lane] + RS_.red_o[rank][1][lane] + RS_.red_o[rank][2][lane] +
                     RS_.red_o[rank][3][lane]) *
                    rsqrtf((float) S);
        }
        if (p.in_place != 0 && T == 1) {
            float* sb = const_cast<float*>(a.state) + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) sb[r * (size_t) a.h_v * S] = sreg[r];
        }
        if (rg == 0)
            for (int t = 0; t < T; ++t) {
                const float sq_part = sq32(RS_.oc[rank][t][lane]);
                if (lane == t) wsum_t = sq_part;
            }
        if (rg == 0 && lane < T) RS_.wsum[lane][rank] = wsum_t;
        if (tid == 0) spin_ge(&c[C_PZ], (unsigned) (2 * G));
        cbar();
        if (rg == 0)
#pragma unroll
            for (int t = 0; t < TM; ++t) zz[t] = t < T ? a.z[(size_t) t * value_dim + head * S + col] : 0.0f;
        if (rg == 0) {
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t >= T) break;
                const float ss = RS_.wsum[t][0] + RS_.wsum[t][1] + RS_.wsum[t][2] + RS_.wsum[t][3];
                norm_q8(a, t, head, a.h_v, rank, lane, RS_.oc[rank][t][lane], ss, gam, zz[t]);
            }
        }
        cbar();
        if (tid == 0) redrel(&c[C_REC]);
    }

    // ======== out (ssm_out projection)
    if (out_role) {
        const int g = lane >> 2, t = lane & 3, nb32 = O_NIN / 32;
        const int ors = P.geo.ors, osb = sb_bytes(P.geo.to);
        constexpr int RC = o_rc(TM);
        constexpr bool Q8_SPLIT2 = FO == 8 && O_NIN > 512 * O_Q8_SMEM_CH;
        constexpr bool oxs_fixed =
            FO != 0 && TM <= RXT && make_geo(23, 23, FO, RC).ox + TM * (O_NIN / 32) * kQ81 <= OFF_PERM;
        const bool oxs = FO != 0 && TM <= RXT ? oxs_fixed : P.geo.ox + T * nb32 * kQ81 <= OFF_PERM;
        const uint8_t* xsm = oxs ? reinterpret_cast<const uint8_t*>(sm + P.geo.ox) : P.lyq;
        float* red = reinterpret_cast<float*>(sm + P.geo.ored);
        if (oxs) {
            if (tid == 0) hop_copy(&c[C_REC], R_HV, sm + P.geo.ox, P.lyq, (unsigned) (T * nb32 * kQ81), &P.oxbar);
            MW(&P.oxbar, PB_OX);
        } else {
            if (tid == 0) spin_ge(&c[C_REC], R_HV);
            cbar();
        }
#pragma unroll 1
        for (int oj = 0; oj < n_out; ++oj) {
            const int ot = b + oj * G;
            MW(&P.ofull, PB_OW);
            const uint8_t* slot = reinterpret_cast<const uint8_t*>(sm);
            if constexpr (Q8_SPLIT2) {
                if (wp < 8) {
                    const int hb = wp & 3, ks = wp >> 2, sbi = hb >> 1, n = hb & 1;
                    const uint8_t* rowA = slot + g * ors + sbi * osb;
                    const uint8_t* rowB = slot + (g + 8) * ors + sbi * osb;
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
                    for (int j = 0; j < O_NIN / 1024; ++j) {
                        const int cch = 2 * j + ks;
                        XFrag xf;
#pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int k = 16 * cch + 4 * hb + k4;
                            xf.b0[k4] = xf.b1[k4] = 0;
                            if (g < T) {
                                const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                                if (oxs) {
                                    xf.b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                    xf.b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                                } else {
                                    xf.b0[k4] = ldca32(xb + 4 + 4 * t);
                                    xf.b1[k4] = ldca32(xb + 20 + 4 * t);
                                }
                            }
#pragma unroll
                            for (int e2 = 0; e2 < 2; ++e2) {
                                const int col = 2 * t + e2;
                                const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                                xf.d8[k4][e2] =
                                    col < T ? (oxs ? __low2float(*reinterpret_cast<const half2*>(xd))
                                                   : __half2float(__ushort_as_half(ldca16(xd))))
                                            : 0.0f;
                            }
                        }
                        constexpr int SB = Fmt<8>::SB;
                        const uint8_t* pp[2] = {rowA + cch * 2 * SB, rowB + cch * 2 * SB};
                        if (cch >= O_Q8_SMEM_CH) {
                            const uint8_t* gw = P.lwo + (size_t) (ot * 16) * P.geo.orow + sbi * osb + cch * 2 * SB;
                            pp[0] = gw + (size_t) g * P.geo.orow;
                            pp[1] = gw + (size_t) (g + 8) * P.geo.orow;
                        }
                        half_sb_terms<8>(acc, pp, n, t, xf, 0u, 0u, 0u, 0u, P.grid);
                    }
                    float* rw = red + wp * 16 * RC;
                    if (2 * t + 1 < RC) {
                        rw[g * RC + 2 * t] = acc[0];
                        rw[g * RC + 2 * t + 1] = acc[1];
                        rw[(g + 8) * RC + 2 * t] = acc[2];
                        rw[(g + 8) * RC + 2 * t + 1] = acc[3];
                    }
                }
            } else {
                for (int lw = wp; lw < O_NLW; lw += 16) {
                    const int hb = lw & 3, sbi = hb >> 1, n = hb & 1;
                    const uint8_t* rowA = slot + g * ors + sbi * osb;
                    const uint8_t* rowB = slot + (g + 8) * ors + sbi * osb;
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    XFrag xf[2];
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int cch = (lw >> 2) + cc * (O_NLW / 4);
                        if (cch >= O_NIN / 512) break;
#pragma unroll
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int k = 16 * cch + 4 * hb + k4;
                            xf[cc].b0[k4] = xf[cc].b1[k4] = 0;
                            if (g < T) {
                                const uint8_t* xb = xsm + ((size_t) g * nb32 + k) * kQ81;
                                if (oxs) {
                                    xf[cc].b0[k4] = *(reinterpret_cast<const unsigned int*>(xb + 4) + t);
                                    xf[cc].b1[k4] = *(reinterpret_cast<const unsigned int*>(xb + 20) + t);
                                } else {
                                    xf[cc].b0[k4] = ldca32(xb + 4 + 4 * t);
                                    xf[cc].b1[k4] = ldca32(xb + 20 + 4 * t);
                                }
                            }
#pragma unroll
                            for (int e2 = 0; e2 < 2; ++e2) {
                                const int col = 2 * t + e2;
                                const uint8_t* xd = xsm + ((size_t) col * nb32 + k) * kQ81;
                                xf[cc].d8[k4][e2] =
                                    col < T ? (oxs ? __low2float(*reinterpret_cast<const half2*>(xd))
                                                   : __half2float(__ushort_as_half(ldca16(xd))))
                                            : 0.0f;
                            }
                        }
                    }
                    by_to<FO>(P.geo.to, [&](auto TY) {
                        constexpr int TT = decltype(TY)::value, SB = Fmt<TT>::SB;
                        uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                        if constexpr (TT == 23) {
                            const uint32_t* tbl = reinterpret_cast<const uint32_t*>(dtc_iq4nl);
                            t0 = tbl[0]; t1 = tbl[1]; t2 = tbl[2]; t3 = tbl[3];
                        }
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int cch = (lw >> 2) + cc * (O_NLW / 4);
                            if (cch >= O_NIN / 512) break;
                            const uint8_t* const pp[2] = {rowA + cch * 2 * SB, rowB + cch * 2 * SB};
                            half_sb_terms<TT>(acc, pp, n, t, xf[cc], t0, t1, t2, t3, P.grid);
                        }
                    });
                    float* rw = red + lw * 16 * RC;
                    if (2 * t + 1 < RC) {
                        rw[g * RC + 2 * t] = acc[0];
                        rw[g * RC + 2 * t + 1] = acc[1];
                        rw[(g + 8) * RC + 2 * t] = acc[2];
                        rw[(g + 8) * RC + 2 * t + 1] = acc[3];
                    }
                }
            }
            cbar();
            if (oj + 1 < n_out && tid == 32) out_req(ot + G);
            if (tid < 16 * RC) {
                const int row = tid / RC, col = tid % RC;
                if (col < T) {
                    constexpr int WS = 16 * RC;
                    const float* rr2 = red + row * RC + col;
                    float bov;
                    if constexpr (Q8_SPLIT2) {
                        bov = (((rr2[0] + rr2[WS]) + rr2[2 * WS]) + rr2[3 * WS]) +
                              (((rr2[4 * WS] + rr2[5 * WS]) + rr2[6 * WS]) + rr2[7 * WS]);
                    } else {
                        float h[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float v = rr2[q * WS];
#pragma unroll
                            for (int j = 1; j < O_NLW / 4; ++j) v += rr2[(4 * j + q) * WS];
                            h[q] = v;
                        }
                        bov = (h[0] + h[1]) + (h[2] + h[3]);
                    }
                    P.lbo[(size_t) col * O_NOUT + ot * 16 + row] = bov;
                }
            }
            cbar();
        }
    }

    // ======== in_place conv history commit for T == 1 self_commit windows
    if (p.in_place != 0 && T == 1) {
        const int idle0 = O_TILES < rec0 ? O_TILES : rec0, n_idle = rec0 - idle0;
        const int wi = n_idle > 0 ? b - idle0 : b, nw = n_idle > 0 ? n_idle : G;
        if (wi >= 0 && wi < nw && wi * CT < P.ra.C) {
            if (tid == 0) spin_ge(&c[C_REC], R_HV);
            cbar();
            float* hist = const_cast<float*>(P.ra.state) + (size_t) S * P.ra.h_v * S;
            for (int ch = wi * CT + tid; ch < P.ra.C; ch += nw * CT) {
                const float h1 = hist[ch * 3 + 1], h2 = hist[ch * 3 + 2];
                hist[ch * 3] = h1;
                hist[ch * 3 + 1] = h2;
                hist[ch * 3 + 2] = P.ra.qkv[ch];
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

}  // namespace mkmid

namespace strata::kernels {
namespace {
using namespace mkmid;

struct MidDev {
    bool checked = false, ok = false;
    int ctas = 0;
    unsigned* cnt = nullptr;
    float* abv = nullptr;
};
MidDev g_mid[16];

MidDev& mid_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    static MidDev none;
    if (dev < 0 || dev >= 16) return none;
    return g_mid[dev];
}

constexpr int kMidCtas = R_CTA0 + R_HV;
constexpr int kMidMinCtas = 16;
using MFn = void (*)(MP);

bool mid_type_ok(int t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 21 || t == 23; }

bool mid_types_ok(const MidChainArgs& a) {
    if (!mid_type_ok(a.type_q) || !mid_type_ok(a.type_z) || !mid_type_ok(a.type_o)) return false;
    const int n8 = (a.type_q == 8) + (a.type_z == 8) + (a.type_o == 8);
    return n8 == 0 || n8 == 3;
}

bool mid_q8_inplace_conflict(int t, const void* w) noexcept {
    if (t != 8 || !native_q8_0_inplace_enabled()) return false;
    if (w == nullptr) return true;
    const int8_t* qs = nullptr;
    const void* dh = nullptr;
    int ni = 0, no = 0;
    return native_q8_0_packed_lookup(w, &qs, &dh, &ni, &no) && (const void*) qs == w;
}

#define MID_TRIPLES X(8, 8, 8) X(14, 14, 14) X(23, 21, 12)

template <int T>
MFn mid_pick_t(int q, int z, int o) {
#define X(a, b, c) if (q == a && z == b && o == c) return k_mid<T, a, b, c>;
    MID_TRIPLES
#undef X
    return k_mid<T, 0, 0, 0>;
}

MFn mid_pick(int T, int q, int z, int o) {
    switch (T) {
        case 1: return mid_pick_t<1>(q, z, o);
        case 2: return mid_pick_t<2>(q, z, o);
        case 3: return mid_pick_t<3>(q, z, o);
        case 4: return mid_pick_t<4>(q, z, o);
        default: return mid_pick_t<XT>(q, z, o);
    }
}

}  // namespace

bool mid_chain_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_MID_CHAIN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on && strata_mid_select::kSupportedGeom;
}

bool mid_chain_rec_flags_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_MID_REC_FLAGS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

void mid_chain_init() {
    if (!strata_mid_select::kSupportedGeom) return;
    MidDev& d = mid_dev();
    if (d.checked) return;
    d.checked = true;
    int dev = 0, major = 0, optin = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return;
    }
    cudaFuncAttributes fa{};
    const bool arch_ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         strata::cc_major_of(major) >= 9 &&
                         cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                         sms >= kMidMinCtas && optin >= SMEM_MAX &&
                         mid_tmap_encode_fn() != nullptr &&
                         cudaFuncGetAttributes(&fa, mid_pick(4, 8, 8, 8)) == cudaSuccess &&
                         fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
    (void) cudaGetLastError();
    if (!arch_ok) return;

    d.ctas = sms < kMidCtas ? sms : kMidCtas;
    if (!wait_abort_try_init()) return;
    unsigned long long* const word = wait_abort_device_word();
    bool ok = cudaMalloc((void**) &d.cnt, (FLG0 + 2 * NFLG) * 4) == cudaSuccess &&
              cudaMemset(d.cnt, 0, (FLG0 + 2 * NFLG) * 4) == cudaSuccess &&
              cudaMalloc((void**) &d.abv, (size_t) R_HV * 2 * XT * 4) == cudaSuccess &&
              cudaMemcpyToSymbol(mid_mkb_word, &word, sizeof word) == cudaSuccess;
    for (const int t : {1, 2, 3, 4, XT}) {
        if (!ok) break;
        ok = cudaFuncSetAttribute((const void*) mid_pick(t, 0, 0, 0), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  SMEM_MAX) == cudaSuccess;
#define X(a, b, c)                                                                                                   \
    if (ok)                                                                                                          \
        ok = cudaFuncSetAttribute((const void*) mid_pick(t, a, b, c), cudaFuncAttributeMaxDynamicSharedMemorySize,   \
                                  SMEM_MAX) == cudaSuccess;
        MID_TRIPLES
#undef X
    }
    cudaDeviceSynchronize();
    d.ok = ok && cudaGetLastError() == cudaSuccess;
    if (!d.ok) {
        std::fprintf(stderr, "strata: mid_chain: initialization failed (%s), falling back\n",
                     cudaGetErrorString(cudaGetLastError()));
    } else {
        std::fprintf(stderr, "strata: mid_chain: persistent GDN kernel ready (N=%d, HV=%d, %d CTAs, %d B smem)\n",
                     MID_N, MID_HV, d.ctas, SMEM_MAX);
    }
}

bool mid_chain_out_exact(int type_o, const void* wo, int n_in, int n_out) {
    if (!strata_mid_select::kSupportedGeom) return false;
    const int smem_ch = (n_in / 512) < 9 ? (n_in / 512) : 9;
    return dense_tc_layout(type_o, n_in, n_out, wo) ==
           (type_o == 8 && n_in > 512 * smem_ch ? DenseTcLayout::split2 : DenseTcLayout::one);
}

bool mid_chain_supported(const MidChainArgs& a) {
    if (!strata_mid_select::kSupportedGeom) return false;
    const MidDev& d = mid_dev();
    return d.ok && a.ctas >= 0 && a.ctas <= d.ctas && (a.ctas == 0 || a.ctas >= kMidMinCtas) &&
           a.T >= 1 && a.T <= kMidChainMaxT && mid_types_ok(a) &&
           a.xq != nullptr && a.bo != nullptr && a.rec.yq != nullptr && a.rec.qkv != nullptr && a.rec.z != nullptr &&
           !mid_q8_inplace_conflict(a.type_q, a.wq) && !mid_q8_inplace_conflict(a.type_z, a.wz) &&
           !mid_q8_inplace_conflict(a.type_o, a.wo) &&
           ((uintptr_t) a.wq & 15) == 0 && ((uintptr_t) a.wz & 15) == 0 && ((uintptr_t) a.wo & 15) == 0 &&
           ((uintptr_t) a.rec.state & 15) == 0 && ((uintptr_t) a.xq & 3) == 0 &&
           ((uintptr_t) a.rec.yq & 15) == 0 &&
           a.rec.n_embd == MID_N && a.rec.h_v == R_HV && a.rec.h_k == R_HK && a.rec.C == R_C && a.rec.nk == 0;
}

void mid_chain(const MidChainArgs& a, void* stream) {
    MidDev& d = mid_dev();
    if (!mid_chain_supported(a)) {
        std::fprintf(stderr, "strata: mid_chain: unsupported arguments or device\n");
        std::exit(1);
    }
    MP p{};
    p.geo = make_geo(a.type_q, a.type_z, a.type_o, o_rc(a.T));
    p.T = a.T;
    p.xq = static_cast<const uint8_t*>(a.xq);
    p.wq = static_cast<const uint8_t*>(a.wq);
    p.wz = static_cast<const uint8_t*>(a.wz);
    p.wo = static_cast<const uint8_t*>(a.wo);
    p.rec = a.rec;
    p.qkv = const_cast<float*>(a.rec.qkv);
    p.z = const_cast<float*>(a.rec.z);
    p.bo = a.bo;
    p.abv = d.abv;
    p.cnt = d.cnt;
    p.out = a.out ? 1 : 0;
    p.in_place = a.in_place ? 1 : 0;
    p.rflag = a.rec_flags ? 1 : 0;
    CUtensorMap stm_map;
    if (!mid_tmap_2d(&stm_map, a.rec.state, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, (uint64_t) R_HV * S, S,
                     (uint64_t) R_HV * S * 4, S, S)) {
        std::fprintf(stderr, "strata: mid_chain: state tensor map encode failed\n");
        std::exit(1);
    }
    std::memcpy(&p.stm, &stm_map, sizeof stm_map);
    p.par = (unsigned) (a.ord & 1);
    if (a.ord == 0) cudaMemsetAsync(d.cnt, 0, (FLG0 + 2 * NFLG) * 4, (cudaStream_t) stream);
    launch_pdl(mid_pick(a.T, a.type_q, a.type_z, a.type_o), dim3((unsigned) (a.ctas > 0 ? a.ctas : d.ctas)), dim3(CT),
               (size_t) SMEM_MAX, (cudaStream_t) stream, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: mid_chain: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels

#else  // __HIPCC__

namespace strata::kernels {
bool mid_chain_enabled() noexcept { return false; }
bool mid_chain_rec_flags_enabled() noexcept { return false; }
void mid_chain_init() {}
bool mid_chain_out_exact(int, const void*, int, int) { return false; }
bool mid_chain_supported(const MidChainArgs&) { return false; }
void mid_chain(const MidChainArgs&, void*) {}
}  // namespace strata::kernels

#endif
