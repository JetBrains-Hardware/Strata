// engine/src/inkling2/cuda/ink_kvq_attn_test.cu - Standalone unit test for KVQ MMA attention + resident FP8 + radix top-K
// MIT License - Copyright (c) 2026 Strata contributors

#include "ink_kvq_attn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace strata::ink::kvq;

#define CK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static void quant_fp8_rows(
    const std::vector<float>& x, int n_rows, int G,
    std::vector<uint8_t>& f8, std::vector<float>& sc, std::vector<float>& x_deq) {
    constexpr int D = kKvqD;
    f8.resize((size_t)n_rows * G * D);
    sc.resize((size_t)n_rows * G);
    x_deq.resize((size_t)n_rows * G * D);
    for (int r = 0; r < n_rows; ++r) {
        for (int g = 0; g < G; ++g) {
            const size_t hb = (size_t)r * G + g;
            const float* src = x.data() + hb * D;
            float am = 0.0f;
            for (int i = 0; i < D; ++i) am = std::max(am, std::fabs(src[i]));
            const float s = am > 0.0f ? (am / 448.0f) : 1.0f;
            sc[hb] = s;
            for (int i = 0; i < D; ++i) {
                __nv_fp8_e4m3 qv(std::clamp(src[i] / s, -448.0f, 448.0f));
                f8[hb * D + i] = qv.__x;
                x_deq[hb * D + i] = (float)qv * s;
            }
        }
    }
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "No CUDA device; skipping.\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int n_sm = prop.multiProcessorCount;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    // 1. Build multi-chunk dataset: n_coarse = 18000 (2 full 8192 chunks + 1 partial 1616 chunk)
    constexpr int G = kKvqG;
    constexpr int D = kKvqD;
    const int n_coarse = 18000;
    const int n_chunk  = (n_coarse + kKvqChunkRows - 1) / kKvqChunkRows; // 3

    std::mt19937_64 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_k((size_t)n_coarse * G * D), h_v((size_t)n_coarse * G * D);
    for (int r = 0; r < n_coarse; ++r) {
        for (int g = 0; g < G; ++g) {
            const size_t base = ((size_t)r * G + g) * D;
            float ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float decay = std::exp(-0.025f * (float)((d + g * 5) % D));
                h_k[base + d] = nd(rng) * decay + 0.25f * std::sin((float)(d + g));
                h_v[base + d] = nd(rng) * decay;
                ss += h_v[base + d] * h_v[base + d];
            }
            // RMSNorm on V (matching Inkling-2-Mini)
            const float inv = 1.0f / std::sqrt(ss / (float)D + 1e-6f);
            for (int d = 0; d < D; ++d) h_v[base + d] *= inv;
        }
    }

    std::vector<uint8_t> h_kf8, h_vf8;
    std::vector<float> h_ksc, h_vsc, h_kdeq, h_vdeq;
    quant_fp8_rows(h_k, n_coarse, G, h_kf8, h_ksc, h_kdeq);
    quant_fp8_rows(h_v, n_coarse, G, h_vf8, h_vsc, h_vdeq);

    // Identity + slight anisotropy metric [G, D, D]
    std::vector<float> h_M((size_t)G * D * D, 0.0f);
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < D; ++i)
            h_M[((size_t)g * D + i) * D + i] = 1.0f + 0.5f * std::exp(-0.04f * (float)i);

    // Fit & pack all 3 chunks on GPU
    const size_t fit_ws_b = InkKvqFitWorkspace::required_bytes(kKvqChunkRows, G);
    void* d_fit_ws = nullptr;
    CK(cudaMalloc(&d_fit_ws, fit_ws_b));

    float* d_M = nullptr;
    CK(cudaMalloc(&d_M, h_M.size() * sizeof(float)));
    CK(cudaMemcpy(d_M, h_M.data(), h_M.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int64_t kc_cs = (int64_t)G * kKvqChunkRows * kKvqWordsK;
    const int64_t vc_cs = (int64_t)G * kKvqChunkRows * kKvqWordsV;
    uint32_t* d_kc = nullptr; uint32_t* d_vc = nullptr;
    int8_t*   d_tinv = nullptr; float* d_taux = nullptr;
    CK(cudaMalloc(&d_kc,   (size_t)n_chunk * kc_cs * sizeof(uint32_t)));
    CK(cudaMalloc(&d_vc,   (size_t)n_chunk * vc_cs * sizeof(uint32_t)));
    CK(cudaMalloc(&d_tinv, (size_t)n_chunk * 16 * D * D));
    CK(cudaMalloc(&d_taux, (size_t)n_chunk * 16 * 3 * D * sizeof(float)));
    CK(cudaMemset(d_kc, 0, (size_t)n_chunk * kc_cs * sizeof(uint32_t)));
    CK(cudaMemset(d_vc, 0, (size_t)n_chunk * vc_cs * sizeof(uint32_t)));

    uint8_t* d_tmp_f8 = nullptr; float* d_tmp_sc = nullptr;
    CK(cudaMalloc(&d_tmp_f8, (size_t)kKvqChunkRows * G * D));
    CK(cudaMalloc(&d_tmp_sc, (size_t)kKvqChunkRows * G * sizeof(float)));

    for (int t = 0; t < n_chunk; ++t) {
        const int r0 = t * kKvqChunkRows;
        const int nr = std::min(kKvqChunkRows, n_coarse - r0);
        CK(cudaMemcpy(d_tmp_f8, h_kf8.data() + (size_t)r0 * G * D, (size_t)nr * G * D, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tmp_sc, h_ksc.data() + (size_t)r0 * G, (size_t)nr * G * sizeof(float), cudaMemcpyHostToDevice));
        if (!InkKvqFitWorkspace::fit_and_pack_gpu(
                d_fit_ws, fit_ws_b, cublas, nullptr, d_tmp_f8, d_tmp_sc, nullptr, d_M, nr, false,
                d_tinv + (size_t)t * 16 * D * D, d_taux + (size_t)t * 16 * 3 * D,
                d_kc + (size_t)t * kc_cs, kKvqChunkRows)) {
            std::fprintf(stderr, "FAIL: K fit chunk %d\n", t);
            return 1;
        }
        CK(cudaMemcpy(d_tmp_f8, h_vf8.data() + (size_t)r0 * G * D, (size_t)nr * G * D, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tmp_sc, h_vsc.data() + (size_t)r0 * G, (size_t)nr * G * sizeof(float), cudaMemcpyHostToDevice));
        if (!InkKvqFitWorkspace::fit_and_pack_gpu(
                d_fit_ws, fit_ws_b, cublas, nullptr, d_tmp_f8, d_tmp_sc, nullptr, d_M, nr, true,
                d_tinv + (size_t)t * 16 * D * D, d_taux + (size_t)t * 16 * 3 * D,
                d_vc + (size_t)t * vc_cs, kKvqChunkRows)) {
            std::fprintf(stderr, "FAIL: V fit chunk %d\n", t);
            return 1;
        }
    }
    CK(cudaDeviceSynchronize());
    cudaFree(d_tmp_f8); cudaFree(d_tmp_sc); cudaFree(d_fit_ws); cudaFree(d_M);

    // Copy packed codes/tables back to host for exact CPU reference unpack
    std::vector<uint32_t> h_kc((size_t)n_chunk * kc_cs), h_vc((size_t)n_chunk * vc_cs);
    std::vector<int8_t>   h_tinv((size_t)n_chunk * 16 * D * D);
    std::vector<float>    h_taux((size_t)n_chunk * 16 * 3 * D);
    CK(cudaMemcpy(h_kc.data(),   d_kc,   h_kc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_vc.data(),   d_vc,   h_vc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tinv.data(), d_tinv, h_tinv.size(),   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_taux.data(), d_taux, h_taux.size() * 4, cudaMemcpyDeviceToHost));

    // Pre-unpack all coarse rows on CPU (head 0 and head 5 for fast exact check)
    std::vector<float> k_unp_g0((size_t)n_coarse * D), v_unp_g0((size_t)n_coarse * D);
    for (int r = 0; r < n_coarse; ++r) {
        const int t = r / kKvqChunkRows, rr = r % kKvqChunkRows;
        const int g = 0;
        cpu_unpack_row(h_kc.data() + (size_t)t * kc_cs + ((size_t)g * kKvqChunkRows + rr) * kKvqWordsK,
                       h_tinv.data() + ((size_t)t * 16 + 2 * g) * D * D,
                       h_taux.data() + ((size_t)t * 16 + 2 * g) * 3 * D, D, false,
                       k_unp_g0.data() + (size_t)r * D);
        cpu_unpack_row(h_vc.data() + (size_t)t * vc_cs + ((size_t)g * kKvqChunkRows + rr) * kKvqWordsV,
                       h_tinv.data() + ((size_t)t * 16 + 2 * g + 1) * D * D,
                       h_taux.data() + ((size_t)t * 16 + 2 * g + 1) * 3 * D, D, true,
                       v_unp_g0.data() + (size_t)r * D);
    }

    // Build resident exact FP8 cache: 516 slots (4 sinks + 500 active + 12 empty -1 slots)
    const int res_cap = 516;
    std::vector<int32_t> h_ridx((size_t)G * res_cap, -1);
    std::vector<uint8_t> h_rk((size_t)G * res_cap * D, 0), h_rv((size_t)G * res_cap * D, 0);
    std::vector<float>   h_rks((size_t)G * res_cap, 1.0f), h_rvs((size_t)G * res_cap, 1.0f);
    std::unordered_set<int> res_set_g0;
    for (int g = 0; g < G; ++g) {
        for (int s = 0; s < 4; ++s) {
            h_ridx[(size_t)g * res_cap + s] = s;
        }
        for (int sl = 4; sl < 504; ++sl) {
            const int row = 10 + (sl - 4) * 35 + g * 3;
            h_ridx[(size_t)g * res_cap + sl] = row;
        }
        for (int sl = 0; sl < res_cap; ++sl) {
            const int row = h_ridx[(size_t)g * res_cap + sl];
            if (row < 0) continue;
            if (g == 0) res_set_g0.insert(row);
            const size_t src_hb = (size_t)row * G + g;
            std::memcpy(h_rk.data() + ((size_t)g * res_cap + sl) * D, h_kf8.data() + src_hb * D, D);
            std::memcpy(h_rv.data() + ((size_t)g * res_cap + sl) * D, h_vf8.data() + src_hb * D, D);
            h_rks[(size_t)g * res_cap + sl] = h_ksc[src_hb];
            h_rvs[(size_t)g * res_cap + sl] = h_vsc[src_hb];
        }
    }

    uint8_t* d_rk = nullptr; uint8_t* d_rv = nullptr;
    float* d_rks = nullptr; float* d_rvs = nullptr; int32_t* d_ridx = nullptr;
    CK(cudaMalloc(&d_rk,   h_rk.size()));
    CK(cudaMalloc(&d_rv,   h_rv.size()));
    CK(cudaMalloc(&d_rks,  h_rks.size() * 4));
    CK(cudaMalloc(&d_rvs,  h_rvs.size() * 4));
    CK(cudaMalloc(&d_ridx, h_ridx.size() * 4));
    CK(cudaMemcpy(d_rk,   h_rk.data(),   h_rk.size(),       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rv,   h_rv.data(),   h_rv.size(),       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rks,  h_rks.data(),  h_rks.size() * 4,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rvs,  h_rvs.data(),  h_rvs.size() * 4,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ridx, h_ridx.data(), h_ridx.size() * 4, cudaMemcpyHostToDevice));

    // Allocate attention scratch
    const size_t scr_b = KvqAttnScratchLayout::required_bytes(n_coarse, 16, res_cap);
    std::printf("KvqAttnScratchLayout::required_bytes(%d, M=16, rcap=%d) = %.2f MiB\n",
                n_coarse, res_cap, (double)scr_b / 1048576.0);
    std::printf("KvqAttnScratchLayout::required_bytes(300000, M=16, rcap=4100) = %.2f MiB\n",
                (double)KvqAttnScratchLayout::required_bytes(300000, 16, 4100) / 1048576.0);
    void* d_scr = nullptr;
    CK(cudaMalloc(&d_scr, scr_b));

    float* d_q = nullptr; float* d_o = nullptr; float* d_l = nullptr;
    CK(cudaMalloc(&d_q, 16 * kKvqHeads * D * sizeof(float)));
    CK(cudaMalloc(&d_o, 16 * kKvqHeads * D * sizeof(float)));
    CK(cudaMalloc(&d_l, 16 * kKvqHeads * sizeof(float)));

    // 2. Test attention for M = 1, 4, 8, 12 (both coarse-only and mixed resident+coarse!)
    for (int M : { 1, 4, 8, 12 }) {
        for (int with_res : { 0, 1 }) {
            std::vector<float> h_q((size_t)M * kKvqHeads * D);
            for (auto& v : h_q) v = nd(rng) * 0.8f;
            CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));

            KvqAttnArgs a{};
            a.M               = M;
            a.n_coarse        = n_coarse;
            a.res_cap         = with_res ? res_cap : 0;
            a.n_sink          = 4;
            a.q               = d_q;
            a.kc              = d_kc;
            a.vc              = d_vc;
            a.kc_chunk_stride = kc_cs;
            a.vc_chunk_stride = vc_cs;
            a.tinv            = d_tinv;
            a.taux            = d_taux;
            a.res_k           = d_rk;
            a.res_v           = d_rv;
            a.res_ks          = d_rks;
            a.res_vs          = d_rvs;
            a.ridx            = d_ridx;
            a.dst_o           = d_o;
            a.dst_l           = d_l;

            launch_kvq_attn(a, d_scr, nullptr, n_sm);
            CK(cudaDeviceSynchronize());

            std::vector<float> g_o((size_t)M * kKvqHeads * D), g_l((size_t)M * kKvqHeads);
            CK(cudaMemcpy(g_o.data(), d_o, g_o.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(g_l.data(), d_l, g_l.size() * 4, cudaMemcpyDeviceToHost));

            // Exact CPU reference for KV head g=0 (Q heads 0, 1, 2) across all M tokens
            double max_do = 0.0, max_dl = 0.0;
            for (int l = 0; l < M; ++l) {
                for (int r = 0; r < kKvqRep; ++r) {
                    const int h = r;
                    const float* qh = h_q.data() + ((size_t)l * kKvqHeads + h) * D;
                    std::vector<double> logits(n_coarse);
                    double mx = -1e300;
                    for (int row = 0; row < n_coarse; ++row) {
                        const bool use_ex = with_res && (res_set_g0.count(row) > 0);
                        const float* kr = use_ex ? (h_kdeq.data() + ((size_t)row * G + 0) * D)
                                                 : (k_unp_g0.data() + (size_t)row * D);
                        double dp = 0.0;
                        for (int d = 0; d < D; ++d) dp += (double)qh[d] * (double)kr[d];
                        logits[row] = dp * (double)kAttnScale;
                        if (logits[row] > mx) mx = logits[row];
                    }
                    double zs = 0.0;
                    std::vector<double> acc(D, 0.0);
                    for (int row = 0; row < n_coarse; ++row) {
                        const double w = std::exp(logits[row] - mx);
                        zs += w;
                        const bool use_ex = with_res && (res_set_g0.count(row) > 0);
                        const float* vr = use_ex ? (h_vdeq.data() + ((size_t)row * G + 0) * D)
                                                 : (v_unp_g0.data() + (size_t)row * D);
                        for (int d = 0; d < D; ++d) acc[d] += w * (double)vr[d];
                    }
                    const double ref_lse = mx + std::log(zs);
                    max_dl = std::max(max_dl, std::fabs(ref_lse - (double)g_l[(size_t)l * kKvqHeads + h]));
                    for (int d = 0; d < D; ++d) {
                        const double ref_o = acc[d] / zs;
                        const double got_o = (double)g_o[((size_t)l * kKvqHeads + h) * D + d];
                        max_do = std::max(max_do, std::fabs(ref_o - got_o));
                    }
                }
            }
            if (max_do > 2e-2 || max_dl > 2e-2 || !std::isfinite(max_do) || !std::isfinite(max_dl)) {
                std::fprintf(stderr, "FAIL [attn M=%2d res=%d]: max|dO|=%.4e max|dLSE|=%.4e\n", M, with_res, max_do, max_dl);
                return 1;
            }
            std::printf("PASS [attn M=%2d res=%d N=%2d]: max|dO|=%.3e  max|dLSE|=%.3e\n", M, with_res, a.N, max_do, max_dl);
        }
    }

    // 3. Test striped score + 4-pass radix-select top-K (K=1024, M=1 and M=4)
    int32_t* d_top = nullptr;
    CK(cudaMalloc(&d_top, (size_t)G * 1024 * sizeof(int32_t)));
    for (int M : { 1, 4 }) {
        std::vector<float> h_q((size_t)M * kKvqHeads * D);
        for (auto& v : h_q) v = nd(rng) * 0.9f;
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));

        KvqAttnArgs a{};
        a.M               = M;
        a.n_coarse        = n_coarse;
        a.res_cap         = 0;
        a.n_sink          = 4;
        a.q               = d_q;
        a.kc              = d_kc;
        a.vc              = d_vc;
        a.kc_chunk_stride = kc_cs;
        a.vc_chunk_stride = vc_cs;
        a.tinv            = d_tinv;
        a.taux            = d_taux;

        const int K = 1024;
        launch_kvq_score_topk(a, d_scr, d_top, K, nullptr, 2 /*2-chunk stripes to exercise multi-stripe*/, n_sm);
        CK(cudaDeviceSynchronize());

        std::vector<int32_t> g_top((size_t)G * K);
        CK(cudaMemcpy(g_top.data(), d_top, g_top.size() * 4, cudaMemcpyDeviceToHost));

        // Verify no sinks [0..3] leaked and no duplicates on head 0
        std::unordered_set<int> got_set;
        for (int i = 0; i < K; ++i) {
            const int id = g_top[i];
            if (id < 4 || id >= n_coarse) {
                std::fprintf(stderr, "FAIL [score M=%d]: invalid/sink id=%d at pos %d\n", M, id, i);
                return 1;
            }
            got_set.insert(id);
        }
        if ((int)got_set.size() != K) {
            std::fprintf(stderr, "FAIL [score M=%d]: duplicate ids (%zu != %d)\n", M, got_set.size(), K);
            return 1;
        }

        // Exact CPU coarse scores for head 0
        std::vector<double> cpu_sc(n_coarse, 0.0);
        for (int l = 0; l < M; ++l) {
            std::vector<double> sum_r(n_coarse, 0.0);
            for (int r = 0; r < kKvqRep; ++r) {
                const float* qh = h_q.data() + ((size_t)l * kKvqHeads + r) * D;
                std::vector<double> lg(n_coarse);
                double mx = -1e300;
                for (int row = 0; row < n_coarse; ++row) {
                    const float* kr = k_unp_g0.data() + (size_t)row * D;
                    double dp = 0.0;
                    for (int d = 0; d < D; ++d) dp += (double)qh[d] * (double)kr[d];
                    lg[row] = dp * (double)kAttnScale;
                    if (lg[row] > mx) mx = lg[row];
                }
                double zs = 0.0;
                for (int row = 0; row < n_coarse; ++row) zs += std::exp(lg[row] - mx);
                for (int row = 0; row < n_coarse; ++row) sum_r[row] += std::exp(lg[row] - mx) / zs;
            }
            for (int row = 0; row < n_coarse; ++row) cpu_sc[row] = std::max(cpu_sc[row], sum_r[row]);
        }
        std::vector<int> ord(n_coarse - 4);
        for (int i = 0; i < n_coarse - 4; ++i) ord[i] = i + 4;
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                          [&](int a_i, int b_i) { return cpu_sc[a_i] > cpu_sc[b_i]; });
        int hit = 0;
        for (int i = 0; i < K; ++i) if (got_set.count(ord[i])) ++hit;
        const double recall = 100.0 * (double)hit / (double)K;
        if (recall < 98.0) {
            std::fprintf(stderr, "FAIL [score M=%d]: top-%d recall=%.2f%% < 98%%\n", M, K, recall);
            return 1;
        }
        std::printf("PASS [score_topk M=%d K=%d]: recall=%.2f%% (%d/%d)\n", M, K, recall, hit, K);
    }

    // 4. Latency benchmark at 300k context (M=1 and M=8, res_cap=4100)
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_tinv); cudaFree(d_taux);
    cudaFree(d_rk); cudaFree(d_rv); cudaFree(d_rks); cudaFree(d_rvs); cudaFree(d_ridx);
    cudaFree(d_scr);

    const int b_coarse = 294912; // 36 chunks = ~300k
    const int b_chunks = b_coarse / kKvqChunkRows;
    const int b_rcap   = 4100;
    const size_t b_scr = KvqAttnScratchLayout::required_bytes(b_coarse, 8, b_rcap);
    CK(cudaMalloc(&d_scr,  b_scr));
    CK(cudaMalloc(&d_kc,   (size_t)b_chunks * kc_cs * 4));
    CK(cudaMalloc(&d_vc,   (size_t)b_chunks * vc_cs * 4));
    CK(cudaMalloc(&d_tinv, (size_t)b_chunks * 16 * D * D));
    CK(cudaMalloc(&d_taux, (size_t)b_chunks * 16 * 3 * D * 4));
    CK(cudaMalloc(&d_rk,   (size_t)G * b_rcap * D));
    CK(cudaMalloc(&d_rv,   (size_t)G * b_rcap * D));
    CK(cudaMalloc(&d_rks,  (size_t)G * b_rcap * 4));
    CK(cudaMalloc(&d_rvs,  (size_t)G * b_rcap * 4));
    CK(cudaMalloc(&d_ridx, (size_t)G * b_rcap * 4));
    CK(cudaMemset(d_kc, 0, (size_t)b_chunks * kc_cs * 4));
    CK(cudaMemset(d_vc, 0, (size_t)b_chunks * vc_cs * 4));
    CK(cudaMemset(d_tinv, 1, (size_t)b_chunks * 16 * D * D));
    // Replicate valid chunk-0 taux across all 36 chunks so bits/steps are realistic
    for (int t = 0; t < b_chunks; ++t) {
        CK(cudaMemcpy(d_taux + (size_t)t * 16 * 3 * D, h_taux.data(), 16 * 3 * D * 4, cudaMemcpyHostToDevice));
    }
    std::vector<int32_t> bridx((size_t)G * b_rcap);
    for (int g = 0; g < G; ++g) for (int sl = 0; sl < b_rcap; ++sl) bridx[(size_t)g * b_rcap + sl] = sl * 50;
    CK(cudaMemcpy(d_ridx, bridx.data(), bridx.size() * 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int M : { 1, 8 }) {
        KvqAttnArgs a{};
        a.M = M; a.n_coarse = b_coarse; a.res_cap = b_rcap; a.n_sink = 4;
        a.q = d_q; a.kc = d_kc; a.vc = d_vc; a.kc_chunk_stride = kc_cs; a.vc_chunk_stride = vc_cs;
        a.tinv = d_tinv; a.taux = d_taux;
        a.res_k = d_rk; a.res_v = d_rv; a.res_ks = d_rks; a.res_vs = d_rvs; a.ridx = d_ridx;
        a.dst_o = d_o; a.dst_l = d_l;

        for (int w = 0; w < 3; ++w) launch_kvq_attn(a, d_scr, nullptr, n_sm);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) launch_kvq_attn(a, d_scr, nullptr, n_sm);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_attn = 0.0f;
        CK(cudaEventElapsedTime(&ms_attn, e0, e1));

        for (int w = 0; w < 3; ++w) launch_kvq_score_topk(a, d_scr, d_top, 1024, nullptr, 4, n_sm);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) launch_kvq_score_topk(a, d_scr, d_top, 1024, nullptr, 4, n_sm);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms_sc = 0.0f;
        CK(cudaEventElapsedTime(&ms_sc, e0, e1));

        std::printf("BENCH 295k ctx M=%d (rcap=4100): attn=%.3f ms/visit (8v=%.2f ms) | score_topk=%.3f ms/visit (8v=%.2f ms)\n",
                    M, ms_attn / 20.0f, 8.0f * ms_attn / 20.0f, ms_sc / 20.0f, 8.0f * ms_sc / 20.0f);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_top); cudaFree(d_q); cudaFree(d_o); cudaFree(d_l);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_tinv); cudaFree(d_taux);
    cudaFree(d_rk); cudaFree(d_rv); cudaFree(d_rks); cudaFree(d_rvs); cudaFree(d_ridx);
    cudaFree(d_scr);
    cublasDestroy(cublas);
    std::printf("ALL KVQ ATTN TESTS PASSED\n");
    return 0;
}
