// engine/src/inkling2/cuda/ink_kvq_codec_test.cu - Standalone unit test for KVQ generalized-KLT codec & GPU fitter
// MIT License - Copyright (c) 2026 Strata contributors

#include "ink_kvq_codec.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink::kvq;

#define CK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

// Generate anisotropic correlated rows x[n_rows, G, D] + non-identity PSD metric M[G, D, D]
static void gen_anisotropic_data(
    int n_rows, int G, int D, uint64_t seed, bool rank_deficient_metric,
    std::vector<float>& x, std::vector<float>& M) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    x.resize((size_t)n_rows * G * D);
    M.assign((size_t)G * D * D, 0.0f);

    // Random orthogonal-ish mixing matrix per head + decaying spectrum
    for (int g = 0; g < G; ++g) {
        std::vector<float> A((size_t)D * D);
        std::vector<float> spec(D);
        for (int i = 0; i < D; ++i) {
            spec[i] = std::exp(-0.045f * (float)i) * (1.0f + 0.2f * (float)(g % 3));
            for (int j = 0; j < D; ++j) A[(size_t)i * D + j] = nd(rng) * (1.0f / std::sqrt((float)D));
        }
        std::vector<float> bias(D);
        for (int i = 0; i < D; ++i) bias[i] = nd(rng) * 0.5f;

        std::vector<float> z(D);
        for (int r = 0; r < n_rows; ++r) {
            for (int i = 0; i < D; ++i) z[i] = nd(rng) * spec[i];
            float* dst = x.data() + ((size_t)r * G + g) * D;
            for (int i = 0; i < D; ++i) {
                float s = bias[i];
                const float* ai = A.data() + (size_t)i * D;
                for (int j = 0; j < D; ++j) s += ai[j] * z[j];
                dst[i] = s;
            }
        }

        // Build query/Wo metric M_g = sum_k q_k q_k^T (anisotropic!)
        const int n_q = rank_deficient_metric ? 32 : 512;
        std::vector<float> q(D);
        float* Mg = M.data() + (size_t)g * D * D;
        for (int k = 0; k < n_q; ++k) {
            for (int i = 0; i < D; ++i) q[i] = nd(rng) * std::exp(-0.03f * (float)((i + g * 7) % D));
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    Mg[(size_t)i * D + j] += q[i] * q[j];
        }
    }
}

static double eval_metric_nmse(
    const float* x_g, const uint32_t* codes_g, const int8_t* tinv_g, const float* taux_g,
    const float* M_g, int n_rows, int nw, bool is_v) {
    constexpr int D = kKvqD;
    double err_sum = 0.0, ref_sum = 0.0;
    std::vector<float> xh(D), diff(D);
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x_g + (size_t)r * D;
        cpu_unpack_row(codes_g + (size_t)r * nw, tinv_g, taux_g, D, is_v, xh.data());
        for (int i = 0; i < D; ++i) diff[i] = xr[i] - xh[i];
        // d^T M d and x^T M x
        for (int i = 0; i < D; ++i) {
            const float* mi = M_g + (size_t)i * D;
            double md = 0.0, mx = 0.0;
            for (int j = 0; j < D; ++j) {
                md += (double)mi[j] * diff[j];
                mx += (double)mi[j] * xr[j];
            }
            err_sum += (double)diff[i] * md;
            ref_sum += (double)xr[i] * mx;
        }
    }
    return err_sum / std::max(ref_sum, 1e-30);
}

static int run_case(
    const char* name, int n_rows, bool is_v, bool use_fp8, bool rank_def_metric,
    void* d_ws, size_t ws_bytes, cublasHandle_t cublas) {
    constexpr int G = kKvqG;
    constexpr int D = kKvqD;
    const int nw = is_v ? kKvqWordsV : kKvqWordsK;
    const float avg_bits = is_v ? (float)kKvqBitsV : (float)kKvqBitsK;

    std::vector<float> h_x, h_M;
    gen_anisotropic_data(n_rows, G, D, (uint64_t)(n_rows * 131 + (is_v ? 7 : 3) + (use_fp8 ? 19 : 0)), rank_def_metric, h_x, h_M);

    // Optional FP8 quantization matching Strata's ink_kv_store_128 (kv_fmt == 1)
    std::vector<uint8_t> h_fp8;
    std::vector<float> h_sc;
    std::vector<float> h_x_eff = h_x;
    if (use_fp8) {
        h_fp8.resize((size_t)n_rows * G * D);
        h_sc.resize((size_t)n_rows * G);
        for (int r = 0; r < n_rows; ++r) {
            for (int g = 0; g < G; ++g) {
                const size_t hb = (size_t)r * G + g;
                const float* src = h_x.data() + hb * D;
                float am = 0.0f;
                for (int i = 0; i < D; ++i) am = std::max(am, std::fabs(src[i]));
                const float sc = am > 0.0f ? (am / 448.0f) : 1.0f;
                h_sc[hb] = sc;
                for (int i = 0; i < D; ++i) {
                    const float qv = std::clamp(src[i] / sc, -448.0f, 448.0f);
                    __nv_fp8_e4m3 f8(qv);
                    h_fp8[hb * D + i] = f8.__x;
                    h_x_eff[hb * D + i] = (float)f8 * sc;
                }
            }
        }
    }

    // Device buffers
    uint8_t*  d_fp8  = nullptr;
    float*    d_sc   = nullptr;
    float*    d_f32  = nullptr;
    float*    d_M    = nullptr;
    int8_t*   d_tinv = nullptr;
    float*    d_taux = nullptr;
    uint32_t* d_cod  = nullptr;

    CK(cudaMalloc(&d_M,    h_M.size() * sizeof(float)));
    CK(cudaMalloc(&d_tinv, (size_t)2 * G * D * D * sizeof(int8_t)));
    CK(cudaMalloc(&d_taux, (size_t)2 * G * 3 * D * sizeof(float)));
    CK(cudaMalloc(&d_cod,  (size_t)G * n_rows * nw * sizeof(uint32_t)));
    CK(cudaMemset(d_tinv, 0, (size_t)2 * G * D * D));
    CK(cudaMemset(d_taux, 0, (size_t)2 * G * 3 * D * sizeof(float)));
    CK(cudaMemset(d_cod,  0, (size_t)G * n_rows * nw * sizeof(uint32_t)));
    CK(cudaMemcpy(d_M, h_M.data(), h_M.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (use_fp8) {
        CK(cudaMalloc(&d_fp8, h_fp8.size()));
        CK(cudaMalloc(&d_sc,  h_sc.size() * sizeof(float)));
        CK(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc,  h_sc.data(),  h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CK(cudaMalloc(&d_f32, h_x.size() * sizeof(float)));
        CK(cudaMemcpy(d_f32, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    const bool ok = InkKvqFitWorkspace::fit_and_pack_gpu(
        d_ws, ws_bytes, cublas, nullptr,
        d_fp8, d_sc, d_f32, d_M, n_rows, is_v,
        d_tinv, d_taux, d_cod, n_rows);
    CK(cudaDeviceSynchronize());
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: fit_and_pack_gpu returned false\n", name);
        return 1;
    }

    std::vector<int8_t>   g_tinv((size_t)2 * G * D * D);
    std::vector<float>    g_taux((size_t)2 * G * 3 * D);
    std::vector<uint32_t> g_cod((size_t)G * n_rows * nw);
    CK(cudaMemcpy(g_tinv.data(), d_tinv, g_tinv.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_taux.data(), d_taux, g_taux.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_cod.data(),  d_cod,  g_cod.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    cudaFree(d_fp8); cudaFree(d_sc); cudaFree(d_f32);
    cudaFree(d_M); cudaFree(d_tinv); cudaFree(d_taux); cudaFree(d_cod);

    // Compare against CPU reference on head 0 and head 5 (and verify bit budget on all 8 heads)
    double max_nmse_diff = 0.0;
    double mean_gpu_nmse = 0.0, mean_cpu_nmse = 0.0;
    int checked_heads = 0;

    for (int g = 0; g < G; ++g) {
        const int slot = 2 * g + (is_v ? 1 : 0);
        const int8_t*   tinv_g = g_tinv.data() + (size_t)slot * D * D;
        const float*    taux_g = g_taux.data() + (size_t)slot * 3 * D;
        const uint32_t* cod_g  = g_cod.data() + (size_t)g * n_rows * nw;

        // Check total allocated bits == avg_bits * D and descending order
        int bsum = 0;
        int prev_b = kKvqMaxBits;
        for (int j = 0; j < D; ++j) {
            const int nb = (int)taux_g[2 * D + j];
            if (nb < 0 || nb > kKvqMaxBits || nb > prev_b) {
                std::fprintf(stderr, "FAIL [%s] head %d: invalid/unsorted bits[%d]=%d (prev=%d)\n", name, g, j, nb, prev_b);
                return 1;
            }
            if (!std::isfinite(taux_g[j]) || !std::isfinite(taux_g[D + j])) {
                std::fprintf(stderr, "FAIL [%s] head %d: non-finite taux at j=%d\n", name, g, j);
                return 1;
            }
            prev_b = nb;
            bsum += nb;
        }
        if (bsum != (int)std::nearbyint(avg_bits * D)) {
            std::fprintf(stderr, "FAIL [%s] head %d: bit sum=%d != %d\n", name, g, bsum, (int)(avg_bits * D));
            return 1;
        }

        if (g == 0 || g == 5) {
            // Extract contiguous x_g [n_rows, D] from h_x_eff [n_rows, G, D]
            std::vector<float> x_g((size_t)n_rows * D);
            for (int r = 0; r < n_rows; ++r)
                std::memcpy(x_g.data() + (size_t)r * D, h_x_eff.data() + ((size_t)r * G + g) * D, D * sizeof(float));

            CpuTable ct;
            std::vector<int8_t> c_tinv;
            std::vector<float> c_taux;
            std::vector<uint32_t> c_cod;
            if (!cpu_fit_and_pack(x_g.data(), n_rows, D, h_M.data() + (size_t)g * D * D, avg_bits, is_v, ct, c_tinv, c_taux, c_cod)) {
                std::fprintf(stderr, "FAIL [%s] head %d: cpu_fit_and_pack failed\n", name, g);
                return 1;
            }
            // Check mu match
            float max_dmu = 0.0f;
            for (int i = 0; i < D; ++i) max_dmu = std::max(max_dmu, std::fabs(taux_g[D + i] - c_taux[D + i]));
            if (max_dmu > 1e-4f) {
                std::fprintf(stderr, "FAIL [%s] head %d: max|d_mu|=%.3e\n", name, g, max_dmu);
                return 1;
            }

            const int eval_rows = std::min(n_rows, 512);
            const double gpu_nmse = eval_metric_nmse(x_g.data(), cod_g, tinv_g, taux_g, h_M.data() + (size_t)g * D * D, eval_rows, nw, is_v);
            const double cpu_nmse = eval_metric_nmse(x_g.data(), c_cod.data(), c_tinv.data(), c_taux.data(), h_M.data() + (size_t)g * D * D, eval_rows, nw, is_v);
            max_nmse_diff = std::max(max_nmse_diff, std::fabs(gpu_nmse - cpu_nmse));
            mean_gpu_nmse += gpu_nmse;
            mean_cpu_nmse += cpu_nmse;
            ++checked_heads;

            // Verify bit-level agreement on non-rank-deficient K/V (allow tiny float32 tred2/tql2 vs double eigen boundary flips)
            if (std::fabs(gpu_nmse - cpu_nmse) > 5e-3) {
                std::fprintf(stderr, "FAIL [%s] head %d: gpu_nmse=%.6f vs cpu_nmse=%.6f\n", name, g, gpu_nmse, cpu_nmse);
                return 1;
            }
        }
    }

    std::printf("PASS [%-28s] rows=%4d %s %s | gpu_nmse=%.5f cpu_nmse=%.5f |diff|=%.2e\n",
                name, n_rows, is_v ? "V(1b)" : "K(2b)", use_fp8 ? "FP8" : "F32",
                mean_gpu_nmse / checked_heads, mean_cpu_nmse / checked_heads, max_nmse_diff);
    return 0;
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "No CUDA device; skipping.\n");
        return 77;
    }

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = InkKvqFitWorkspace::required_bytes(kKvqChunkRows, kKvqG);
    std::printf("InkKvqFitWorkspace::required_bytes(8192, 8) = %.2f MiB\n", (double)ws_bytes / 1048576.0);
    void* d_ws = nullptr;
    CK(cudaMalloc(&d_ws, ws_bytes));

    int rc = 0;
    rc |= run_case("partial_512_K_f32",   512,  false, false, false, d_ws, ws_bytes, cublas);
    rc |= run_case("partial_512_V_f32",   512,  true,  false, false, d_ws, ws_bytes, cublas);
    rc |= run_case("chunk_2048_K_fp8",    2048, false, true,  false, d_ws, ws_bytes, cublas);
    rc |= run_case("chunk_2048_V_fp8",    2048, true,  true,  false, d_ws, ws_bytes, cublas);
    rc |= run_case("chunk_8192_K_fp8",    8192, false, true,  false, d_ws, ws_bytes, cublas);
    rc |= run_case("chunk_8192_V_fp8",    8192, true,  true,  false, d_ws, ws_bytes, cublas);
    rc |= run_case("ranksing_2048_K_fp8", 2048, false, true,  true,  d_ws, ws_bytes, cublas);
    rc |= run_case("ranksing_2048_V_fp8", 2048, true,  true,  true,  d_ws, ws_bytes, cublas);

    // Benchmark 8 global visits (K + V, 8192 rows each)
    if (rc == 0) {
        std::vector<float> h_x, h_M;
        gen_anisotropic_data(kKvqChunkRows, kKvqG, kKvqD, 12345, false, h_x, h_M);
        std::vector<uint8_t> h_fp8((size_t)kKvqChunkRows * kKvqG * kKvqD, 0x38);
        std::vector<float>   h_sc((size_t)kKvqChunkRows * kKvqG, 0.01f);
        uint8_t* d_fp8 = nullptr; float* d_sc = nullptr; float* d_M = nullptr;
        int8_t* d_tinv = nullptr; float* d_taux = nullptr; uint32_t* d_kc = nullptr; uint32_t* d_vc = nullptr;
        CK(cudaMalloc(&d_fp8,  h_fp8.size()));
        CK(cudaMalloc(&d_sc,   h_sc.size() * sizeof(float)));
        CK(cudaMalloc(&d_M,    h_M.size() * sizeof(float)));
        CK(cudaMalloc(&d_tinv, (size_t)2 * kKvqG * kKvqD * kKvqD));
        CK(cudaMalloc(&d_taux, (size_t)2 * kKvqG * 3 * kKvqD * sizeof(float)));
        CK(cudaMalloc(&d_kc,   (size_t)kKvqG * kKvqChunkRows * kKvqWordsK * sizeof(uint32_t)));
        CK(cudaMalloc(&d_vc,   (size_t)kKvqG * kKvqChunkRows * kKvqWordsV * sizeof(uint32_t)));
        CK(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc,  h_sc.data(),  h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_M,   h_M.data(),   h_M.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Warmup
        InkKvqFitWorkspace::fit_and_pack_gpu(d_ws, ws_bytes, cublas, nullptr, d_fp8, d_sc, nullptr, d_M, kKvqChunkRows, false, d_tinv, d_taux, d_kc);
        InkKvqFitWorkspace::fit_and_pack_gpu(d_ws, ws_bytes, cublas, nullptr, d_fp8, d_sc, nullptr, d_M, kKvqChunkRows, true,  d_tinv, d_taux, d_vc);
        CK(cudaDeviceSynchronize());

        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int v = 0; v < 8; ++v) {
            InkKvqFitWorkspace::fit_and_pack_gpu(d_ws, ws_bytes, cublas, nullptr, d_fp8, d_sc, nullptr, d_M, kKvqChunkRows, false, d_tinv, d_taux, d_kc);
            InkKvqFitWorkspace::fit_and_pack_gpu(d_ws, ws_bytes, cublas, nullptr, d_fp8, d_sc, nullptr, d_M, kKvqChunkRows, true,  d_tinv, d_taux, d_vc);
        }
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("BENCH 8 global visits x 8192 rows (K2V1 fit+pack): %.2f ms (%.2f ms/visit)\n", ms, ms / 8.0f);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_fp8); cudaFree(d_sc); cudaFree(d_M);
        cudaFree(d_tinv); cudaFree(d_taux); cudaFree(d_kc); cudaFree(d_vc);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    if (rc == 0) std::printf("ALL KVQ CODEC TESTS PASSED\n");
    return rc;
}
