// engine/src/inkling2/cuda/ink_kvq_codec.cuh - Two-tier KVQ generalized-KLT codec & GPU fitter (D=128, K2V1, NO_VGAIN)
// MIT License - Copyright (c) 2026 Strata contributors
//
// Adapts the metric-weighted generalized-KLT K2V1 transform codec from JetBrains-Hardware/llama.cpp
// (src/llama-kvq-codec.cpp, ggml/src/ggml-cuda/kvq-fit.cu) for Inkling-2-Mini (D=128, G=8, RMSNorm-V).
//
// Layout invariants (matching ink_kvq_attn.cuh):
//   - Chunk size C = 8192 rows; D = 128; G = 8 KV heads.
//   - K: avg_bits = 2.0f -> 256 bits/row -> kKvqWordsK = 8 uint32 words (32 B/row/head).
//   - V: avg_bits = 1.0f, NO_VGAIN (Inkling-2-Mini has parameterless RMSNorm on V) -> 128 bits/row -> kKvqWordsV = 4 uint32 words (16 B/row/head).
//   - Packed codes per chunk page:
//       kc: [G, C, kKvqWordsK] uint32  (or row-major per head: head g, row r, word w -> ((g*C + r)*kKvqWordsK + w))
//       vc: [G, C, kKvqWordsV] uint32
//   - Packed tables per chunk page (2*G entries: K for head g at 2*g, V for head g at 2*g + 1):
//       tinv: [2*G, D, D] int8_t
//             K (2*g):     tinv[(2*g)*D*D + i*D + c]  (dim i, packed component c -> coalesced for qt = tinv^T * q)
//             V (2*g + 1): tinv[(2*g+1)*D*D + c*D + i] (packed component c, dim i -> coalesced for O = y * tinv)
//       taux: [2*G, 3, D] float
//             row 0: step[pperm[c]] * scale_inv[c]  (0 if bits == 0)
//             row 1: mu[i]
//             row 2: (float)bits[pperm[c]]
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::ink::kvq {

constexpr int kKvqD         = 128;
constexpr int kKvqG         = 8;
constexpr int kKvqHeads     = 24;
constexpr int kKvqRep       = 3;
constexpr int kKvqChunkRows = 8192;
constexpr int kKvqBitsK     = 2;
constexpr int kKvqBitsV     = 1;
constexpr int kKvqWordsK    = (kKvqBitsK * kKvqD + 31) / 32; // 8
constexpr int kKvqWordsV    = (kKvqBitsV * kKvqD + 31) / 32; // 4
constexpr int kKvqMaxBits   = 8;

// MSE-optimal uniform mid-rise step in units of sigma for a standard Gaussian (Max 1960).
static constexpr float kGaussStepHost[9] = {
    0.0f, 1.596f, 0.9957f, 0.5860f, 0.3352f, 0.1881f, 0.1041f, 0.0569f, 0.0308f
};

__device__ __constant__ float kGaussStepDev[9] = {
    0.0f, 1.596f, 0.9957f, 0.5860f, 0.3352f, 0.1881f, 0.1041f, 0.0569f, 0.0308f
};

// ============================================================================
// 1. CPU Reference Codec (exact mirror of llama-kvq-codec.cpp for verification)
// ============================================================================

struct CpuTable {
    int n = kKvqD;
    std::vector<float>   mu;    // [n]
    std::vector<float>   fwd;   // [n*n] row-major: y[c] = sum_i (x[i] - mu[i]) * fwd[i*n + c]
    std::vector<float>   inv;   // [n*n] row-major: x[i] = sum_c y[c] * inv[c*n + i] + mu[i]
    std::vector<float>   sigma; // [n]
    std::vector<float>   step;  // [n]
    std::vector<uint8_t> bits;  // [n]
};

inline bool cpu_eigh(int n, std::vector<double>& a, std::vector<double>& w) {
    if (n <= 0 || a.size() != (size_t)n * n) return false;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            a[(size_t)j * n + i] = a[(size_t)i * n + j];

    auto V = [&](int i, int j) -> double& { return a[(size_t)j * n + i]; };
    std::vector<double>& d = w;
    std::vector<double> e(n, 0.0);
    d.assign(n, 0.0);
    for (int j = 0; j < n; ++j) d[j] = V(n - 1, j);

    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; ++k) scale += std::fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; ++j) {
                d[j] = V(i - 1, j);
                V(i, j) = 0.0;
                V(j, i) = 0.0;
            }
        } else {
            for (int k = 0; k < i; ++k) {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0.0) g = -g;
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; ++j) e[j] = 0.0;
            for (int j = 0; j < i; ++j) {
                f = d[j];
                V(j, i) = f;
                g = e[j] + V(j, j) * f;
                for (int k = j + 1; k <= i - 1; ++k) {
                    g += V(k, j) * d[k];
                    e[k] += V(k, j) * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) {
                e[j] /= h;
                f += e[j] * d[j];
            }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) e[j] -= hh * d[j];
            for (int j = 0; j < i; ++j) {
                f = d[j];
                g = e[j];
                for (int k = j; k <= i - 1; ++k) V(k, j) -= (f * e[k] + g * d[k]);
                d[j] = V(i - 1, j);
                V(i, j) = 0.0;
            }
        }
        d[i] = h;
    }

    for (int i = 0; i < n - 1; ++i) {
        V(n - 1, i) = V(i, i);
        V(i, i) = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (int k = 0; k <= i; ++k) d[k] = V(k, i + 1) / h;
            for (int j = 0; j <= i; ++j) {
                double g = 0.0;
                for (int k = 0; k <= i; ++k) g += V(k, i + 1) * V(k, j);
                for (int k = 0; k <= i; ++k) V(k, j) -= g * d[k];
            }
        }
        for (int k = 0; k <= i; ++k) V(k, i + 1) = 0.0;
    }
    for (int j = 0; j < n; ++j) {
        d[j] = V(n - 1, j);
        V(n - 1, j) = 0.0;
    }
    V(n - 1, n - 1) = 1.0;
    e[0] = 0.0;

    auto T = [&](int i, int j) -> double& { return a[(size_t)j * n + i]; };
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    double f = 0.0, tst1 = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        int m = l;
        while (m < n - 1 && std::fabs(e[m]) > eps * tst1) ++m;
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 100) return false;
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0.0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; ++i) d[i] -= h;
                f += h;

                p = d[m];
                double c = 1.0, c2 = 1.0, c3 = 1.0;
                const double el1 = e[l + 1];
                double s = 0.0, s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2; c2 = c; s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    double* vi = &T(0, i);
                    double* vi1 = &T(0, i + 1);
                    for (int k = 0; k < n; ++k) {
                        h = vi1[k];
                        vi1[k] = s * vi[k] + c * h;
                        vi[k]  = c * vi[k] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::fabs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }

    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; ++j) if (d[j] < p) { k = j; p = d[j]; }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            for (int j = 0; j < n; ++j) std::swap(T(j, i), T(j, k));
        }
    }
    // Canonical sign: largest |entry| positive per column (matching GPU kvq_tab_sign)
    for (int c = 0; c < n; ++c) {
        double vm = -1.0;
        int im = 0;
        for (int i = 0; i < n; ++i) {
            const double av = std::fabs(T(i, c));
            if (av > vm) { vm = av; im = i; }
        }
        if (T(im, c) < 0.0) {
            for (int i = 0; i < n; ++i) T(i, c) = -T(i, c);
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            std::swap(a[(size_t)i * n + j], a[(size_t)j * n + i]);
    return true;
}

inline std::vector<uint8_t> cpu_alloc_bits(const std::vector<double>& var, float avg_bits, int max_bits = kKvqMaxBits) {
    const int n = (int)var.size();
    std::vector<uint8_t> res(n, 0);
    if (n == 0) return res;
    const int64_t target = std::clamp<int64_t>((int64_t)std::nearbyint((double)avg_bits * n), 0, (int64_t)n * max_bits);
    std::vector<double> ideal(n);
    for (int c = 0; c < n; ++c) ideal[c] = 0.5 * std::log2(std::max(var[c], 1e-30));

    double lo = *std::min_element(ideal.begin(), ideal.end()) - 20.0;
    double hi = *std::max_element(ideal.begin(), ideal.end()) + 20.0;
    double th = 0.0;
    for (int it = 0; it < 60; ++it) {
        th = 0.5 * (lo + hi);
        double sum = 0.0;
        for (int c = 0; c < n; ++c) sum += std::clamp(ideal[c] - th, 0.0, (double)max_bits);
        if (sum > (double)target) lo = th; else hi = th;
    }
    std::vector<int> b(n);
    int64_t sum = 0;
    for (int c = 0; c < n; ++c) {
        ideal[c] -= th;
        b[c] = (int)std::clamp(std::nearbyint(ideal[c]), 0.0, (double)max_bits);
        sum += b[c];
    }
    while (sum != target) {
        int best = -1;
        for (int c = 0; c < n; ++c) {
            const double d = b[c] - ideal[c];
            if (sum > target) {
                if (b[c] > 0 && (best < 0 || d > b[best] - ideal[best])) best = c;
            } else {
                if (b[c] < max_bits && (best < 0 || d < b[best] - ideal[best])) best = c;
            }
        }
        if (best < 0) break;
        if (sum > target) { --b[best]; --sum; } else { ++b[best]; ++sum; }
    }
    for (int c = 0; c < n; ++c) res[c] = (uint8_t)b[c];
    return res;
}

inline bool cpu_cholesky(int n, std::vector<double>& a) {
    for (int j = 0; j < n; ++j) {
        double s = a[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) s -= a[(size_t)j * n + k] * a[(size_t)j * n + k];
        if (!(s > 0.0)) return false;
        const double ljj = std::sqrt(s);
        a[(size_t)j * n + j] = ljj;
        for (int i = j + 1; i < n; ++i) {
            double v = a[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) v -= a[(size_t)i * n + k] * a[(size_t)j * n + k];
            a[(size_t)i * n + j] = v / ljj;
        }
        for (int i = 0; i < j; ++i) a[(size_t)i * n + j] = 0.0;
    }
    return true;
}

inline std::vector<double> cpu_lower_inverse(int n, const std::vector<double>& l) {
    std::vector<double> r((size_t)n * n, 0.0);
    for (int j = 0; j < n; ++j) {
        r[(size_t)j * n + j] = 1.0 / l[(size_t)j * n + j];
        for (int i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += l[(size_t)i * n + k] * r[(size_t)k * n + j];
            r[(size_t)i * n + j] = -s / l[(size_t)i * n + i];
        }
    }
    return r;
}

inline bool cpu_fit_and_pack(
    const float* x, int n_tok, int n, const float* metric_f32, float avg_bits, bool is_v,
    CpuTable& t, std::vector<int8_t>& tinv, std::vector<float>& taux, std::vector<uint32_t>& codes) {
    if (n_tok < 1 || n < 1) return false;
    const size_t nn = (size_t)n * n;

    t.n = n;
    t.mu.assign(n, 0.0f);
    std::vector<double> s_mu(n, 0.0);
    for (int r = 0; r < n_tok; ++r)
        for (int i = 0; i < n; ++i) s_mu[i] += (double)x[(size_t)r * n + i];
    for (int i = 0; i < n; ++i) t.mu[i] = (float)(s_mu[i] / n_tok);

    std::vector<float> xc((size_t)n_tok * n);
    for (int r = 0; r < n_tok; ++r)
        for (int i = 0; i < n; ++i) xc[(size_t)r * n + i] = x[(size_t)r * n + i] - t.mu[i];

    std::vector<double> cov(nn, 0.0);
    for (int r = 0; r < n_tok; ++r) {
        const float* xr = xc.data() + (size_t)r * n;
        for (int i = 0; i < n; ++i) {
            const double vi = xr[i];
            for (int j = i; j < n; ++j) cov[(size_t)i * n + j] += vi * xr[j];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) cov[(size_t)i * n + j] = cov[(size_t)j * n + i];

    double tr = 0.0;
    for (int i = 0; i < n; ++i) tr += (double)metric_f32[(size_t)i * n + i];
    std::vector<double> l(nn);
    bool chol = false;
    for (const double ridge : { 1e-6, 1e-4, 1e-2 }) {
        for (size_t k = 0; k < nn; ++k) l[k] = (double)metric_f32[k];
        for (int i = 0; i < n; ++i) l[(size_t)i * n + i] += ridge * tr / n;
        chol = cpu_cholesky(n, l);
        if (chol) break;
    }
    if (!chol) return false;

    std::vector<double> tmp(nn, 0.0), smat(nn, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double v = cov[(size_t)i * n + k] / n_tok;
            for (int j = 0; j <= k; ++j) tmp[(size_t)i * n + j] += v * l[(size_t)k * n + j];
        }
    for (int k = 0; k < n; ++k)
        for (int i = 0; i <= k; ++i) {
            const double v = l[(size_t)k * n + i];
            for (int j = 0; j < n; ++j) smat[(size_t)i * n + j] += v * tmp[(size_t)k * n + j];
        }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) {
            const double v = 0.5 * (smat[(size_t)i * n + j] + smat[(size_t)j * n + i]);
            smat[(size_t)i * n + j] = v;
            smat[(size_t)j * n + i] = v;
        }

    std::vector<double> lam;
    if (!cpu_eigh(n, smat, lam)) return false;
    const std::vector<double>& u = smat;
    const std::vector<double> linv = cpu_lower_inverse(n, l);

    t.fwd.assign(nn, 0.0f);
    t.inv.assign(nn, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int k = 0; k <= i; ++k) acc += l[(size_t)i * n + k] * u[(size_t)k * n + c];
            t.fwd[(size_t)i * n + c] = (float)acc;
        }
    for (int c = 0; c < n; ++c)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int k = j; k < n; ++k) acc += u[(size_t)k * n + c] * linv[(size_t)k * n + j];
            t.inv[(size_t)c * n + j] = (float)acc;
        }

    t.sigma.resize(n);
    std::vector<double> var(n);
    for (int c = 0; c < n; ++c) {
        t.sigma[c] = (float)std::sqrt(std::max(lam[c], 1e-30));
        var[c] = (double)t.sigma[c] * t.sigma[c];
    }
    t.bits = cpu_alloc_bits(var, avg_bits);
    t.step.resize(n);
    for (int c = 0; c < n; ++c) t.step[c] = kGaussStepHost[t.bits[c]] * t.sigma[c];

    // Descending bit-width permutation
    std::vector<int> pperm;
    pperm.reserve(n);
    for (int nb = kKvqMaxBits; nb >= 0; --nb)
        for (int c = 0; c < n; ++c)
            if ((int)t.bits[c] == nb) pperm.push_back(c);

    // Pack tinv & taux
    tinv.assign(nn, 0);
    taux.assign(3 * n, 0.0f);
    for (int j = 0; j < n; ++j) {
        const int pc = pperm[j];
        const int nb = (int)t.bits[pc];
        const float* row = t.inv.data() + (size_t)pc * n;
        float am = 0.0f;
        if (nb > 0) for (int i = 0; i < n; ++i) am = std::max(am, std::fabs(row[i]));
        const float sc = am / 127.0f;
        for (int i = 0; i < n; ++i) {
            const int8_t q = sc > 0.0f ? (int8_t)std::clamp(std::nearbyint(row[i] / sc), -127.0f, 127.0f) : (int8_t)0;
            tinv[is_v ? ((size_t)j * n + i) : ((size_t)i * n + j)] = q;
        }
        taux[j]         = nb > 0 ? t.step[pc] * sc : 0.0f;
        taux[2 * n + j] = (float)nb;
    }
    for (int i = 0; i < n; ++i) taux[n + i] = t.mu[i];

    // Bit-pack rows
    const int nw = ((int)std::nearbyint((double)avg_bits * n) + 31) / 32;
    codes.assign((size_t)n_tok * nw, 0u);
    std::vector<float> yr(n);
    for (int r = 0; r < n_tok; ++r) {
        const float* xcr = xc.data() + (size_t)r * n;
        for (int c = 0; c < n; ++c) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)xcr[i] * (double)t.fwd[(size_t)i * n + c];
            yr[c] = (float)acc;
        }
        uint32_t* dst = codes.data() + (size_t)r * nw;
        int off = 0;
        for (int j = 0; j < n; ++j) {
            const int pc = pperm[j];
            const int nb = (int)t.bits[pc];
            if (nb == 0) continue;
            const float half = (float)(1 << (nb - 1));
            const float q = std::floor(yr[pc] / t.step[pc]);
            const int code = (int)std::clamp(q, -half, half - 1.0f);
            const uint32_t uval = (uint32_t)(code + (1 << (nb - 1))) & ((1u << nb) - 1u);
            dst[off / 32] |= uval << (off % 32);
            if ((off % 32) + nb > 32) dst[off / 32 + 1] |= uval >> (32 - (off % 32));
            off += nb;
        }
    }
    return true;
}

// Reconstruct one row directly from packed (codes, tinv, taux) — exact math of kvq-attn!
inline void cpu_unpack_row(
    const uint32_t* code_row, const int8_t* tinv, const float* taux, int n, bool is_v, float* x_out) {
    for (int i = 0; i < n; ++i) x_out[i] = taux[n + i]; // mu
    int off = 0;
    for (int j = 0; j < n; ++j) {
        const int nb = (int)taux[2 * n + j];
        if (nb == 0) continue;
        const int w = off / 32;
        const int sh = off % 32;
        uint32_t u = code_row[w] >> sh;
        if (sh + nb > 32) u |= code_row[w + 1] << (32 - sh);
        u &= ((1u << nb) - 1u);
        const float yc = ((float)(int)u - (float)(1 << (nb - 1)) + 0.5f) * taux[j];
        for (int i = 0; i < n; ++i) {
            const int8_t iq = tinv[is_v ? ((size_t)j * n + i) : ((size_t)i * n + j)];
            x_out[i] += yc * (float)iq;
        }
        off += nb;
    }
}

// ============================================================================
// 2. GPU Kernels for Generalized-KLT Chunk Fit & Bit-Packing
// ============================================================================

#define INK_KVQ_FIT_PARTS 64
#define INK_KVQ_FIT_LANES 8
#define INK_KVQ_FIT_RB    16
#define INK_KVQ_TAB_NT    1024
#define INK_KVQ_TAB_P     4
#define INK_KVQ_TAB_ROWS  32
#define INK_KVQ_BITS_NT   256

static __device__ __forceinline__ float kvq_e4m3_to_f32(uint8_t x) {
    __nv_fp8_e4m3 v;
    v.__x = x;
    return (float)v;
}

// Dequantize Strata FP8 rows [n_rows, G, D] + scales [n_rows, G] -> F32 [G, n_rows, D]
// Grid: (n_rows, G), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_dequant_fp8_to_gnd(
    const uint8_t* __restrict__ src_f8, // [n_rows, G, D]
    const float*   __restrict__ src_sc, // [n_rows, G]
    float*         __restrict__ dst,    // [G, n_rows, D]
    int n_rows, int G) {
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (r >= n_rows || g >= G) return;
    const size_t hbase = (size_t)r * G + g;
    const float sc = src_sc[hbase];
    const float v = kvq_e4m3_to_f32(src_f8[hbase * kKvqD + d]) * sc;
    dst[((size_t)g * n_rows + r) * kKvqD + d] = v;
}

// Transpose/copy F32 [n_rows, G, D] -> F32 [G, n_rows, D] (for unit tests / F32 inputs)
static __global__ void __launch_bounds__(128) k_kvq_copy_f32_to_gnd(
    const float* __restrict__ src, // [n_rows, G, D]
    float*       __restrict__ dst, // [G, n_rows, D]
    int n_rows, int G) {
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int d = threadIdx.x;
    if (r >= n_rows || g >= G) return;
    dst[((size_t)g * n_rows + r) * kKvqD + d] = src[((size_t)r * G + g) * kKvqD + d];
}

// Column mean part sums in double: x is [B, n, D]
// Grid: (D/32, INK_KVQ_FIT_PARTS, B), Block: (32, INK_KVQ_FIT_LANES)
static __global__ void k_kvq_col_mean_part(
    const float* __restrict__ x, double* __restrict__ part, int D, int n) {
    __shared__ double acc[INK_KVQ_FIT_LANES][32];
    const int c = blockIdx.x * 32 + threadIdx.x;
    const int b = blockIdx.z;
    const int nr = (n + INK_KVQ_FIT_PARTS - 1) / INK_KVQ_FIT_PARTS;
    const int r0 = blockIdx.y * nr;
    const int r1 = min(n, r0 + nr);
    double s = 0.0;
    if (c < D) {
        const float* xb = x + (size_t)b * n * D + c;
        for (int r = r0 + threadIdx.y; r < r1; r += INK_KVQ_FIT_LANES) {
            s += (double)xb[(size_t)r * D];
        }
    }
    acc[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < D) {
        for (int l = 1; l < INK_KVQ_FIT_LANES; ++l) s += acc[l][threadIdx.x];
        part[((size_t)b * INK_KVQ_FIT_PARTS + blockIdx.y) * D + c] = s;
    }
}

// Finalize column mean: mu[b, c] = sum_p part / n; also write into tab row 2*D
static __global__ void k_kvq_col_mean_final(
    const double* __restrict__ part, float* __restrict__ tab, int D, int n, int64_t st1, int64_t st2) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= D) return;
    double s = 0.0;
    for (int p = 0; p < INK_KVQ_FIT_PARTS; ++p) {
        s += part[((size_t)b * INK_KVQ_FIT_PARTS + p) * D + c];
    }
    tab[b * st2 + (int64_t)2 * D * st1 + c] = (float)(s / n);
}

// Center x in-place: x[b, r, c] -= mu[b, c] (where mu is at tab[b, 2*D, c])
// Grid: (n, B), Block: 128
static __global__ void __launch_bounds__(128) k_kvq_center_inplace(
    float* __restrict__ x, const float* __restrict__ tab, int D, int n, int64_t st1, int64_t st2) {
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    const int c = threadIdx.x;
    if (r >= n || c >= D) return;
    const float mu = tab[b * st2 + (int64_t)2 * D * st1 + c];
    x[((size_t)b * n + r) * D + c] -= mu;
}

template <typename T>
static __device__ __forceinline__ T kvq_shfl_xor(T v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}

template <typename T>
static __device__ T kvq_tab_sum(T v, T* red) {
    for (int o = 16; o > 0; o >>= 1) v += kvq_shfl_xor(v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    T s = 0;
    for (int w = 0; w < INK_KVQ_TAB_NT / 32; ++w) s += red[w];
    return s;
}

static __global__ void __launch_bounds__(INK_KVQ_TAB_NT) k_kvq_tab_chol(
    const float* __restrict__ tab, int64_t st1, int64_t st2,
    double* __restrict__ L_all, int* __restrict__ st_all, float* __restrict__ ridge_all, int n) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int jj = tid % 256;
    const int part = tid / 256;
    const float* M = tab + b * st2 + (int64_t)n * st1;
    double* Lc = L_all + (size_t)b * n * n;

    __shared__ double pd[INK_KVQ_TAB_P][256];
    __shared__ double sh_tr;
    __shared__ double sh_ljj;
    __shared__ int sh_fail;

    if (tid == 0) {
        double tr = 0.0;
        for (int i = 0; i < n; ++i) tr += (double)M[i * st1 + i];
        sh_tr = tr;
    }
    __syncthreads();

    const double ridges[3] = { 1e-6, 1e-4, 1e-2 };
    bool ok = false;
    for (int q = 0; q < 3 && !ok; ++q) {
        const double add = ridges[q] * sh_tr / n;
        for (int idx = tid; idx < n * n; idx += INK_KVQ_TAB_NT) {
            const int k = idx / n;
            const int i = idx % n;
            Lc[idx] = (double)M[k * st1 + i] + (i == k ? add : 0.0);
        }
        __syncthreads();
        ok = true;
        for (int j = 0; j < n; ++j) {
            if (tid < 32) {
                double s = 0.0;
                for (int k = tid; k < j; k += 32) {
                    const double v = Lc[(size_t)k * n + j];
                    s += v * v;
                }
                for (int o = 16; o > 0; o >>= 1) s += kvq_shfl_xor(s, o);
                if (tid == 0) {
                    s = Lc[(size_t)j * n + j] - s;
                    sh_fail = !(s > 0.0);
                    if (!sh_fail) {
                        sh_ljj = sqrt(s);
                        Lc[(size_t)j * n + j] = sh_ljj;
                    }
                }
            }
            __syncthreads();
            if (sh_fail) { ok = false; break; }
            const int i = j + 1 + jj;
            if (i < n) {
                double v = 0.0;
                for (int k = part; k < j; k += INK_KVQ_TAB_P) {
                    v += Lc[(size_t)k * n + i] * Lc[(size_t)k * n + j];
                }
                pd[part][jj] = v;
            }
            __syncthreads();
            if (i < n && part == 0) {
                Lc[(size_t)j * n + i] = (Lc[(size_t)j * n + i] - ((pd[0][jj] + pd[1][jj]) + (pd[2][jj] + pd[3][jj]))) / sh_ljj;
            }
            __syncthreads();
        }
        if (tid == 0) ridge_all[b] = (float)ridges[q];
        __syncthreads();
    }
    if (tid == 0) st_all[b] = ok ? 0 : 1;
    if (!ok) return;
    for (int idx = tid; idx < n * n; idx += INK_KVQ_TAB_NT) {
        if (idx % n < idx / n) Lc[idx] = 0.0;
    }
}

static __global__ void k_kvq_tab_ptrs(
    const double* L_all, double* U_all, const double** pa, double** pb, int n, int B) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        pa[b] = L_all + (size_t)b * n * n;
        pb[b] = U_all + (size_t)b * n * n;
    }
}

static __global__ void k_kvq_tab_cov(
    const float* __restrict__ cov, int64_t sc1, int64_t sc2,
    double* __restrict__ C_all, int n, double inv_n) {
    const int b = blockIdx.y;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * n; idx += gridDim.x * blockDim.x) {
        C_all[(size_t)b * n * n + idx] = (double)cov[b * sc2 + (idx / n) * sc1 + idx % n] * inv_n;
    }
}

static __global__ void k_kvq_tab_sym(const double* __restrict__ S_all, float* __restrict__ A_all, int n) {
    const int b = blockIdx.y;
    const double* S = S_all + (size_t)b * n * n;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * n; idx += gridDim.x * blockDim.x) {
        const int i = idx / n;
        const int j = idx % n;
        A_all[(size_t)b * n * n + idx] = (float)(0.5 * (S[(size_t)j * n + i] + S[(size_t)i * n + j]));
    }
}

static __global__ void __launch_bounds__(INK_KVQ_TAB_NT) k_kvq_tab_tred2(
    float* __restrict__ A_all, float* __restrict__ D_all, float* __restrict__ E_all,
    const int* __restrict__ st_all, int n) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int jj = tid % 256;
    const int part = tid / 256;
    if (st_all[b] != 0) return;
    float* a = A_all + (size_t)b * n * n;

    __shared__ float d[256];
    __shared__ float e[256];
    __shared__ float pp[INK_KVQ_TAB_P][256];
    __shared__ float red[INK_KVQ_TAB_NT / 32];

#define INK_KVQ_V(i, j) a[(size_t)(i) * n + (j)]
    for (int j = tid; j < n; j += INK_KVQ_TAB_NT) d[j] = INK_KVQ_V(n - 1, j);
    __syncthreads();

    for (int i = n - 1; i > 0; --i) {
        float part_s = 0.0f;
        for (int k = tid; k < i; k += INK_KVQ_TAB_NT) part_s += fabsf(d[k]);
        const float scale = kvq_tab_sum(part_s, red);
        if (scale == 0.0f) {
            if (tid == 0) e[i] = d[i - 1];
            __syncthreads();
            for (int j = tid; j < i; j += INK_KVQ_TAB_NT) {
                d[j] = INK_KVQ_V(i - 1, j);
                INK_KVQ_V(i, j) = 0.0f;
                INK_KVQ_V(j, i) = 0.0f;
            }
            if (tid == 0) d[i] = 0.0f;
            __syncthreads();
            continue;
        }
        part_s = 0.0f;
        for (int k = tid; k < i; k += INK_KVQ_TAB_NT) {
            const float v = __fdiv_rn(d[k], scale);
            d[k] = v;
            part_s += v * v;
        }
        float h = kvq_tab_sum(part_s, red);
        const float f = d[i - 1];
        float g = __fsqrt_rn(h);
        if (f > 0.0f) g = -g;
        h = h - f * g;
        __syncthreads();
        if (tid == 0) {
            e[i] = scale * g;
            d[i - 1] = f - g;
        }
        __syncthreads();
        if (jj < i) {
            float s = 0.0f;
#pragma unroll 8
            for (int k = part; k < i; k += INK_KVQ_TAB_P) s += INK_KVQ_V(k, jj) * d[k];
            pp[part][jj] = s;
        }
        __syncthreads();
        part_s = 0.0f;
        if (tid < i) {
            const float v = __fdiv_rn((pp[0][tid] + pp[1][tid]) + (pp[2][tid] + pp[3][tid]), h);
            e[tid] = v;
            INK_KVQ_V(tid, i) = d[tid];
            part_s = v * d[tid];
        }
        const float hh = __fdiv_rn(kvq_tab_sum(part_s, red), h + h);
        if (tid < i) e[tid] -= hh * d[tid];
        __syncthreads();
        if (jj < i) {
            const float dj = d[jj];
            const float ej = e[jj];
#pragma unroll 8
            for (int k = part; k < i; k += INK_KVQ_TAB_P) {
                INK_KVQ_V(k, jj) -= __fadd_rn(__fmul_rn(dj, e[k]), __fmul_rn(ej, d[k]));
            }
        }
        __syncthreads();
        if (tid < i) {
            d[tid] = INK_KVQ_V(i - 1, tid);
            INK_KVQ_V(i, tid) = 0.0f;
        }
        if (tid == 0) d[i] = h;
        __syncthreads();
    }

    for (int i = 0; i < n - 1; ++i) {
        if (tid == 0) {
            INK_KVQ_V(n - 1, i) = INK_KVQ_V(i, i);
            INK_KVQ_V(i, i) = 1.0f;
        }
        __syncthreads();
        const float h = d[i + 1];
        if (h != 0.0f) {
            if (tid <= i) d[tid] = __fdiv_rn(INK_KVQ_V(tid, i + 1), h);
            __syncthreads();
            if (jj <= i) {
                float s = 0.0f;
#pragma unroll 8
                for (int k = part; k <= i; k += INK_KVQ_TAB_P) s += INK_KVQ_V(k, i + 1) * INK_KVQ_V(k, jj);
                pp[part][jj] = s;
            }
            __syncthreads();
            if (jj <= i) {
                const float g = (pp[0][jj] + pp[1][jj]) + (pp[2][jj] + pp[3][jj]);
#pragma unroll 8
                for (int k = part; k <= i; k += INK_KVQ_TAB_P) INK_KVQ_V(k, jj) -= g * d[k];
            }
            __syncthreads();
        }
        if (tid <= i) INK_KVQ_V(tid, i + 1) = 0.0f;
        __syncthreads();
    }
    if (tid < n) {
        D_all[(size_t)b * n + tid] = INK_KVQ_V(n - 1, tid);
        E_all[(size_t)b * n + tid] = tid + 1 < n ? e[tid + 1] : 0.0f;
    }
    __syncthreads();
    if (tid < n) INK_KVQ_V(n - 1, tid) = (tid == n - 1) ? 1.0f : 0.0f;
#undef INK_KVQ_V
}

static __global__ void k_kvq_tab_ql(
    float* __restrict__ D_all, float* __restrict__ E_all,
    int4* __restrict__ hdr_all, int* __restrict__ nh_all, float2* __restrict__ cs_all,
    int* __restrict__ perm_all, float* __restrict__ W_all, int* __restrict__ st_all,
    int n, int cap_h, int cap) {
    __shared__ float d[256];
    __shared__ float e[256];
    const int b = blockIdx.x;
    if (threadIdx.x != 0 || st_all[b] != 0) return;
    for (int i = 0; i < n; ++i) {
        d[i] = D_all[(size_t)b * n + i];
        e[i] = E_all[(size_t)b * n + i];
    }
    int4* hdr = hdr_all + (size_t)b * cap_h;
    float2* rcs = cs_all + (size_t)b * cap;
    int* perm = perm_all + (size_t)b * n;

    const float eps = 1.1920929e-07f;
    float f = 0.0f, tst1 = 0.0f;
    int nh = 0, nr = 0;
    for (int l = 0; l < n; ++l) {
        tst1 = fmaxf(tst1, fabsf(d[l]) + fabsf(e[l]));
        int m = l;
        while (m < n - 1 && fabsf(e[m]) > eps * tst1) ++m;
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 100 || nh >= cap_h || nr + (m - l) > cap) {
                    st_all[b] = 2;
                    return;
                }
                hdr[nh++] = make_int4(l, m, nr, 0);
                float g = d[l];
                float p = __fdiv_rn(d[l + 1] - g, 2.0f * e[l]);
                float r = hypotf(p, 1.0f);
                if (p < 0.0f) r = -r;
                d[l] = __fdiv_rn(e[l], p + r);
                d[l + 1] = e[l] * (p + r);
                const float dl1 = d[l + 1];
                float h = g - d[l];
                for (int i = l + 2; i < n; ++i) d[i] -= h;
                f += h;
                p = d[m];
                float c = 1.0f, c2 = 1.0f, c3 = 1.0f;
                const float el1 = e[l + 1];
                float s = 0.0f, s2 = 0.0f;
                float en = e[m - 1];
                float dn = d[m - 1];
                for (int i = m - 1; i >= l; --i) {
                    const float ei = en, di = dn;
                    if (i > l) { en = e[i - 1]; dn = d[i - 1]; }
                    c3 = c2; c2 = c; s2 = s;
                    g = c * ei;
                    h = c * p;
                    const float q = p * p + ei * ei;
                    float ir;
                    if (q > 1e-30f && q < 1e30f) { ir = rsqrtf(q); r = q * ir; }
                    else { r = hypotf(p, ei); ir = 1.0f / r; }
                    e[i + 1] = s * r;
                    s = ei * ir;
                    c = p * ir;
                    p = c * di - s * g;
                    d[i + 1] = h + s * (c * g + s * di);
                    rcs[nr++] = make_float2(c, s);
                }
                p = __fdiv_rn(-s * s2 * c3 * el1 * e[l], dl1);
                e[l] = s * p;
                d[l] = c * p;
            } while (fabsf(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0f;
    }
    nh_all[b] = nh;
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        float p = d[i];
        for (int j = i + 1; j < n; ++j) if (d[j] < p) { k = j; p = d[j]; }
        if (k != i) {
            d[k] = d[i]; d[i] = p;
            int t = perm[i]; perm[i] = perm[k]; perm[k] = t;
        }
    }
    for (int c = 0; c < n; ++c) W_all[(size_t)b * n + c] = d[c];
}

static __global__ void k_kvq_tab_rot(
    const float* __restrict__ A_all, const int4* __restrict__ hdr_all, const int* __restrict__ nh_all,
    const float2* __restrict__ cs_all, const int* __restrict__ perm_all, const int* __restrict__ st_all,
    double* __restrict__ U_all, int n, int cap_h, int cap) {
    extern __shared__ float rows[]; // [INK_KVQ_TAB_ROWS][n + 1]
    const int b = blockIdx.y;
    const int k0 = blockIdx.x * INK_KVQ_TAB_ROWS;
    const int r = threadIdx.x;
    if (st_all[b] != 0) return;

    const float* a = A_all + (size_t)b * n * n;
    for (int idx = r; idx < INK_KVQ_TAB_ROWS * n; idx += INK_KVQ_TAB_ROWS) {
        const int rr = idx / n;
        const int i = idx % n;
        rows[rr * (n + 1) + i] = (k0 + rr < n) ? a[(size_t)(k0 + rr) * n + i] : 0.0f;
    }
    __syncthreads();

    float* row = rows + r * (n + 1);
    const int4* hdr = hdr_all + (size_t)b * cap_h;
    const float2* rcs = cs_all + (size_t)b * cap;
    const int nh = nh_all[b];
    int base = 0;
    float2 cl = (r < cap) ? rcs[r] : make_float2(0.0f, 0.0f);
    for (int t = 0; t < nh; ++t) {
        const int4 hd = hdr[t];
        float zn = row[hd.y];
        for (int i = hd.y - 1, j = hd.z; i >= hd.x; --i, ++j) {
            if (j >= base + 32) {
                base += 32;
                cl = (base + r < cap) ? rcs[base + r] : make_float2(0.0f, 0.0f);
            }
            const float c = __shfl_sync(0xFFFFFFFFu, cl.x, j - base);
            const float s = __shfl_sync(0xFFFFFFFFu, cl.y, j - base);
            const float zi = row[i];
            row[i + 1] = s * zi + c * zn;
            zn = c * zi - s * zn;
        }
        row[hd.x] = zn;
    }
    __syncthreads();

    const int* perm = perm_all + (size_t)b * n;
    double* U = U_all + (size_t)b * n * n;
    if (k0 + r < n) {
        for (int c = 0; c < n; ++c) U[(size_t)c * n + k0 + r] = (double)row[perm[c]];
    }
}

static __global__ void k_kvq_tab_sign(double* __restrict__ U_all, const int* __restrict__ st_all, int n) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int l = threadIdx.x & 31;
    if (st_all[b] != 0 || c >= n) return;
    double* u = U_all + (size_t)b * n * n + (size_t)c * n;
    double vm = -1.0;
    int im = n;
    for (int i = l; i < n; i += 32) {
        if (fabs(u[i]) > vm) { vm = fabs(u[i]); im = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const double vo = kvq_shfl_xor(vm, o);
        const int io = kvq_shfl_xor(im, o);
        if (vo > vm || (vo == vm && io < im)) { vm = vo; im = io; }
    }
    if (u[im] < 0.0) {
        for (int i = l; i < n; i += 32) u[i] = -u[i];
    }
}

static __global__ void k_kvq_tab_rows(
    const double* __restrict__ R_all, const int* __restrict__ st_all,
    float* __restrict__ tab, int64_t st1, int64_t st2, int n, int r0) {
    const int b = blockIdx.y;
    const bool ok = st_all[b] == 0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * n; idx += gridDim.x * blockDim.x) {
        tab[b * st2 + (int64_t)(r0 + idx / n) * st1 + idx % n] = ok ? (float)R_all[(size_t)b * n * n + idx] : 0.0f;
    }
}

static __global__ void k_kvq_tab_final(
    const float* __restrict__ W_all, const int* __restrict__ st_all, const float* __restrict__ ridge_all,
    float* __restrict__ tab, int64_t st1, int64_t st2, int n) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const bool ok = st_all[b] == 0;
    float* t = tab + b * st2;
    for (int c = tid; c < n; c += blockDim.x) {
        if (!ok) t[(int64_t)2 * n * st1 + c] = 0.0f;
        t[(int64_t)(2 * n + 1) * st1 + c] = ok ? __fsqrt_rn(fmaxf(W_all[(size_t)b * n + c], 1e-30f)) : 0.0f;
        t[(int64_t)(2 * n + 2) * st1 + c] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float* r = t + (int64_t)(2 * n + 2) * st1;
        r[0] = 0.0f; // NO_VGAIN: gain_den = 0 for both K and V
        r[1] = (float)st_all[b];
        r[2] = ridge_all[b];
    }
}

template <int op>
static __device__ double kvq_bits_red(double v, double* red) {
    for (int o = 16; o > 0; o >>= 1) {
        const double w = kvq_shfl_xor(v, o);
        v = (op == 0) ? (v + w) : (op == 1 ? fmin(v, w) : fmax(v, w));
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    double r = red[0];
    for (int w = 1; w < INK_KVQ_BITS_NT / 32; ++w) {
        r = (op == 0) ? (r + red[w]) : (op == 1 ? fmin(r, red[w]) : fmax(r, red[w]));
    }
    return r;
}

// par_out layout per task b: [4, n] float:
//   row 0: step[c] (indexed by original component c)
//   row 1: bits[c]
//   row 2: bit_off[c] (assigned in descending bits 8..0 order)
//   row 3: [0] = 0.0f (NO_VGAIN)
static __global__ void __launch_bounds__(INK_KVQ_BITS_NT) k_kvq_fit_bits(
    const float* __restrict__ tab, int64_t st1, int64_t st2,
    float* __restrict__ par_out, int64_t so1, int64_t so2, int n, float avg_bits) {
    extern __shared__ double ideal[]; // [n], then int bb[n]
    int* bb = (int*)(ideal + n);
    __shared__ double red[INK_KVQ_BITS_NT / 32];
    __shared__ int ibs[INK_KVQ_BITS_NT / 32];
    __shared__ int sh_best;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* sg = tab + b * st2 + (int64_t)(2 * n + 1) * st1;

    const int64_t target = min(max((int64_t)nearbyint((double)avg_bits * n), (int64_t)0), (int64_t)n * kKvqMaxBits);
    double lo = DBL_MAX, hi = -DBL_MAX;
    for (int c = tid; c < n; c += INK_KVQ_BITS_NT) {
        const double var = (double)sg[c] * (double)sg[c];
        ideal[c] = 0.5 * log2(fmax(var, 1e-30));
        lo = fmin(lo, ideal[c]);
        hi = fmax(hi, ideal[c]);
    }
    lo = kvq_bits_red<1>(lo, red) - 20.0;
    hi = kvq_bits_red<2>(hi, red) + 20.0;
    double th = 0.0;
    for (int it = 0; it < 60; ++it) {
        th = 0.5 * (lo + hi);
        double s = 0.0;
        for (int c = tid; c < n; c += INK_KVQ_BITS_NT) {
            s += fmin(fmax(ideal[c] - th, 0.0), (double)kKvqMaxBits);
        }
        if (kvq_bits_red<0>(s, red) > (double)target) lo = th; else hi = th;
    }
    double s = 0.0;
    for (int c = tid; c < n; c += INK_KVQ_BITS_NT) {
        ideal[c] -= th;
        bb[c] = (int)fmin(fmax(nearbyint(ideal[c]), 0.0), (double)kKvqMaxBits);
        s += (double)bb[c];
    }
    int64_t sum = (int64_t)kvq_bits_red<0>(s, red);
    while (sum != target) {
        const bool down = sum > target;
        double vb = down ? -DBL_MAX : DBL_MAX;
        int ib = n;
        for (int c = tid; c < n; c += INK_KVQ_BITS_NT) {
            if (down ? (bb[c] > 0) : (bb[c] < kKvqMaxBits)) {
                const double dc = (double)bb[c] - ideal[c];
                if (down ? (dc > vb) : (dc < vb)) { vb = dc; ib = c; }
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const double vo = kvq_shfl_xor(vb, o);
            const int io = kvq_shfl_xor(ib, o);
            if ((down ? (vo > vb) : (vo < vb)) || (vo == vb && io < ib)) { vb = vo; ib = io; }
        }
        __syncthreads();
        if ((tid & 31) == 0) { red[tid >> 5] = vb; ibs[tid >> 5] = ib; }
        __syncthreads();
        if (tid == 0) {
            double v = red[0];
            int ii = ibs[0];
            for (int w = 1; w < INK_KVQ_BITS_NT / 32; ++w) {
                if ((down ? (red[w] > v) : (red[w] < v)) || (red[w] == v && ibs[w] < ii)) {
                    v = red[w]; ii = ibs[w];
                }
            }
            sh_best = (ii < n) ? ii : -1;
            if (ii < n) bb[ii] += down ? -1 : 1;
        }
        __syncthreads();
        if (sh_best < 0) break;
        sum += down ? -1 : 1;
    }

    float* o = par_out + b * so2;
    for (int c = tid; c < n; c += INK_KVQ_BITS_NT) o[3 * so1 + c] = 0.0f;
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        for (int nb = kKvqMaxBits; nb >= 0; --nb) {
            for (int c = 0; c < n; ++c) {
                if (bb[c] != nb) continue;
                o[c]           = nb ? (kGaussStepDev[nb] * sg[c]) : 0.0f;
                o[so1 + c]     = (float)nb;
                o[2 * so1 + c] = (float)off;
                off += nb;
            }
        }
        o[3 * so1] = 0.0f; // NO_VGAIN
    }
}

// Pack tinv [2*G, D, D] int8 and taux [2*G, 3, D] float at slots (2*g + (is_v ? 1 : 0))
static __global__ void __launch_bounds__(256) k_kvq_fit_pack(
    const float* __restrict__ tab, int64_t st1, int64_t st2,
    const float* __restrict__ par, int64_t sp1, int64_t sp2,
    int8_t* __restrict__ tinv, int64_t si2, // stride between head slots (2*D*D for interleaved K/V!)
    float* __restrict__ taux, int64_t sa2,  // stride between head slots (2*3*D for interleaved K/V!)
    int n, bool is_v) {
    extern __shared__ int pperm[]; // [n]
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* pb = par + b * sp2;
    const float* inv_src = tab + b * st2 + (int64_t)n * st1;
    const float* mu_src  = tab + b * st2 + (int64_t)2 * n * st1;

    if (tid == 0) {
        int j = 0;
        for (int nb = kKvqMaxBits; nb >= 0; --nb) {
            for (int c = 0; c < n; ++c) {
                if ((int)pb[sp1 + c] == nb) pperm[j++] = c;
            }
        }
    }
    __syncthreads();

    int8_t* inv_dst = tinv + b * si2;
    float*  aux_dst = taux + b * sa2;

    for (int c = tid / 32; c < n; c += blockDim.x / 32) {
        const int pc = pperm[c];
        const float bits = pb[sp1 + pc];
        const float* row = inv_src + (int64_t)pc * st1;
        float m = 0.0f;
        for (int i = tid & 31; i < n && bits != 0.0f; i += 32) m = fmaxf(m, fabsf(row[i]));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, kvq_shfl_xor(m, o));
        const float s = __fdiv_rn(m, 127.0f);
        for (int i = tid & 31; i < n; i += 32) {
            const int8_t q = s > 0.0f ? (int8_t)fminf(fmaxf(rintf(__fdiv_rn(row[i], s)), -127.0f), 127.0f) : (int8_t)0;
            inv_dst[is_v ? ((int64_t)c * n + i) : ((int64_t)i * n + c)] = q;
        }
        if ((tid & 31) == 0) {
            aux_dst[c]         = (bits != 0.0f) ? (pb[pc] * s) : 0.0f;
            aux_dst[2 * n + c] = bits;
        }
    }
    for (int i = tid; i < n; i += blockDim.x) aux_dst[n + i] = mu_src[i];
}

// Quantize rotated rows y [B, n_rows, D] -> bit-packed codes [B, dst_row_stride, nw] (NO_VGAIN)
static __global__ void __launch_bounds__(256) k_kvq_fit_code(
    const float* __restrict__ y, const float* __restrict__ par,
    uint32_t* __restrict__ rows, int D, int n_rows, int nw,
    int64_t sp1, int64_t sp2, int64_t dst_row_stride_words, int64_t dst_head_stride_words) {
    extern __shared__ float smem[];
    float* ys = smem;                                       // [INK_KVQ_FIT_RB][D + 1]
    uint32_t* ws = (uint32_t*)(ys + INK_KVQ_FIT_RB * (D + 1)); // [INK_KVQ_FIT_RB][nw]

    const int b = blockIdx.y;
    const int r0 = blockIdx.x * INK_KVQ_FIT_RB;
    const int nr = min(INK_KVQ_FIT_RB, n_rows - r0);
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const float* pb = par + b * sp2;

    for (int j = tid; j < nr * D; j += nthr) {
        const int rr = j / D;
        const int c = j % D;
        ys[rr * (D + 1) + c] = y[((size_t)b * n_rows + (r0 + rr)) * D + c];
    }
    for (int j = tid; j < INK_KVQ_FIT_RB * nw; j += nthr) ws[j] = 0u;
    __syncthreads();

    for (int c = tid; c < D; c += nthr) {
        const int nb = (int)pb[sp1 + c];
        if (nb == 0) continue;
        const float step = pb[c];
        const int o = (int)pb[2 * sp1 + c];
        const float half = (float)(1 << (nb - 1));
        for (int rr = 0; rr < nr; ++rr) {
            const float v = ys[rr * (D + 1) + c];
            const float q = floorf(__fdiv_rn(v, step));
            const int code = (int)fminf(fmaxf(q, -half), half - 1.0f);
            const uint32_t u = (uint32_t)(code + (1 << (nb - 1))) & ((1u << nb) - 1u);
            atomicOr(ws + rr * nw + o / 32, u << (o % 32));
            if ((o % 32) + nb > 32) {
                atomicOr(ws + rr * nw + o / 32 + 1, u >> (32 - (o % 32)));
            }
        }
    }
    __syncthreads();

    for (int j = tid; j < nr * nw; j += nthr) {
        const int rr = j / nw;
        const int w = j % nw;
        rows[b * dst_head_stride_words + (int64_t)(r0 + rr) * dst_row_stride_words + w] = ws[j];
    }
}

// ============================================================================
// 3. GPU Chunk Fitter Driver (aliases a caller-owned workspace buffer)
// ============================================================================

struct InkKvqFitWorkspace {
    static constexpr size_t align256(size_t x) noexcept { return (x + 255ull) & ~255ull; }

    // Total workspace bytes needed to fit B=8 heads of up to max_rows rows (default 8192) for K or V
    static size_t required_bytes(int max_rows = kKvqChunkRows, int B = kKvqG) noexcept {
        constexpr int n = kKvqD;
        constexpr size_t nn = (size_t)n * n;
        constexpr int cap_h = 16 * n;
        constexpr int cap   = 3 * n * n / 2;
        size_t off = 0;
        off += align256((size_t)B * max_rows * n * sizeof(float));          // x_f32
        off += align256((size_t)B * max_rows * n * sizeof(float));          // y_f32
        off += align256((size_t)B * (2 * n + 3) * n * sizeof(float));       // tab
        off += align256((size_t)B * 4 * n * sizeof(float));                 // par
        off += align256((size_t)B * INK_KVQ_FIT_PARTS * n * sizeof(double));// mean_part
        off += align256((size_t)B * nn * sizeof(double));                   // Cd
        off += align256((size_t)B * nn * sizeof(double));                   // Lc
        off += align256((size_t)B * nn * sizeof(double));                   // U
        off += align256((size_t)B * nn * sizeof(float));                    // A
        off += align256((size_t)B * n * sizeof(float));                     // Dv
        off += align256((size_t)B * n * sizeof(float));                     // Ev
        off += align256((size_t)B * n * sizeof(float));                     // W
        off += align256((size_t)B * n * sizeof(int));                       // perm
        off += align256((size_t)B * cap_h * sizeof(int4));                  // hdr
        off += align256((size_t)B * cap * sizeof(float2));                  // cs
        off += align256((size_t)B * sizeof(int));                           // nh
        off += align256((size_t)B * sizeof(float));                         // rg
        off += align256((size_t)B * sizeof(int));                           // st
        off += align256((size_t)2 * B * sizeof(double*));                   // ptrs
        return off;
    }

    // Fit one component (K if !is_v, V if is_v) for B=kKvqG heads, n_rows <= max_rows.
    // Input:
    //   - Either (src_fp8 != nullptr && src_sc != nullptr): Strata FP8 rows [n_rows, G, D] + scales [n_rows, G]
    //   - Or (src_f32 != nullptr): F32 rows [n_rows, G, D]
    //   - d_metric: [G, D, D] F32 symmetric PSD error metric on device (row-major per head)
    // Output (on device):
    //   - d_tinv_base: [2*G, D, D] int8; writes slots 2*g + (is_v ? 1 : 0)
    //   - d_taux_base: [2*G, 3, D] float; writes slots 2*g + (is_v ? 1 : 0)
    //   - d_codes: [G, dst_rows, nw] uint32; writes rows [0..n_rows) per head
    static bool fit_and_pack_gpu(
        void* ws_base, size_t ws_bytes,
        cublasHandle_t cublas, cudaStream_t stream,
        const uint8_t* d_src_fp8, const float* d_src_sc, const float* d_src_f32,
        const float* d_metric, // [G, D, D]
        int n_rows, bool is_v,
        int8_t* d_tinv_base,   // [2*G, D, D]
        float*  d_taux_base,   // [2*G, 3, D]
        uint32_t* d_codes,     // [G, dst_rows, nw]
        int dst_rows = kKvqChunkRows) {
        constexpr int n = kKvqD;
        constexpr int B = kKvqG;
        constexpr size_t nn = (size_t)n * n;
        constexpr int cap_h = 16 * n;
        constexpr int cap   = 3 * n * n / 2;
        if (n_rows < 1 || ws_bytes < required_bytes(n_rows, B)) return false;

        char* wp = (char*)ws_base;
        size_t off = 0;
        auto take = [&](size_t bytes) -> char* {
            char* p = wp + off;
            off += align256(bytes);
            return p;
        };
        float*   x_f32 = (float*)  take((size_t)B * n_rows * n * sizeof(float));
        float*   y_f32 = (float*)  take((size_t)B * n_rows * n * sizeof(float));
        float*   tab   = (float*)  take((size_t)B * (2 * n + 3) * n * sizeof(float));
        float*   par   = (float*)  take((size_t)B * 4 * n * sizeof(float));
        double*  mpart = (double*) take((size_t)B * INK_KVQ_FIT_PARTS * n * sizeof(double));
        double*  Cd    = (double*) take((size_t)B * nn * sizeof(double));
        double*  Lc    = (double*) take((size_t)B * nn * sizeof(double));
        double*  U     = (double*) take((size_t)B * nn * sizeof(double));
        float*   A     = (float*)  take((size_t)B * nn * sizeof(float));
        float*   Dv    = (float*)  take((size_t)B * n * sizeof(float));
        float*   Ev    = (float*)  take((size_t)B * n * sizeof(float));
        float*   W     = (float*)  take((size_t)B * n * sizeof(float));
        int*     pm    = (int*)    take((size_t)B * n * sizeof(int));
        int4*    hd    = (int4*)   take((size_t)B * cap_h * sizeof(int4));
        float2*  rc    = (float2*) take((size_t)B * cap * sizeof(float2));
        int*     nh    = (int*)    take((size_t)B * sizeof(int));
        float*   rg    = (float*)  take((size_t)B * sizeof(float));
        int*     st    = (int*)    take((size_t)B * sizeof(int));
        double** pp    = (double**)take((size_t)2 * B * sizeof(double*));

        const int64_t st1 = n;
        const int64_t st2 = (int64_t)(2 * n + 3) * n;

        // 1. Dequantize / layout -> x_f32 [B, n_rows, D]
        if (d_src_fp8 && d_src_sc) {
            k_kvq_dequant_fp8_to_gnd<<<dim3(n_rows, B), n, 0, stream>>>(d_src_fp8, d_src_sc, x_f32, n_rows, B);
        } else if (d_src_f32) {
            k_kvq_copy_f32_to_gnd<<<dim3(n_rows, B), n, 0, stream>>>(d_src_f32, x_f32, n_rows, B);
        } else {
            return false;
        }

        // 2. Mean -> tab[b, 2*n, :], center x_f32 in-place
        k_kvq_col_mean_part<<<dim3(n / 32, INK_KVQ_FIT_PARTS, B), dim3(32, INK_KVQ_FIT_LANES), 0, stream>>>(x_f32, mpart, n, n_rows);
        k_kvq_col_mean_final<<<dim3((n + 255) / 256, B), 256, 0, stream>>>(mpart, tab, n, n_rows, st1, st2);
        k_kvq_center_inplace<<<dim3(n_rows, B), n, 0, stream>>>(x_f32, tab, n, n_rows, st1, st2);

        // 3. Copy metric -> tab[b, n..2n-1, :] and compute cov = x_f32^T * x_f32 -> tab[b, 0..n-1, :]
        for (int b = 0; b < B; ++b) {
            if (cudaMemcpyAsync(tab + b * st2 + (int64_t)n * st1, d_metric + (size_t)b * nn,
                                nn * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        cublasSetStream(cublas, stream);
        cublasMath_t prev_math = CUBLAS_DEFAULT_MATH;
        cublasGetMathMode(cublas, &prev_math);
        cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);

        const float f_one = 1.0f, f_zero = 0.0f;
        // Column-major view: x_f32[b] is [n x n_rows] -> X * X^T = [n x n] symmetric cov
        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n_rows,
                &f_one, x_f32, n, (long long)n * n_rows,
                x_f32, n, (long long)n * n_rows,
                &f_zero, tab, n, (long long)st2, B) != CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(cublas, prev_math);
            return false;
        }

        // 4. Generalized KLT table fit (Cholesky, S = L^T (cov/n_rows) L, tred2, ql, rot, sign, fwd, inv)
        k_kvq_tab_chol<<<B, INK_KVQ_TAB_NT, 0, stream>>>(tab, st1, st2, Lc, st, rg, n);
        const dim3 grid_nn((unsigned)((nn + 255) / 256), B);
        k_kvq_tab_cov<<<grid_nn, 256, 0, stream>>>(tab, st1, st2, Cd, n, 1.0 / (double)n_rows);

        const double d_one = 1.0, d_zero = 0.0;
        cublasDgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &d_one, Cd, n, nn, Lc, n, nn, &d_zero, U, n, nn, B);
        cublasDgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &d_one, Lc, n, nn, U, n, nn, &d_zero, Cd, n, nn, B);
        k_kvq_tab_sym<<<grid_nn, 256, 0, stream>>>(Cd, A, n);

        k_kvq_tab_tred2<<<B, INK_KVQ_TAB_NT, 0, stream>>>(A, Dv, Ev, st, n);
        k_kvq_tab_ql<<<B, 32, 0, stream>>>(Dv, Ev, hd, nh, rc, pm, W, st, n, cap_h, cap);
        k_kvq_tab_rot<<<dim3((n + INK_KVQ_TAB_ROWS - 1) / INK_KVQ_TAB_ROWS, B), INK_KVQ_TAB_ROWS,
                        INK_KVQ_TAB_ROWS * (n + 1) * sizeof(float), stream>>>(A, hd, nh, rc, pm, st, U, n, cap_h, cap);
        k_kvq_tab_sign<<<dim3((n + 7) / 8, B), 256, 0, stream>>>(U, st, n);

        // fwd row-major = (U^T L^T) column-major -> tab[0..n-1]
        cublasDgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_T, n, n, n, &d_one, U, n, nn, Lc, n, nn, &d_zero, Cd, n, nn, B);
        k_kvq_tab_rows<<<grid_nn, 256, 0, stream>>>(Cd, st, tab, st1, st2, n, 0);

        // inv row-major = (L^-T U) column-major -> tab[n..2n-1]
        const double** pa = (const double**)pp;
        double** pb = pp + B;
        k_kvq_tab_ptrs<<<(B + 31) / 32, 32, 0, stream>>>(Lc, U, pa, pb, n, B);
        cublasDtrsmBatched(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                           n, n, &d_one, pa, n, pb, n, B);
        k_kvq_tab_rows<<<grid_nn, 256, 0, stream>>>(U, st, tab, st1, st2, n, n);
        k_kvq_tab_final<<<B, 256, 0, stream>>>(W, st, rg, tab, st1, st2, n);

        // 5. Reverse water-filling bits + step + bit offsets
        const float avg_bits = is_v ? (float)kKvqBitsV : (float)kKvqBitsK;
        const int64_t sp1 = n;
        const int64_t sp2 = 4 * n;
        k_kvq_fit_bits<<<B, INK_KVQ_BITS_NT, n * (sizeof(double) + sizeof(int)), stream>>>(
            tab, st1, st2, par, sp1, sp2, n, avg_bits);

        // 6. Pack tinv and taux into interleaved slots (2*g + (is_v ? 1 : 0))
        int8_t* tinv_slot0 = d_tinv_base + (is_v ? (int64_t)nn : 0);
        float*  taux_slot0 = d_taux_base + (is_v ? (int64_t)(3 * n) : 0);
        k_kvq_fit_pack<<<B, 256, n * sizeof(int), stream>>>(
            tab, st1, st2, par, sp1, sp2,
            tinv_slot0, (int64_t)(2 * nn),
            taux_slot0, (int64_t)(2 * 3 * n), n, is_v);

        // 7. Rotate y = x_f32 * fwd (column-major: F^T * X where F_col(c,i) = tab[i*n + c], i.e. OP_N on row-major fwd!)
        // Check: row-major fwd[i*n + c] = col-major F(c, i). Then (F * X)(c, r) = sum_i F(c, i) * X(i, r) = sum_i x[r,i] * fwd[i,c] = y[r,c]!
        if (cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n_rows, n,
                &f_one, tab, n, (long long)st2,
                x_f32, n, (long long)n * n_rows,
                &f_zero, y_f32, n, (long long)n * n_rows, B) != CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(cublas, prev_math);
            return false;
        }
        cublasSetMathMode(cublas, prev_math);

        // 8. Bit-pack rotated rows into d_codes [G, dst_rows, nw]
        const int nw = is_v ? kKvqWordsV : kKvqWordsK;
        const size_t nsm = (size_t)INK_KVQ_FIT_RB * (n + 1) * sizeof(float)
                         + (size_t)INK_KVQ_FIT_RB * nw * sizeof(uint32_t);
        k_kvq_fit_code<<<dim3((n_rows + INK_KVQ_FIT_RB - 1) / INK_KVQ_FIT_RB, B), 256, nsm, stream>>>(
            y_f32, par, d_codes, n, n_rows, nw, sp1, sp2,
            (int64_t)nw, (int64_t)dst_rows * nw);

        return cudaGetLastError() == cudaSuccess;
    }
};

} // namespace strata::ink::kvq
