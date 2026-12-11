// include/strata/kernels/dense_tc.hpp - Persistent cp.async.bulk + PDL INT8 Tensor Core dense GEMM (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
//
// Evaluates y = W x on mma.sync.aligned.m16n8k32 / m16n8k16 (sm_90+) for ncols = 1..8 q8_1 columns
// across GGUF dense formats: Q8_0 (8), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ3_S (21),
// IQ4_XS (23), Q2_0 (42). Weights remain unmodified row-major GGUF blocks.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

enum class DenseTcLayout { none, one, tile, split2, split1 };

/// Runtime switch STRATA_DENSE_TC (default 1 on sm_90+, 0 disables).
bool dense_tc_enabled() noexcept;

bool dense_tc_supported(int ggml_type, int n_in) noexcept;
bool dense_tc_supported(int ggml_type, int n_in, int n_out, const void* weights) noexcept;
bool dense_tc_type_on(int ggml_type) noexcept;
DenseTcLayout dense_tc_layout(int ggml_type, int n_in, int n_out, const void* weights) noexcept;

void dense_tc(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* stream);

bool dense_tc_pair_supported(int type0, int type1, int n_in) noexcept;
void dense_tc_pair(int type0, const void* w0, float* y0, int n_out0, int type1, const void* w1, float* y1, int n_out1,
                   const void* x_q8_1, int n_in, int ncols, void* stream);

}  // namespace strata::kernels
