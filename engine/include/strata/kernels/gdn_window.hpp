// include/strata/kernels/gdn_window.hpp - Single-launch fused GDN recurrence + gated RMSNorm + q8_1 (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
//
//   dec_gdn_rec        conv1d + SiLU + q/k L2 norm, alpha/beta gates, delta-rule recurrence over the window from
//                      the untouched state, gated RMS norm, and q8_1 quantization of the output (1 cluster launch).
//   dec_gdn_rec_split  conv + gates + recurrence without reading z (writes pre-norm o); pairs with dec_gdn_rec_norm.
//   dec_gdn_rec_norm   gated RMS norm + q8_1 over dec_gdn_rec_split's output.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDecMaxT = 16;

/// Output gate activation in closing gated RMSNorm: y = rms_norm(o) * gamma * act(z).
enum class GdnGate : int32_t { Sigmoid = 0, Silu = 1 };

struct DecRecArgs {
    const float* state = nullptr;      // [S rows][h_v][S cols] fp32, followed by conv history [C][3]
    const float* qkv = nullptr;        // raw projections, token t at qkv + t * C
    const float* conv_w = nullptr;     // [C][4]
    const float* x = nullptr;          // block input (fp32), token t at x + t * n_embd
    const uint16_t* w_alpha = nullptr; // bf16 [h_v][n_embd]
    const uint16_t* w_beta = nullptr;  // bf16 [h_v][n_embd]
    const float* dt = nullptr;         // [h_v]
    const float* ssm_a = nullptr;      // [h_v]
    const float* z = nullptr;          // token t at z + t * h_v * S
    const float* gamma = nullptr;      // [S]
    float* h = nullptr;                // conv output (q/k L2-normalized), token t at h + t * C
    float* gate = nullptr;             // token t at gate + t * h_v
    float* beta = nullptr;             // token t at beta + t * h_v
    float* y = nullptr;                // optional fp32 output, token t at y + t * h_v * S
    uint16_t* y16 = nullptr;           // optional bf16 output
    float* o = nullptr;                // dec_gdn_rec_split raw pre-norm output
    void* yq = nullptr;                // q8_1 output, token t at block t * (h_v * S / 32)
    int C = 0, n_embd = 0, h_k = 0, h_v = 0;
    float eps = 0.0f;
    int k0 = 0, nk = 0;
    float* qkv_out = nullptr;
    float* state_out = nullptr;
    bool single_in_place = false;
    bool early_trigger = true;
    GdnGate gate_act = GdnGate::Sigmoid;
    const int32_t* tree_parent = nullptr;
};

/// True if dec_gdn_rec is supported on the current device (sm_90+ with clusters) and block width n_embd.
bool dec_gdn_rec_supported(int n_embd);
/// Runtime switch STRATA_GDN_FUSED_REC (default 1 on sm_90+, 0 disables).
bool dec_gdn_rec_enabled();

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream);
void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream);
void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream);

}  // namespace strata::kernels
