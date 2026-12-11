// include/strata/kernels/mid_chain.hpp - Persistent cooperative GDN middle kernel (sm_90+).
//
// Ported/adapted from jesdga95/basalt (MIT License).
//
// Fuses the entire GDN middle (attn_qkv + attn_gate(z) + alpha/beta + conv1d + L2 norm + GDN recurrence
// + gated RMSNorm + q8_1 + ssm_out) into ONE persistent cooperative kernel launch with TMA 2D state loads,
// cp.async.bulk weight staging, mma.m16n8k32 INT8 Tensor Cores, and PDL hand-off.
//
// Populates rec.qkv, rec.z, rec.h, rec.gate, rec.beta, rec.yq, and bo so speculative rollback/commit
// is exact for all window widths T = 1..8. For T = 1 with in_place = true, updates state and conv
// history in-place (matching Strata's self_commit path).
#pragma once

#include "strata/kernels/gdn_window.hpp"

namespace strata::kernels {

constexpr int kMidChainMaxT = 8;

struct MidChainArgs {
    int T = 0;                       // window rows, 1..kMidChainMaxT
    const void* xq = nullptr;        // input q8_1 rows: row t at xq + t * (n_embd / 32) * 36
    const void* wq = nullptr;        // attn_qkv.weight (native GGUF blocks, 16-byte aligned)
    const void* wz = nullptr;        // attn_gate.weight (native GGUF blocks, 16-byte aligned)
    const void* wo = nullptr;        // ssm_out.weight (native GGUF blocks, 16-byte aligned)
    int type_q = 0, type_z = 0, type_o = 0;
    DecRecArgs rec;                  // rec.qkv / rec.z are outputs; rec.yq may alias xq
    float* bo = nullptr;             // ssm_out output, row t at bo + t * n_embd
    int ord = 0;                     // launch ordinal within the graph (0 zeroes hand-off counters)
    int ctas = 0;                    // 0: one CTA per SM (up to 170)
    bool out = true;                 // include ssm_out inside the chain
    bool in_place = false;           // T == 1 self_commit: update state and conv history in-place
    bool rec_flags = false;          // per-tile qkv readiness flags instead of grid-wide pair barrier
};

/// Runtime switch STRATA_GDN_MID_CHAIN (default 1 on sm_90+, 0 disables).
bool mid_chain_enabled() noexcept;
/// Runtime switch STRATA_GDN_MID_REC_FLAGS (default 0; 1 enables per-tile qkv readiness flags).
bool mid_chain_rec_flags_enabled() noexcept;

/// Allocate persistent hand-off scratch on the current device (call outside stream capture, once per device).
void mid_chain_init();
/// True if current device and arguments are supported by mid_chain.
bool mid_chain_supported(const MidChainArgs& a);
/// True if mid_chain's fused output projection matches dense_tc's layout for this weight.
bool mid_chain_out_exact(int type_o, const void* wo, int n_in, int n_out);
/// Enqueue the persistent GDN middle chain on stream.
void mid_chain(const MidChainArgs& a, void* stream);

}  // namespace strata::kernels
