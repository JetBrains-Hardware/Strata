// src/kernels/cuda/mid_chain_bound.cuh - Device-side wait bound for persistent mid_chain kernel.
//
// Ported/adapted from jesdga95/basalt (MIT License).
#pragma once

#include "strata/kernels/wait_abort.hpp"

#ifndef MKB_NS
#define MKB_NS 2000000000ull
#endif

static __device__ unsigned long long* mid_mkb_word;

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned long long mid_mkb_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ bool mid_mkb_give_up(unsigned long long t0, int kind, int line) {
    return strata::kernels::wait_give_up(
        mid_mkb_word, mid_mkb_now() - t0, (unsigned long long) MKB_NS,
        strata::kernels::wait_abort_code_of(strata::kernels::kWaitMidChain, (unsigned) kind, (unsigned) line,
                                            blockIdx.x));
}

__device__ __forceinline__ bool mid_mkb_try(unsigned bar, unsigned ph) {
    unsigned d;
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(d) : "r"(bar), "r"(ph) : "memory");
    return d != 0;
}

__device__ __forceinline__ void mid_mkb_mwait(unsigned bar, unsigned ph, int line) {
    if (mid_mkb_try(bar, ph)) return;
    const unsigned long long t0 = mid_mkb_now();
    while (!mid_mkb_try(bar, ph))
        if (mid_mkb_now() - t0 > strata::kernels::kWaitPollNs && mid_mkb_give_up(t0, 1, line)) return;
}
#endif
