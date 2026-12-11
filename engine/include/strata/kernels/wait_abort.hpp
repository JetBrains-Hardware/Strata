// include/strata/kernels/wait_abort.hpp - Sticky abort word for bounded cross-block device waits.
//
// Ported/adapted from jesdga95/basalt (MIT License).
//
// A wait that passes its bound (a hand-off that never comes) writes the sticky word and falls through instead of
// trapping, and every bounded wait that has waited kWaitPollNs falls through once the word is set, so the launch
// and the graph after it end cleanly without hanging the GPU context.
#pragma once

#include <string>

namespace strata::kernels {

constexpr unsigned kWaitMidChain = 1;
constexpr unsigned long long kWaitPollNs = 1000000ull;

bool wait_abort_try_init();
void wait_abort_init();
unsigned long long* wait_abort_device_word();
unsigned long long wait_abort_code();
std::string wait_abort_text(unsigned long long code);
void wait_abort_release();
void wait_abort_clear();

}  // namespace strata::kernels

#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace strata::kernels {

__device__ __forceinline__ unsigned long long wait_abort_code_of(unsigned who, unsigned kind, unsigned line,
                                                                 unsigned block) {
    return (1ull << 63) | ((unsigned long long) (who & 0x7fu) << 56) | ((unsigned long long) (kind & 0xffu) << 48) |
           ((unsigned long long) (line & 0xffffu) << 32) | (unsigned long long) block;
}

static __device__ __noinline__ bool wait_give_up(unsigned long long* word, unsigned long long elapsed,
                                                 unsigned long long bound, unsigned long long code) {
    if (word == nullptr) return elapsed > bound;
    volatile unsigned long long* w = word;
    if (*w != 0) return true;
    if (elapsed <= bound) return false;
    *w = code;
    __threadfence_system();
    return true;
}

}  // namespace strata::kernels
#endif
