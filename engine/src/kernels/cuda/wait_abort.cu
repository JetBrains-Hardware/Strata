// src/kernels/cuda/wait_abort.cu - Sticky abort word for bounded cross-block device waits.
//
// Ported/adapted from jesdga95/basalt (MIT License).
#include "strata/kernels/wait_abort.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>

namespace strata::kernels {
namespace {
constexpr int kAbortDevs = 16;
std::mutex g_abort_mu;
unsigned long long* g_abort_shared = nullptr;
std::atomic<unsigned long long*> g_abort_host[kAbortDevs];
std::atomic<unsigned long long*> g_abort_dev[kAbortDevs];
}  // namespace

bool wait_abort_try_init() {
    int dev = 0;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata: wait abort word: %s\n", cudaGetErrorString(e));
        return false;
    }
    if (dev < 0 || dev >= kAbortDevs) {
        std::fprintf(stderr, "strata: wait abort word: device %d out of range\n", dev);
        return false;
    }
    if (g_abort_dev[dev].load(std::memory_order_acquire) != nullptr) return true;

    std::lock_guard<std::mutex> lock(g_abort_mu);
    if (g_abort_dev[dev].load(std::memory_order_relaxed) != nullptr) return true;

    if (g_abort_shared != nullptr) {
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, g_abort_shared, 0) == cudaSuccess) {
            g_abort_host[dev].store(g_abort_shared, std::memory_order_release);
            g_abort_dev[dev].store((unsigned long long*) d, std::memory_order_release);
            return true;
        }
        (void) cudaGetLastError();
    }

    int count = 1;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        (void) cudaGetLastError();
        count = 1;
    }

    if (g_abort_shared == nullptr && count > 1) {
        void* p = nullptr;
        const cudaError_t pe = cudaHostAlloc(&p, 64, cudaHostAllocMapped | cudaHostAllocPortable);
        if (pe == cudaSuccess) {
            *(volatile unsigned long long*) p = 0;
            void* d = nullptr;
            const cudaError_t de = cudaHostGetDevicePointer(&d, p, 0);
            if (de == cudaSuccess) {
                g_abort_shared = (unsigned long long*) p;
                g_abort_host[dev].store(g_abort_shared, std::memory_order_release);
                g_abort_dev[dev].store((unsigned long long*) d, std::memory_order_release);
                return true;
            }
            (void) cudaGetLastError();
            (void) cudaFreeHost(p);
        } else {
            (void) cudaGetLastError();
        }
    }

    void* p = nullptr;
    if (const cudaError_t e = cudaHostAlloc(&p, 64, cudaHostAllocMapped); e != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata: wait abort word: mapped allocation failed on device %d: %s\n", dev,
                     cudaGetErrorString(e));
        return false;
    }
    *(volatile unsigned long long*) p = 0;
    void* d = nullptr;
    if (const cudaError_t e = cudaHostGetDevicePointer(&d, p, 0); e != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(p);
        std::fprintf(stderr, "strata: wait abort word: device alias failed on device %d: %s\n", dev,
                     cudaGetErrorString(e));
        return false;
    }
    g_abort_host[dev].store((unsigned long long*) p, std::memory_order_release);
    g_abort_dev[dev].store((unsigned long long*) d, std::memory_order_release);
    return true;
}

void wait_abort_init() { (void) wait_abort_try_init(); }

unsigned long long* wait_abort_device_word() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kAbortDevs) {
        (void) cudaGetLastError();
        return nullptr;
    }
    unsigned long long* w = g_abort_dev[dev].load(std::memory_order_acquire);
    if (w == nullptr && wait_abort_try_init()) w = g_abort_dev[dev].load(std::memory_order_acquire);
    return w;
}

unsigned long long wait_abort_code() {
    for (int d = 0; d < kAbortDevs; ++d) {
        unsigned long long* const h = g_abort_host[d].load(std::memory_order_acquire);
        if (h == nullptr) continue;
        const unsigned long long v = *(volatile unsigned long long*) h;
        if (v != 0ull) return v;
    }
    return 0ull;
}

std::string wait_abort_text(unsigned long long code) {
    const unsigned who = (unsigned) ((code >> 56) & 0x7fu);
    const unsigned kind = (unsigned) ((code >> 48) & 0xffu);
    const unsigned line = (unsigned) ((code >> 32) & 0xffffu);
    const unsigned block = (unsigned) (code & 0xffffffffu);
    const char* name = who == kWaitMidChain ? "mid_chain" : "unknown";
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s: kind %u, line %u, block %u", name, kind, line, block);
    return buf;
}

void wait_abort_release() {
    for (int d = 0; d < kAbortDevs; ++d) {
        unsigned long long* const h = g_abort_host[d].load(std::memory_order_acquire);
        if (h == nullptr) continue;
        volatile unsigned long long* w = h;
        if (*w == 0ull) *w = (1ull << 63);
    }
}

void wait_abort_clear() {
    for (int d = 0; d < kAbortDevs; ++d) {
        unsigned long long* const h = g_abort_host[d].load(std::memory_order_acquire);
        if (h != nullptr) *(volatile unsigned long long*) h = 0ull;
    }
}

}  // namespace strata::kernels
