// include/strata/program/loan_return.hpp - async prefill expert-loan return state (ported from basalt MIT).
//
// After a batched prompt read finishes, lent expert-cache slots can be refilled asynchronously on a
// background stream across the first few decode windows instead of stalling TTFT with a synchronous refill.
// While a slot is still in flight, its residency entry stays kNotResident so decode routes misses to the CPU
// pool; completed batches of kLoanReturnBatch slots are published incrementally before each decode window.
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace strata::program {

/// A borrowed residency entry: (layer * n_expert + expert, cache slot).
using LentEntry = std::pair<int32_t, int32_t>;

/// Publish returns in batches rather than uploading residency after every expert.
inline constexpr size_t kLoanReturnBatch = 64;

inline size_t loan_return_batch_end(size_t first, size_t count) {
    return first + std::min(kLoanReturnBatch, count - first);
}

/// Order lent entries hottest-first: recent adaptive usage descending, then profile rank ascending, then id.
inline void order_loan_return(std::vector<LentEntry>& entries, const std::vector<float>& usage,
                              const std::vector<int32_t>& profile_rank) {
    std::sort(entries.begin(), entries.end(), [&](const LentEntry& a, const LentEntry& b) {
        const size_t ai = (size_t) a.first, bi = (size_t) b.first;
        const float au = ai < usage.size() ? usage[ai] : 0.0f;
        const float bu = bi < usage.size() ? usage[bi] : 0.0f;
        if (au != bu) return au > bu;
        const int32_t ar = ai < profile_rank.size() ? profile_rank[ai] : INT_MAX;
        const int32_t br = bi < profile_rank.size() ? profile_rank[bi] : INT_MAX;
        if (ar != br) return ar < br;
        return a.second != b.second ? a.second < b.second : a.first < b.first;
    });
}

/// Apply only the newly landed prefix [published, landed) into the host residency table.
inline void publish_loan_return(const std::vector<LentEntry>& entries, size_t published, size_t landed,
                                std::vector<int32_t>& residency) {
    for (size_t i = published; i < landed; ++i) {
        const auto& [expert, slot] = entries[i];
        residency[(size_t) expert] = slot;
    }
}

enum class LoanEvent { Pending, Landed, Failed };

struct LoanReturnState {
    std::vector<LentEntry> entries;
    std::vector<uint8_t> protected_experts;
    size_t landed = 0;
    size_t published = 0;

    bool active() const { return !entries.empty(); }
    bool reserves(size_t expert) const { return expert < protected_experts.size() && protected_experts[expert] != 0; }

    void begin(std::vector<LentEntry> lent, size_t n_experts) {
        entries = std::move(lent);
        protected_experts.assign(n_experts, 0);
        for (const LentEntry& entry : entries) {
            if (entry.first >= 0 && (size_t) entry.first < n_experts) protected_experts[(size_t) entry.first] = 1;
        }
        landed = 0;
        published = 0;
    }

    void clear() {
        entries.clear();
        protected_experts.clear();
        landed = 0;
        published = 0;
    }

    // Events owns the fences. It joins before reuse on errors and reports only the completed prefix.
    // Upload receives (begin_idx, end_idx) of the newly published slice in `entries`.
    template <class Events, class Upload>
    std::optional<size_t> finish(bool wait, Events& events, std::vector<int32_t>& residency, Upload upload) {
        if (!active()) return std::nullopt;
        auto advance = [&](bool join) {
            if (join || events.failed()) events.join();
            while (landed < entries.size()) {
                const LoanEvent status = events.query(landed / kLoanReturnBatch);
                if (status == LoanEvent::Failed) events.join();
                if (status != LoanEvent::Landed) break;
                landed = loan_return_batch_end(landed, entries.size());
            }
        };
        auto publish = [&] {
            publish_loan_return(entries, published, landed, residency);
            if (!upload(published, landed)) return false;
            published = landed;
            return true;
        };
        advance(wait);
        if (landed != published && !publish()) {
            if (!events.failed()) advance(true);
            (void) publish();
        }
        if (landed != entries.size() && !events.failed()) return std::nullopt;
        const size_t restored = landed;
        clear();
        return restored;
    }
};

}  // namespace strata::program
