#pragma once
// STRATA_REFILL_OVERLAP=<W> (opt-in, default off): the expert-cache slots a prompt borrowed come back beside the first decode
// windows instead of before them.  The prompt path's buffers lie in cache slots; once the prompt is read, every one of
// those slots is filled again from RAM, and the first token waits for all of it.  With this the copies go out on the
// adaptive tier's stream, the most used experts first, and join the residency table in STRATA_REFILL_TRANCHES parts
// (default 4): part t is waited for and joins before decode window (t + 1) * W + 1, a fixed window and not "when it has
// landed", so that which experts ran on the CPU does not depend on the copies' timing.  Until its part joins, an expert is
// a miss as it was during the prompt.  STRATA_REFILL_HEAD=<n>: the n most used of the lent experts still come back before
// the first token, for prompts of at least STRATA_REFILL_HEAD_MIN tokens.
// The idea, the order and the parts are from Junjie Li's Strata-rdna3 (github.com/nicejunjie/Strata-rdna3, MIT, commits
// 866c154465, 29ab49484c and 5077ba8861).  Header-only, no GPU (tests/program/late_refill_test.cpp).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::program::late_refill {

struct Config {
    int64_t windows = 0;    ///< STRATA_REFILL_OVERLAP: decode windows between two parts; 0 = off
    int64_t parts = 4;      ///< STRATA_REFILL_TRANCHES
    int64_t head = 0;       ///< STRATA_REFILL_HEAD: experts that come back before the first token
    int64_t head_min = 0;   ///< STRATA_REFILL_HEAD_MIN: only for prompts that read at least this many tokens
    bool on() const { return windows > 0; }
};

/// The values as text (null or empty: the default).
inline Config config(const char* overlap, const char* tranches, const char* head, const char* head_min) {
    auto num = [](const char* v, int64_t d) { return v != nullptr && v[0] != '\0' ? (int64_t) std::atoll(v) : d; };
    Config c;
    c.windows = std::max<int64_t>(0, num(overlap, 0));
    c.parts = std::clamp<int64_t>(num(tranches, 4), 1, 64);
    c.head = std::max<int64_t>(0, num(head, 0));
    c.head_min = std::max<int64_t>(0, num(head_min, 0));
    return c;
}

using Row = std::pair<int32_t, int32_t>;   ///< (layer * n_expert + expert, slot)

/// The most used first; equal (or unknown) usage keeps the order the slots were lent in.
inline void order(std::vector<Row>& rows, const std::vector<float>& usage) {
    std::stable_sort(rows.begin(), rows.end(), [&](const Row& a, const Row& b) {
        const float ua = (size_t) a.first < usage.size() ? usage[(size_t) a.first] : 0.0f;
        const float ub = (size_t) b.first < usage.size() ? usage[(size_t) b.first] : 0.0f;
        return ua > ub;
    });
}

struct Part {
    size_t lo = 0, hi = 0;   ///< rows [lo, hi)
    int64_t due = 0;         ///< joins once this many decode windows have run since the prompt
};

/// `n` rows in `c.parts` equal parts (the last one may be smaller), one every `c.windows` windows.
inline std::vector<Part> parts(size_t n, const Config& c) {
    std::vector<Part> out;
    if (n == 0 || !c.on()) return out;
    const size_t per = (n + (size_t) c.parts - 1) / (size_t) c.parts;
    for (size_t lo = 0; lo < n; lo += per) out.push_back({lo, std::min(n, lo + per), (int64_t) (out.size() + 1) * c.windows});
    return out;
}

}  // namespace strata::program::late_refill
