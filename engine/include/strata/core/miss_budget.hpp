#pragma once
// STRATA_MISS_BUDGET=<weight share b> (opt-in, 0 < b < 1, LOSSY, off by default).  Per token, the missed experts (outside the
// GPU cache: the CPU would compute them or the GPU read them over PCIe) are skipped from the lightest router weight up, as long
// as the weight the token loses stays within b of its weight sum.  So a token loses at most b of its expert weight whatever
// its weights look like, where a fixed weight floor skips nothing on a flat token and a lot on a peaked one, and where
// STRATA_ROUTE_TAIL_SKIP goes by rank alone.  What the tail skip or STRATA_VERIFY_ECAP already dropped counts as lost.
// The skip is the pool's tail skip (kind -2: neither copied nor computed, a zero row, no renormalisation).  An expert is
// skipped only when EVERY token of the window that routes it skips it (one skip zeroes all its rows).
// Optional: with STRATA_TIER_MISS_FILE and STRATA_TIER_MISS_BUDGET (program/tier_miss_budget.hpp) only the experts that table
// marks as the least important are candidates.
// Pure logic; the verifier publishes the routing weights with the ids and the expert pool applies the rule
// (tests/core/miss_budget_test.cpp).
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// STRATA_MISS_BUDGET's value: the share in (0, 1); 0 unset, empty or out of range (off).
inline float miss_budget_parse(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0f;
    char* end = nullptr;
    const double b = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(b > 0.0) || !(b < 1.0) || !std::isfinite(b)) return 0.0f;
    return (float) b;
}

/// One token: w[0..k) the router weights in routing order, cand[j] true when entry j is a missed expert that may be skipped.
/// Sets skip[j] for the entries to skip and returns how many.  Candidates are taken lightest first (ties: the later routing
/// rank first, the weaker choice), while the lost weight stays <= b * (sum of all k weights); lost[j] (may be null) marks the
/// entries another rule dropped already, which count as lost from the start.  A candidate that
/// would pass the budget ends the walk (the budget is a prefix of the sorted candidates, not a knapsack).  A NaN weight,
/// a negative weight or an empty token skips nothing.
inline int miss_budget_token(const float* w, const bool* cand, int k, float b, bool* skip, const bool* lost = nullptr) {
    for (int j = 0; j < k; ++j) skip[j] = false;
    if (!(b > 0.0f) || k <= 0) return 0;
    double sum = 0.0;
    for (int j = 0; j < k; ++j) {
        if (!(w[j] >= 0.0f)) return 0;   // NaN or negative
        sum += (double) w[j];
    }
    if (!(sum > 0.0)) return 0;
    const double lim = (double) b * sum * (1.0 + 1e-6);
    double acc = 0.0;
    if (lost != nullptr)
        for (int j = 0; j < k; ++j)
            if (lost[j]) acc += (double) w[j];
    int n = 0;
    bool used[64] = {};   // k <= 64 (a router names at most a few dozen experts); more: skip nothing
    if (k > 64) return 0;
    for (;;) {
        int best = -1;
        for (int j = 0; j < k; ++j) {
            if (!cand[j] || used[j]) continue;
            if (best < 0 || w[j] < w[best] || (w[j] == w[best] && j > best)) best = j;
        }
        if (best < 0) break;
        if (acc + (double) w[best] > lim) break;
        acc += (double) w[best];
        skip[best] = true;
        used[best] = true;
        ++n;
    }
    return n;
}

/// One pool call: n_tok tokens of k entries (entry t * k + j).  first_of[i]: the first entry that names entry i's expert.
/// cand[i] / lost[i]: as above, every entry of one expert has the same value.  keep: n_tok * k entries of scratch.  Sets
/// drop[i] for every entry of the experts that all their tokens skip and returns how many experts those are.
inline int64_t miss_budget_window(const float* w, const int64_t* first_of, const bool* cand, const bool* lost, int64_t n_tok,
                                  int64_t k, float b, bool* keep, bool* drop) {
    const int64_t n = n_tok * k;
    for (int64_t i = 0; i < n; ++i) keep[i] = drop[i] = false;
    if (!(b > 0.0f) || k <= 0 || k > 64) return 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        bool sk[64];
        (void) miss_budget_token(w + t * k, cand + t * k, (int) k, b, sk, lost + t * k);
        for (int64_t j = 0; j < k; ++j)
            if (!sk[j]) keep[first_of[t * k + j]] = true;
    }
    int64_t experts = 0;
    for (int64_t i = 0; i < n; ++i) {
        drop[i] = cand[i] && !keep[first_of[i]];
        experts += drop[i] && first_of[i] == i;
    }
    return experts;
}

}  // namespace strata::core
