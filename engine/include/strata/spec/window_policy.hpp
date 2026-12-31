#pragma once
// STRATA_WINDOW_POLICY=N[,margin[,cap]] (opt-in, LOSSY like STRATA_VERIFY_ECAP, off by default):
//   kept rows of a window = min(T, ceil(mean accepted drafts of the last N windows) + 1 + margin)   (no history: T)
// Rows 0..kept-1 are verified as they are without it; the draft rows kept..T-1 are the ones the last windows say will mostly
// be rejected, so each of them reads at most `cap` (default 0) CPU experts that the rows before it do not read anyway.  The
// expert rule is STRATA_VERIFY_ECAP's (core/verify_ecap.hpp) with the kept rows counted as committed ones.
// The cap lowers the acceptance it is judged by: a window that keeps few rows also accepts few, so without a margin the rule
// can settle at one kept row.  Pure logic: tests/core/window_policy_test.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

struct WindowPolicyCfg {
    int n = 0;        ///< windows of history; 0 off, -1 a bad value (off)
    int margin = 0;   ///< extra kept rows beyond the predicted acceptance
    int cap = 0;      ///< the cap of each draft row past the kept ones (0..63)
};

/// "N[,margin[,cap]]": N in 1..64, margin 0..16, cap 0..63.  Unset or empty: n 0.  Anything else: n -1.
inline WindowPolicyCfg window_policy_parse(const char* v) {
    WindowPolicyCfg c;
    if (v == nullptr || v[0] == '\0') return c;
    long x[3] = {0, 0, 0};
    const char* p = v;
    int got = 0;
    for (;;) {
        char* end = nullptr;
        x[got] = std::strtol(p, &end, 10);
        if (end == p) { c.n = -1; return c; }
        ++got;
        if (*end == '\0') break;
        if (*end != ',' || got >= 3) { c.n = -1; return c; }
        p = end + 1;
    }
    if (x[0] < 1 || x[0] > 64 || x[1] < 0 || x[1] > 16 || x[2] < 0 || x[2] > 63) { c.n = -1; return c; }
    c.n = (int) x[0];
    c.margin = (int) x[1];
    c.cap = (int) x[2];
    return c;
}

class WindowPolicy {
public:
    static constexpr int kMaxN = 64;
    WindowPolicy() = default;
    explicit WindowPolicy(const WindowPolicyCfg& c) : cfg_(c) {}
    bool on() const { return cfg_.n > 0; }
    const WindowPolicyCfg& cfg() const { return cfg_; }

    /// An outcome: the accepted draft count of a finished window.
    void observe(int accepted) {
        if (cfg_.n <= 0) return;
        hist_[head_] = accepted < 0 ? 0 : accepted;
        head_ = (head_ + 1) % kMaxN;
        if (count_ < kMaxN) ++count_;
    }
    /// Kept rows (the committed row included) for a window of T rows: T while the history is empty.
    int kept_rows(int T) const {
        if (cfg_.n <= 0 || count_ == 0) return T;
        const int m = std::min(cfg_.n, count_);
        double sum = 0;
        for (int i = 1; i <= m; ++i) sum += hist_[(head_ + kMaxN - i) % kMaxN];
        const double pred = sum / m;
        const int k = (int) std::ceil(pred - 1e-9) + 1 + cfg_.margin;
        return std::min(T, std::max(1, k));
    }

private:
    WindowPolicyCfg cfg_;
    int hist_[kMaxN] = {};
    int head_ = 0;
    int count_ = 0;
};

}  // namespace strata::spec
