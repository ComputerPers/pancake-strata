#pragma once
// STRATA_COPY_PROMPT_COUNT=N (opt-in, 0 / unset: off; 64 to 512): counts what reading long copies through the PROMPT path would find.  It changes
// nothing: no window, no draft, no token.
//
// The idea: decode checks a copy 16 tokens at a time.  When the lookup holds a long match and N more tokens follow it, those N tokens could be read as
// one prompt chunk, the model's own choice taken at every position, the prefix that agrees kept, and on a break the recurrent state restored and the kept
// part read again.  A chunk that holds whole is cheap, one that breaks costs two reads.  So the answer rests on how often they hold, which this counts.
//
// A trial starts when the last `streak` tokens all came from lookup windows accepted whole; the caller then asks the drafter for N tokens and hands them
// to start().  The tokens that decode commits next are compared with them.  With c(n) the time of an n-token prompt chunk in a running conversation:
//   time saved = full_ms + broken_ms - (full + broken) * c(N) - broken * c(broken_tokens / broken)
// A real chunk needs a chosen token for every row and a restore as well; both belong in c().  Header-only, no GPU call.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::spec {

class CopyPromptProbe {
public:
    static constexpr int kMin = 64, kMax = 512;
    static constexpr int kStreak = 64;   ///< tokens copied without a miss before a trial
    static constexpr int kMatch = 24;    ///< the lookup's match length a trial needs

    /// N of the switch: 0 for null, empty, not a number or below 1; else clamped to [kMin, kMax].
    static int parse(const char* v) {
        if (v == nullptr || v[0] == '\0') return 0;
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end == v || *end != '\0' || n < 1) return 0;
        return (int) std::clamp<long>(n, kMin, kMax);
    }

    explicit CopyPromptProbe(int n = 0) : n_(n) {}
    bool on() const { return n_ > 0; }
    int size() const { return n_; }
    /// True when a trial may start: none is running and the copy has gone on long enough.
    bool ready() const { return on() && want_.empty() && streak_ >= kStreak; }

    /// `k` proposed tokens with a match of `match`, at `now_ms`.  Fewer than N tokens or a short match start nothing.
    bool start(const int32_t* tok, int k, int match, double now_ms) {
        if (!ready() || k < n_ || match < kMatch) return false;
        want_.assign(tok, tok + n_);
        at_ = 0;
        t0_ = now_ms;
        return true;
    }

    /// The tokens a decode window committed; `whole_copy`: a lookup window whose drafts were all accepted.
    void commit(const int32_t* tok, int count, bool whole_copy, double now_ms) {
        if (!on() || count <= 0) return;
        streak_ = whole_copy ? streak_ + count : 0;
        if (want_.empty()) return;
        for (int i = 0; i < count && at_ < want_.size(); ++i) {
            if (tok[i] != want_[at_]) {
                ++broken;
                broken_tokens += (int64_t) at_;
                broken_ms += now_ms - t0_;
                want_.clear();
                return;
            }
            ++at_;
        }
        if (at_ == want_.size()) {
            ++full;
            full_ms += now_ms - t0_;
            want_.clear();
        }
    }

    /// The reply is over: a running trial has no result.
    void finish() {
        if (!want_.empty()) ++cut;
        want_.clear();
        streak_ = 0;
    }

    int64_t full = 0, broken = 0, cut = 0;   ///< trials that held whole, that broke, that the reply's end cut off
    int64_t broken_tokens = 0;               ///< tokens that held before the break, summed
    double full_ms = 0, broken_ms = 0;       ///< the decode time of those stretches

private:
    int n_ = 0;
    int64_t streak_ = 0;
    size_t at_ = 0;
    double t0_ = 0;
    std::vector<int32_t> want_;
};

}  // namespace strata::spec
