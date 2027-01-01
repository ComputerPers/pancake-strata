// include/strata/core/nan_streak.hpp - STRATA_NAN_RESTART=<n> (off by default): after n requests in a row whose logits became
// non-finite (#879) the engine ends, and the server starts a clean process.
//
// After such a request the live session, the checkpoints and the parked conversations are dropped, and the next one reads its
// prompt from token 0.  Where the requests after it fail as well, what is poisoned is not a conversation's state, and a new
// process is the only reset that is left.  The engine ends as it does after a fatal GPU error (exit_gpu_fatal in generate.cpp),
// so the server's rules for that apply: it is started again for the next request, and not without end.  A request that ends with
// finite logits ends the streak; nothing changes for it.
#pragma once

#include <cstdlib>

namespace strata::core {

class NanStreak {
public:
    /// STRATA_NAN_RESTART's text: a whole number from 1 to 1000; anything else is off (0).
    static int parse(const char* v) noexcept {
        if (v == nullptr || *v == '\0') return 0;
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        return end != v && *end == '\0' && n >= 1 && n <= 1000 ? (int) n : 0;
    }

    explicit NanStreak(int limit) noexcept : limit_(limit > 0 ? limit : 0) {}

    bool on() const noexcept { return limit_ > 0; }
    int limit() const noexcept { return limit_; }
    int streak() const noexcept { return streak_; }

    /// A request ended on non-finite logits (called once for each).  True: the engine has to end now.
    bool hit() noexcept {
        if (streak_ < 1000) ++streak_;
        return on() && streak_ >= limit_;
    }
    /// A request ended with finite logits.
    void clean() noexcept { streak_ = 0; }

private:
    int limit_ = 0;
    int streak_ = 0;
};

}  // namespace strata::core
