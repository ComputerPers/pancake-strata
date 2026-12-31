// include/strata/core/capture_beat.hpp - STRATA_CAPTURE_BEAT=1 (off by default): a verify window graph that was captured,
// uploaded and synchronized without an error counts as progress for the request watchdog (progress.hpp).
//
// The first request of an engine captures one graph per window size, one after another, and none of them beats: on a slow card or
// under a profiler the captures together can take longer than STRATA_WATCHDOG_S, and the watchdog ends an engine that was
// working.  A beat after each finished graph makes the limit one per graph.  A graph whose upload or wait failed gives no beat,
// so a driver that stopped answering is still found.  Rule from 0FL01/Strata d3a7502d (MIT).
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::core {

/// "1" = on; unset, empty or anything else = off.
inline bool capture_beat_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline bool capture_beat_on() {
    static const bool on = [] {
        const bool v = capture_beat_parse(std::getenv("STRATA_CAPTURE_BEAT"));
        if (v)
            std::fprintf(stderr, "strata verify: STRATA_CAPTURE_BEAT=1: every captured window graph counts as progress for the "
                                 "request watchdog\n");
        return v;
    }();
    return on;
}

/// Whether the capture that just ended beats.
inline bool capture_beats(bool on, bool upload_ok, bool sync_ok) { return on && upload_ok && sync_ok; }

}  // namespace strata::core
