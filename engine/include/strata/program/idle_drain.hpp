// include/strata/program/idle_drain.hpp - STRATA_IDLE_ADAPT_DRAIN=1 (off by default): the adaptive tier's round that the last
// decode window left in flight is finished while the engine is idle, right after the request, instead of at the start of the
// next one, whose prompt time pays for it.
//
// A reorder and nothing more: the drain is the adapt_tick(true) call the next request makes first (it finishes the round and
// starts none, and counts no window), made earlier on an engine that has nothing else to do.  The tier's tables, the swaps and
// the tokens are the same.
#pragma once

#include <cstdio>
#include <cstdlib>

namespace strata::program {

/// "1" = on; unset, empty or anything else = off.
inline bool idle_drain_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline bool idle_drain_env() {
    static const bool on = [] {
        const bool v = idle_drain_parse(std::getenv("STRATA_IDLE_ADAPT_DRAIN"));
        if (v)
            std::fprintf(stderr, "strata serve: STRATA_IDLE_ADAPT_DRAIN=1: the adaptive tier's round in flight lands while the "
                                 "engine is idle, not at the start of the next request\n");
        return v;
    }();
    return on;
}

/// Whether the serve loop drains at the top of an iteration, before it waits for the next line: the switch is on, a round is in
/// flight, the loop is not decoding a batch or a pipeline (their windows drive the tier themselves), no request runs (`busy`)
/// and no line waits already (then the request's own drain, a moment later, is as early).
inline bool idle_drain_now(bool on, bool round_in_flight, bool batch_or_piped, bool busy, bool line_waiting) {
    return on && round_in_flight && !batch_or_piped && !busy && !line_waiting;
}

}  // namespace strata::program
