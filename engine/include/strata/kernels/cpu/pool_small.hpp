// include/strata/kernels/cpu/pool_small.hpp - which pool threads compute a small layer call (STRATA_POOL_SMALL_N, opt-in).
//
// With most experts in VRAM many layers have only one or two experts left for the CPU.  Such a call is short, and on a CPU
// with several L3 caches (two CCDs) every batch line and every shared row buffer then travels between them.  With the switch
// on, a call of at most N experts is computed by the threads that share the host thread's L3; the others stay parked.
//
// Pure functions of a description (no OS calls), unit tested in pool_small_test.cpp.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::kernels::cpu {

/// A count from the environment: unset or empty = 0 (off), not a plain number or out of 0..max = -1.
inline int pool_small_parse(const char* v, int max) {
    if (v == nullptr || *v == '\0') return 0;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return *end != '\0' || n < 0 || n > max ? -1 : (int) n;
}

struct SmallCallPlan {
    std::vector<char> in;   ///< per worker: 1 = takes part in a small call; empty = the switch cannot do anything here
    int threads = 0;        ///< threads of a small call, the host counted when it computes
    int sharing = 0;         ///< workers that share the host's L3 (0: not known)
    std::string why;        ///< the reason when `in` is empty
};

/// `l3[j]` = the L3 cache of worker j's core, `host_l3` = the host's (-1: not known).  `want` = STRATA_POOL_SMALL_THREADS (0: every
/// thread on the host's L3).  The workers near the host are taken first, then the others, both in the pool's order.
inline SmallCallPlan plan_small_calls(const std::vector<int>& l3, int host_l3, bool host_works, int want) {
    SmallCallPlan p;
    const int n = (int) l3.size(), host = host_works ? 1 : 0;
    std::vector<int> order;
    if (host_l3 >= 0)
        for (int j = 0; j < n; ++j)
            if (l3[(size_t) j] == host_l3) order.push_back(j);
    p.sharing = (int) order.size();
    for (int j = 0; j < n; ++j)
        if (host_l3 < 0 || l3[(size_t) j] != host_l3) order.push_back(j);
    int take = 0;
    if (want > 0) {
        take = (std::max)(want - host, 1 - host);
    } else if (host_l3 < 0) {
        p.why = "the host's L3 cache is not known: give STRATA_POOL_SMALL_THREADS";
        return p;
    } else if (p.sharing == 0) {
        p.why = "no worker shares the host's L3 cache: give STRATA_POOL_SMALL_THREADS";
        return p;
    } else {
        take = p.sharing;
    }
    if (take >= n) {
        p.why = want > 0 ? "STRATA_POOL_SMALL_THREADS is not below the pool's thread count"
                         : "every worker shares the host's L3 cache: give STRATA_POOL_SMALL_THREADS";
        return p;
    }
    p.in.assign((size_t) n, 0);
    for (int i = 0; i < take; ++i) p.in[(size_t) order[(size_t) i]] = 1;
    p.threads = take + host;
    return p;
}

}  // namespace strata::kernels::cpu
