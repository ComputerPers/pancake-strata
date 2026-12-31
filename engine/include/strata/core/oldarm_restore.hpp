// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/oldarm_restore.hpp - STRATA_OLDARM_RESTORE (off by default): the switches of an older tuned run of this fork
// (the "old arm", v0.2.16) that no present default sets and that the engine still reads, as ONE switch for a discrete RDNA3 card
// (gfx1100 / gfx1101 / gfx1102).  A bundle is a convenience for one run, never a verdict about one of its switches.
//
//   STRATA_OLDARM_RESTORE=1  EXCHANGE_ROTATE, VERIFY_QDEDUP, FUSE_CONVAB: each passed the quality gate alone (T-1190)
//   STRATA_OLDARM_RESTORE=2  level 1 plus GDN_CHUNKED (opt-in on gfx11 because of its KL on long prompts), the CPU's share of the
//                            prompt experts (PREFILL_CPU_SHARE=0.6, _MAX=4096), STAGER_RING=64 and ADAPT_OVERLAP.  LOSSY: other bits
//
// Measured once, level 2, one pair in the fast regime (T-1886): edit +5.8 %, warm edit +5.5 %, long decode +1.8 %; not repeated.
// A switch the user set (to anything, including 0) is never overridden.  Unset, empty or 0: nothing happens.
#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

/// The level in STRATA_OLDARM_RESTORE: 0 (unset, empty, 0 or not a number), 1, or 2 (2 and anything above it).
inline int oldarm_restore_level(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 0;
    const int n = std::atoi(v);
    return n <= 0 ? 0 : (n >= 2 ? 2 : 1);
}

/// The switches of `level` for `gcn_arch`, in the order they are set; empty at level 0 and on every card but a discrete RDNA3.
inline std::vector<std::pair<std::string, std::string>> oldarm_restore_env(const char* gcn_arch, int level) {
    std::vector<std::pair<std::string, std::string>> t;
    if (level <= 0 || gcn_arch == nullptr || !strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    t = {
        {"STRATA_EXCHANGE_ROTATE", "1"},
        {"STRATA_VERIFY_QDEDUP", "1"},
        {"STRATA_FUSE_CONVAB", "1"},
    };
    if (level >= 2) {
        t.push_back({"STRATA_GDN_CHUNKED", "1"});
        t.push_back({"STRATA_PREFILL_CPU_SHARE", "0.6"});
        t.push_back({"STRATA_PREFILL_CPU_SHARE_MAX", "4096"});
        t.push_back({"STRATA_STAGER_RING", "64"});
        t.push_back({"STRATA_ADAPT_OVERLAP", "1"});
    }
    return t;
}

}  // namespace strata::core
