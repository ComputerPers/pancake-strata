// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/rdna_unr_pick_test.cpp - STRATA_RDNA_UNR: the table of unroll counts (host only).
#include "strata/kernels/rdna_unr.hpp"

#include <cstdio>
#include <initializer_list>

namespace k = strata::kernels;

int main() {
    int bad = 0;
    const auto want = [&](int got, int expected, const char* what, int fmt, int nc) {
        if (got == expected) return;
        ++bad;
        std::printf("FAIL %s: format %d, %d columns: %d, expected %d\n", what, fmt, nc, got, expected);
    };
    for (int fmt : {12, 13, 14, 21, 23})
        for (int nc = 1; nc <= 8; ++nc) {
            // off = the counts the kernels had before the switch
            const int before = fmt == 21 ? 2 : (nc <= 2 ? 5 : nc <= 4 ? 3 : 2);
            for (int mode : {0, -1, 3, 8}) want(k::rdna_unr_pick(fmt, nc, 2048, mode), before, "off", fmt, nc);
            want(k::rdna_unr_pick(fmt, nc, 2048, 2), 2, "mode 2", fmt, nc);
            want(k::rdna_unr_pick(fmt, nc, 512, 1), 2, "short rows", fmt, nc);
            // the launch code builds the default, the tuned count and 2: the switch must not ask for another one
            const int tuned = k::rdna_unr_pick(fmt, nc, 2048, 1);
            if (tuned != 2 && tuned != 4) want(tuned, 4, "tuned", fmt, nc);
            if (nc >= 5) want(tuned, 2, "wide windows stay at 2", fmt, nc);   // 4 and 8 lost up to 55% there
        }
    want(k::rdna_unr_pick(14, 4, 2048, 1), 4, "Q6_K", 14, 4);
    want(k::rdna_unr_pick(13, 4, 2048, 1), 2, "Q5_K", 13, 4);
    want(k::rdna_unr_pick(23, 2, 2048, 1), 4, "IQ4_XS", 23, 2);
    want(k::rdna_unr_pick(21, 1, 2048, 1), 4, "IQ3_S", 21, 1);
    std::printf("rdna_unr_pick_test: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
