// src/prefill/pf_tilesel_test.cpp - the tile choice of STRATA_PF_TILESEL against a plain count of the launches' waves (host only).
#include "strata/prefill/pf_tilesel.hpp"

#include <cstdio>
#include <initializer_list>

int main() {
    using strata::prefill::pf_tile128_cheaper;
    int fails = 0, taken = 0;
    auto check = [&](bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); ++fails; } };
    for (int64_t n : {1024, 1536, 2560, 4096, 6144, 8192, 10240, 12288})
        for (int64_t m = 1; m <= 400; ++m) {
            // waves counted one block at a time
            int64_t w256 = 0, w128 = 0;
            for (int64_t left = m * ((n + 255) / 256); left > 0; left -= 84) ++w256;
            for (int64_t left = m * ((n + 127) / 128); left > 0; left -= 126) ++w128;
            const double big = (double) w256 * 84 * 256, small = (double) w128 * 126 * 128;
            const bool want = small < 0.97 * big, got = pf_tile128_cheaper(m, n);
            check(want == got, "the choice is the model's");
            taken += got;
        }
    check(taken > 0, "some shapes take the small tile");
    check(pf_tile128_cheaper(18, 2560), "2,200 tokens x 2,560 rows (the parity test's shape) take it");
    check(!pf_tile128_cheaper(24, 2560) && !pf_tile128_cheaper(128, 10240), "a well filled launch keeps the large tile");
    std::printf("pf_tilesel_test: %s, %d of 3200 launches take the 128 x 128 tile\n", fails == 0 ? "ok" : "FAILED", taken);
    return fails == 0 ? 0 : 1;
}
