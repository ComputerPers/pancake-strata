// strata/prefill/pf_tilesel.hpp - STRATA_PF_TILESEL: when a dense prompt product is better cut into 128 x 128 tiles than into 128 x 256.
//
// The card holds a fixed number of blocks at a time, so a launch costs whole "waves" of blocks and the last one can be mostly empty.
// The model is the one of a 7900 XT: 42 WGPs, two 128 x 256 blocks or three 128 x 128 blocks in each (local memory decides).  The small
// tile reads a third more bytes per product, so it has to be 3 % cheaper in the model to be taken.
#pragma once
#include <cstdint>

namespace strata::prefill {

/// row_tiles: tiles of 128 tokens; n: weight rows
constexpr bool pf_tile128_cheaper(int64_t row_tiles, int64_t n) {
    constexpr int64_t kWgps = 42, kBig = 2 * kWgps, kSmall = 3 * kWgps;
    const int64_t big = row_tiles * ((n + 255) / 256), small = row_tiles * ((n + 127) / 128);
    const int64_t big_cost = (big + kBig - 1) / kBig * kBig * 256, small_cost = (small + kSmall - 1) / kSmall * kSmall * 128;
    return 100 * small_cost < 97 * big_cost;
}

}  // namespace strata::prefill
