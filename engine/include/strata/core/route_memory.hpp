#pragma once
// STRATA_ROUTE_MEM=N (opt-in, needs STRATA_FS_RING): the experts every token of the context was routed to, kept by position.
//
// When a window copies text (prompt lookup), its source is a place in this same context: the token there was read or generated before and its
// routes are known.  They are the forecast for the copy's rows, for every layer, before the window starts and without a GPU call.  The Foresight
// ring (foresight_swap.hpp) then has two witnesses for the next layer, its own router look-ahead and this memory, and its gate learns separately
// how often each of them, and both together, are right.
//
// The table is one int32 per layer, position and pick, in mapped host memory: the prompt path writes a chunk's ids there from the GPU, the pool
// writes the rows of each verify window.  Rows of rejected drafts need no clean-up: the next window writes the same positions again, and a source
// always lies before the window.  A position that another conversation wrote is a poor forecast, not an error: the gate sees it miss.
// Only placement follows from it, never what is computed.  Host-only code; the memory is the caller's.
#include <algorithm>
#include <cstdint>

namespace strata::core {

struct RouteMemory {
    int32_t* host = nullptr;         ///< [layers][rows][k], -1 = not known
    int32_t* dev = nullptr;          ///< its device alias
    int64_t layers = 0, rows = 0, k = 0;

    static constexpr int kMaxRows = 16;   ///< the widest decode window

    size_t values() const { return (size_t) (layers * rows * k); }
    void bind(int32_t* h, int32_t* d, int64_t n_layers, int64_t n_rows, int64_t picks) {
        host = h; dev = d; layers = n_layers; rows = n_rows; k = picks;
        std::fill(host, host + values(), -1);
    }
    int64_t at(int64_t layer, int64_t pos) const { return (layer * rows + pos) * k; }

    /// The window at `window_pos` copies the text from `first` on (the position whose token is the window's row 0); -1: it copies nothing.
    void set_source(int64_t window_pos, int64_t first) { src_window_ = window_pos; src_first_ = first; }

    /// `n` tokens from `pos` on were routed to `ids` ([n][k]) in `layer`.
    void record(int64_t layer, int64_t pos, int64_t n, const int32_t* ids, int64_t picks) {
        if (host == nullptr || picks != k || layer < 0 || layer >= layers || pos < 0 || pos >= rows || n <= 0) return;
        n = std::min(n, rows - pos);
        std::copy(ids, ids + n * k, host + at(layer, pos));
    }

    /// The forecast for the `n` rows of the window at `window_pos` in `layer`: [n][k] into `out`, -1 where nothing is known.  Returns the number
    /// of rows with a forecast.
    int forecast(int64_t layer, int64_t window_pos, int64_t n, int32_t* out) const {
        if (host == nullptr || layer < 0 || layer >= layers || src_first_ < 0 || src_window_ != window_pos) return 0;
        int known = 0;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t q = src_first_ + t;
            const bool ok = q < rows && q < window_pos && host[at(layer, q)] >= 0;   // (a source that runs into the window itself has no routes yet)
            if (ok) std::copy(host + at(layer, q), host + at(layer, q) + k, out + t * k);
            else std::fill(out + t * k, out + (t + 1) * k, -1);
            known += ok ? 1 : 0;
        }
        return known;
    }

private:
    int64_t src_window_ = -1, src_first_ = -1;   // written by the serve loop before the window is launched, read by the pool while it runs
};

}  // namespace strata::core
