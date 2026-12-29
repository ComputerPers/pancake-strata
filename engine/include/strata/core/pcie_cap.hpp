// include/strata/core/pcie_cap.hpp - how many missed experts of one layer may cross PCIe in a verify window.
//
// The GPU's share of a layer's missed experts goes through a staging buffer in VRAM with 16 slots, 8 for each half of a split window.
// Misses past that go to the CPU, whatever --pcie-frac says.
//   STRATA_PCIE_STAGING=N     slots per layer (2 to 64, even; unset: 16).  Each slot takes one expert blob of VRAM.
//   STRATA_PCIE_CAP_STATS=1   counts, per layer, how many misses there were and how often the cap was what sent one to the CPU.
// Header-only and free of GPU calls (pcie_cap_test).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

/// The slots for STRATA_PCIE_STAGING=`want` (0: unset, `def`).  64 is the size of the dispatch's own lists.
inline int64_t pcie_staging_slots(int want, int64_t def) {
    return want <= 0 ? def : std::clamp<int64_t>(want, 2, 64) & ~1ll;   // even: a split window gives each half the same number
}
inline int64_t pcie_staging_env(int64_t def) {
    const char* v = std::getenv("STRATA_PCIE_STAGING");
    return pcie_staging_slots(v != nullptr ? std::atoi(v) : 0, def);
}

/// STRATA_PCIE_CAP_STATS: one entry per layer, filled by expert_pool_dispatch_multi.
struct PcieCapStats {
    struct Layer {
        int64_t calls = 0;       ///< windows, or halves of a split window
        int64_t misses = 0;      ///< distinct experts that were not in VRAM
        int64_t max_misses = 0;
        int64_t over8 = 0, over16 = 0;   ///< calls with more than 8 / 16 misses
        int64_t sent = 0;        ///< read by the GPU over PCIe
        int64_t over_cap = 0;    ///< chosen for PCIe, but every slot was taken: the CPU computed them
        int64_t capped = 0;      ///< calls with at least one of those
        int64_t unpinned = 0;    ///< not page-locked, so the GPU cannot read them: the CPU computed them
    };
    std::vector<Layer> layers;
    int64_t cap_lo = 0, cap_hi = 0;   ///< the smallest and largest number of slots a call had

    void add(int64_t layer, int64_t misses, int64_t sent, int64_t over_cap, int64_t unpinned, int64_t cap) {
        if (layer < 0 || layer >= (int64_t) layers.size()) return;
        Layer& s = layers[(size_t) layer];
        ++s.calls;
        s.misses += misses;
        s.max_misses = std::max(s.max_misses, misses);
        s.over8 += misses > 8;
        s.over16 += misses > 16;
        s.sent += sent;
        s.over_cap += over_cap;
        s.capped += over_cap > 0;
        s.unpinned += unpinned;
        cap_lo = cap_lo == 0 ? cap : std::min(cap_lo, cap);
        cap_hi = std::max(cap_hi, cap);
    }

    Layer total() const {
        Layer t;
        for (const Layer& s : layers) {
            t.calls += s.calls; t.misses += s.misses; t.max_misses = std::max(t.max_misses, s.max_misses);
            t.over8 += s.over8; t.over16 += s.over16; t.sent += s.sent;
            t.over_cap += s.over_cap; t.capped += s.capped; t.unpinned += s.unpinned;
        }
        return t;
    }

    /// Two lines: the totals, then every layer as layer:average misses/largest/sent/over the cap/not pinned.  Empty without a call.
    std::string report() const {
        const Layer t = total();
        if (t.calls == 0) return {};
        char b[512];
        const double n = (double) t.calls;
        std::snprintf(b, sizeof b, "strata pcie cap: %lld layer-windows, %lld slots", (long long) t.calls, (long long) cap_hi);
        std::string s = b;
        if (cap_lo != cap_hi) {
            std::snprintf(b, sizeof b, " (%lld for a half window)", (long long) cap_lo);
            s += b;
        }
        std::snprintf(b, sizeof b, "; misses %.2f on average, %lld at most, more than 8 in %.2f%%, more than 16 in %.2f%%; read over PCIe %lld, "
                      "left to the CPU by the cap %lld (in %.2f%% of the layer-windows), left to the CPU because not pinned %lld\n",
                      (double) t.misses / n, (long long) t.max_misses, 100.0 * (double) t.over8 / n, 100.0 * (double) t.over16 / n,
                      (long long) t.sent, (long long) t.over_cap, 100.0 * (double) t.capped / n, (long long) t.unpinned);
        s += b;
        s += "strata pcie cap, layer:misses/most/over PCIe/over the cap/not pinned";
        for (size_t l = 0; l < layers.size(); ++l) {
            const Layer& q = layers[l];
            if (q.calls == 0) continue;
            std::snprintf(b, sizeof b, " %zu:%.1f/%lld/%lld/%lld/%lld", l, (double) q.misses / (double) q.calls, (long long) q.max_misses,
                          (long long) q.sent, (long long) q.over_cap, (long long) q.unpinned);
            s += b;
        }
        s += "\n";
        return s;
    }

    void clear() {
        std::fill(layers.begin(), layers.end(), Layer{});
        cap_lo = cap_hi = 0;
    }
};

}  // namespace strata::core
