// STRATA_PCIE_STAGING's parser and STRATA_PCIE_CAP_STATS' counters (strata/core/pcie_cap.hpp).
#include "strata/core/pcie_cap.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using namespace strata::core;
    CHECK(pcie_staging_slots(0, 16) == 16);
    CHECK(pcie_staging_slots(-4, 16) == 16);
    CHECK(pcie_staging_slots(32, 16) == 32);
    CHECK(pcie_staging_slots(33, 16) == 32);   // even: a split window halves it
    CHECK(pcie_staging_slots(1, 16) == 2);
    CHECK(pcie_staging_slots(1000, 16) == 64);

    PcieCapStats s;
    CHECK(s.report().empty());
    s.layers.resize(3);
    s.add(0, 5, 5, 0, 0, 16);
    s.add(0, 20, 16, 4, 0, 16);
    s.add(1, 12, 8, 3, 1, 8);     // half of a split window
    s.add(2, 3, 0, 0, 3, 16);     // a layer that is not pinned
    s.add(3, 9, 9, 0, 0, 16);     // no such layer: ignored
    s.add(-1, 9, 9, 0, 0, 16);
    const PcieCapStats::Layer t = s.total();
    CHECK(t.calls == 4 && t.misses == 40 && t.max_misses == 20);
    CHECK(t.over8 == 2 && t.over16 == 1);
    CHECK(t.sent == 29 && t.over_cap == 7 && t.capped == 2 && t.unpinned == 4);
    CHECK(s.cap_lo == 8 && s.cap_hi == 16);
    const std::string r = s.report();
    CHECK(r.find("4 layer-windows, 16 slots (8 for a half window)") != std::string::npos);
    CHECK(r.find(" 0:12.5/20/21/4/0") != std::string::npos);
    CHECK(r.find(" 1:12.0/12/8/3/1") != std::string::npos);
    s.clear();
    CHECK(s.report().empty() && s.layers.size() == 3 && s.cap_hi == 0);
    if (fails == 0) std::printf("pcie_cap_test: ok\n");
    return fails != 0;
}
