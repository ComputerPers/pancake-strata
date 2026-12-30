// The host-only rules of the Foresight ring (STRATA_FS_RING): ranking, the learned gate, the slot reuse rule.  No GPU.
#include "strata/core/foresight_ring.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

using namespace strata::core::fs_ring;

static void require(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "foresight_ring_test: FAILED: %s\n", what);
    std::exit(1);
}

int main() {
    Gate gate;
    gate.reset(3);
    Pred out[kMaxPred];

    // two tokens, four picks each; expert 7 is in VRAM, 5 is picked twice, -1 and 99 are not experts
    std::vector<int32_t> res(16, -1);
    res[7] = 0;
    const int32_t picks[8] = {7, 5, 3, -1, 5, 2, 7, 99};
    require(!picks_ready(picks, 8), "a row with -1 counts as written");
    require(picks_ready(picks, 3), "a written row does not count as written");
    int n = rank_picks(picks, 2, 4, res.data(), 16, gate, 1, out);
    std::set<int32_t> got;
    for (int i = 0; i < n; ++i) got.insert(out[i].expert);
    require(n == 3 && got == std::set<int32_t>({2, 3, 5}), "the distinct experts outside VRAM");
    for (int i = 0; i < n; ++i) {
        require(out[i].share == 0.0f, "no evidence must mean no copy");
        if (out[i].expert == 5) require(out[i].cls == class_of(0, 2), "best rank and votes of an expert two tokens picked");
        if (out[i].expert == 2) require(out[i].cls == class_of(1, 1), "best rank and votes of an expert one token picked");
    }

    // the gate: a class that is right 3 of 4 times passes 0.40, one that is right 1 of 10 does not
    const int good = class_of(0, 2), bad = class_of(1, 1);
    for (int i = 0; i < 400; ++i) {
        gate.score(1, good, i % 4 != 0);
        gate.score(1, bad, i % 10 == 0);
    }
    require(gate.share(1, good) > 0.70f && gate.share(1, good) < 0.80f, "the share of the good class");
    require(gate.share(1, bad) > 0.05f && gate.share(1, bad) < 0.15f, "the share of the bad class");
    // a layer without samples leans on the class; its own samples then win
    require(gate.share(2, good) > 0.65f, "a new layer starts from the class");
    for (int i = 0; i < 100; ++i) gate.score(2, good, false);
    require(gate.share(2, good) < 0.10f && gate.share(1, good) > 0.70f, "a layer learns for itself");
    // the most promising first
    n = rank_picks(picks, 2, 4, res.data(), 16, gate, 1, out);
    require(n == 3 && out[0].expert == 5, "the best class is not first");
    // it forgets: a class that stops being right falls below the gate within a few hundred predictions
    for (int i = 0; i < 400; ++i) gate.score(1, good, false);
    require(gate.share(1, good) < 0.40f, "the gate does not forget");

    // more distinct picks than the list holds: the best ranks stay
    std::vector<int32_t> many(4 * 12), none(64, -1);
    for (int t = 0; t < 4; ++t)
        for (int j = 0; j < 12; ++j) many[(size_t) (t * 12 + j)] = t * 12 + j;
    n = rank_picks(many.data(), 4, 12, none.data(), 64, gate, 0, out);
    require(n == kMaxPred, "the list is full");
    for (int i = 0; i < n; ++i) require(out[i].expert % 12 < 8, "a worse rank displaced a better one");

    // the slot named at pool call 5 may still be read during call 6 (the window's other token group)
    require(!slot_free(5, 5) && !slot_free(5, 6) && slot_free(5, 7), "the reuse rule");

    // STRATA_FS_RING_MIN: one floor, one per rank, one per layer; other text changes nothing
    Floors f(0.40f);
    require(f.at(0, class_of(0, 1)) == 0.40f && f.at(47, class_of(9, 3)) == 0.40f, "the default floor");
    require(parse_floors("101", 48, f) && f.at(5, class_of(0, 3)) > 1.0f, "101 must let nothing through");
    require(parse_floors("20,25,40", 48, f), "a floor per rank");
    require(f.at(0, class_of(0, 1)) == 0.20f && f.at(0, class_of(1, 3)) == 0.25f && f.at(0, class_of(2, 1)) == 0.40f &&
                f.at(0, class_of(9, 1)) == 0.40f, "the last rank named holds for the rest");
    require(parse_floors("30,0-7:60,47:10", 48, f), "floors per layer");
    require(f.at(0, class_of(0, 1)) == 0.60f && f.at(7, class_of(9, 1)) == 0.60f && f.at(8, class_of(0, 1)) == 0.30f &&
                f.at(47, class_of(3, 2)) == 0.10f, "a layer's own floor holds for every rank");
    for (const char* bad : {"", "x", "20,", ",20", "20;30", "-5", "7-3:10", "0-48:10", "3-5", "5:", "1,2,3,4,5,6,7,8,9,10,11"}) {
        Floors g(0.40f);
        require(!parse_floors(bad, 48, g) && g.at(0, 0) == 0.40f && g.layer.empty(), "a bad floor was taken");
    }

    // STRATA_FS_RING_PACE: the idle time of a layer less its spread, and a copy time that late copies raise
    Pace pace;
    pace.reset(3, 1.0e-4);   // 100 us for 1 MB
    require(!pace.known(1) && pace.idle_us(1) == 0.0, "no idle time before a measurement");
    for (int i = 0; i < 400; ++i) pace.idle(1, i % 2 != 0 ? 300.0 : 500.0);
    require(pace.known(1) && !pace.known(2), "each layer is measured for itself");
    require(pace.idle_us(1) > 250.0 && pace.idle_us(1) < 350.0, "the average less the average deviation");
    pace.idle(1, 200000.0);   // the driver paused the GPU
    require(pace.idle_us(1) < 420.0, "one pause must not open the gate");
    require(pace.copy_us(1000000) > 99.0 && pace.copy_us(1000000) < 101.0, "the copy time measured at start");
    pace.landed(false);
    require(pace.copy_us(1000000) > 120.0, "a late copy must slow the next ones down");
    for (int i = 0; i < 1000; ++i) pace.landed(true);
    require(pace.copy_us(1000000) > 49.0 && pace.copy_us(1000000) < 51.0, "copies in time allow more, down to half the time");

    Stats st;
    st.layer.assign(3, {});
    st.layer[1] = {4, 1, 12, 20, 8, 4, 4, 1200.0};
    st.cls[class_of(0, 1)] = {10, 6};
    require(st.text().find(" 0 60%/10 ") != std::string::npos, "the table by rank");
    require(st.text().find(" 1: 3.00 5.00 2.00 1.00 25% 300;") != std::string::npos, "the table by layer");
    std::puts("foresight_ring_test: ok");
    return 0;
}
