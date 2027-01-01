// The host-only rules of the Foresight ring (STRATA_FS_RING): ranking, the learned gate, the slot reuse rule.  No GPU.
#include "strata/core/foresight_ring.hpp"
#include "strata/core/route_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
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
    // STRATA_FS_AFFINITY: the experts that followed, the frequent one first, none of the ones in VRAM, nothing before evidence
    {
        Affinity a;
        a.reset(3, 16);
        std::vector<int32_t> no(16, -1);
        int32_t got[4];
        const int32_t l0[] = {1, 2}, often[] = {7, 9}, once[] = {5, -1, 16};
        a.note(0, l0, 2);
        require(a.next(no.data(), 4, got) == 0, "affinity: a prediction without evidence");
        for (int i = 0; i < 3; ++i) { a.note(0, l0, 2); a.note(1, often, 2); }
        a.note(0, l0, 2);
        a.note(1, once, 3);
        a.note(0, l0, 1);
        require(a.next(no.data(), 4, got) == 3 && got[0] == 7 && got[1] == 9 && got[2] == 5, "affinity: the order");
        require(a.next(no.data(), 1, got) == 1 && got[0] == 7, "affinity: the limit");
        no[7] = 0;
        require(a.next(no.data(), 4, got) == 2 && got[0] == 9 && got[1] == 5, "affinity: an expert in VRAM");
        a.note(2, l0, 2);   // layer 1 was not noted: no pair
        require(a.next(no.data(), 4, got) == 0, "affinity: nothing follows the last layer");
        a.note(0, l0, 2);
        a.note(1, l0, 2);
        require(a.next(no.data(), 4, got) == 0, "affinity: a skipped layer was counted");
        a.note(0, l0, 1);
        for (int i = 0; i < 70000; ++i) { a.note(0, l0, 1); a.note(1, often + 1, 1); }   // the 16-bit counts halve
        a.note(0, l0, 1);
        require(a.next(no.data(), 4, got) >= 1 && got[0] == 9, "affinity: a full count");

        // behind the router's picks: no expert twice, classes of their own, the gate decides the order
        Gate g;
        g.reset(3);
        const int32_t p1[] = {3, 4};
        Pred o[kMaxPred];
        std::vector<int32_t> out_of_vram(16, -1);
        int m = rank_picks(p1, 1, 2, out_of_vram.data(), 16, g, 1, o);
        const int32_t more[] = {4, 9};
        m = add_affinity(more, 2, g, 1, o, m);
        require(m == 3 && o[2].expert == 9 && o[2].cls == kPickClasses + 1 && o[2].share == 0.0f, "affinity: added behind the picks");
        for (int i = 0; i < 100; ++i) g.score(1, kPickClasses, true);
        m = rank_picks(p1, 1, 2, out_of_vram.data(), 16, g, 1, o);
        m = add_affinity(more + 1, 1, g, 1, o, m);
        require(m == 3 && o[0].expert == 9 && o[0].share > 0.9f, "affinity: the gate ranks it");
        std::vector<int32_t> full(32);
        for (int i = 0; i < 32; ++i) full[(size_t) i] = i + 100;
        require(add_affinity(full.data(), 32, g, 1, o, m) == kMaxPred, "affinity: the list is full");
    }

    // the route memory as a second witness: what it says is a class of its own, and what both say another one
    gate.reset(3);
    const int32_t memory[4] = {5, 9, 7, -1};
    n = rank_picks(picks, 2, 4, res.data(), 16, gate, 1, out, memory, 1);
    require(n == 4, "the distinct experts of both witnesses outside VRAM");
    for (int i = 0; i < n; ++i) {
        const int who = witness_of(out[i].cls);
        require(who == (out[i].expert == 5 ? 2 : out[i].expert == 9 ? 1 : 0), "who predicted it");
        if (out[i].expert == 5) require(out[i].cls == class_of(0, 1, 2), "an expert both name keeps the memory's rank and votes");
        if (out[i].expert == 9) require(out[i].cls == class_of(1, 1, 1), "an expert the memory alone names");
    }
    n = rank_picks(nullptr, 0, 4, res.data(), 16, gate, 1, out, memory, 1);
    require(n == 2 && witness_of(out[0].cls) == 1 && witness_of(out[1].cls) == 1, "the memory without the router look-ahead");
    require(class_of(kRanks, kVotes, kWitnesses - 1) == kPickClasses - 1, "the last class of the picks");

    // the table: 2 layers, 32 positions, 2 picks
    std::vector<int32_t> table(2 * 32 * 2);
    strata::core::RouteMemory mem;
    mem.bind(table.data(), nullptr, 2, 32, 2);
    int32_t ids[2 * 40], got_ids[2 * 4];
    for (int i = 0; i < 80; ++i) ids[i] = 100 + i;
    mem.record(1, 4, 6, ids, 2);                       // positions 4..9 of layer 1
    mem.set_source(20, 8);
    require(mem.forecast(1, 20, 4, got_ids) == 2, "two of the window's rows have a known source");
    require(got_ids[0] == 108 && got_ids[3] == 111 && got_ids[4] == -1 && got_ids[7] == -1, "the rows' ids, -1 where nothing is known");
    require(mem.forecast(0, 20, 4, got_ids) == 0, "another layer knows nothing");
    require(mem.forecast(1, 21, 4, got_ids) == 0, "a source is good for its own window only");
    mem.set_source(20, -1);
    require(mem.forecast(1, 20, 4, got_ids) == 0, "a window that copies nothing has no forecast");
    mem.set_source(9, 8);
    require(mem.forecast(1, 9, 4, got_ids) == 1, "a source that reaches the window itself ends there");
    mem.record(0, 30, 6, ids, 2);                      // the last two positions, the rest is beyond the table
    require(table[(size_t) mem.at(0, 31)] == 102 && table[(size_t) mem.at(1, 0)] == -1, "nothing is written past the table's end");
    mem.record(0, 0, 1, ids, 3);
    require(table[0] == -1, "another number of picks is refused");
    std::puts("foresight_ring_test: ok");
    return 0;
}
