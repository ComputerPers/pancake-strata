#pragma once
// The host-only rules of the Foresight ring (STRATA_FS_RING, foresight_swap.hpp): which predicted experts are worth a
// copy, in which order, and when a slot may be written again.  No GPU call here, so a CPU test covers it
// (tests/core/foresight_ring_test.cpp).
//
// The gate learns from the routing itself: every prediction is compared with the experts the layer then routes outside
// the VRAM cache, copied or not.  So a class of predictions that is seldom right is not copied, and it is still
// measured without spending a copy on it.  Credits: docs/HOW_IT_WORKS.md, "Foresight ring".
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core::fs_ring {

constexpr int kMaxPred = 32;   ///< predictions remembered per layer (the best-ranked ones)
constexpr int kRanks = 10;     ///< best rank over the window's tokens, the last class holds the rest
constexpr int kVotes = 3;      ///< tokens that picked the expert: 1, 2, 3 or more
constexpr int kWitnesses = 3;  ///< who predicted it: the router look-ahead, the route memory (STRATA_ROUTE_MEM), both
constexpr int kClasses = kRanks * kVotes * kWitnesses;

inline int class_of(int best_rank, int votes, int witness = 0) {
    return witness * kRanks * kVotes + std::clamp(best_rank, 0, kRanks - 1) * kVotes + std::clamp(votes, 1, kVotes) - 1;
}
inline int witness_of(int cls) { return cls / (kRanks * kVotes); }

/// How often a class of predictions was right, per layer.  A layer with few samples leans on the class's average over
/// all layers, and a class with few samples starts near 0: nothing is copied before there is evidence for it.
class Gate {
public:
    void reset(int64_t layers) {
        layer_.assign((size_t) (layers * kClasses), {});
        std::fill(all_, all_ + kClasses, Count{});
    }
    void score(int64_t layer, int cls, bool used) {
        add(all_[cls], used, 1024.0f);
        add(layer_[(size_t) (layer * kClasses + cls)], used, 256.0f);
    }
    float share(int64_t layer, int cls) const {
        const Count& a = all_[cls];
        const Count& l = layer_[(size_t) (layer * kClasses + cls)];
        return (l.used + kLayerPrior * a.used / (a.seen + kClassPrior)) / (l.seen + kLayerPrior);
    }

private:
    struct Count { float used = 0, seen = 0; };
    static constexpr float kClassPrior = 16.0f, kLayerPrior = 8.0f;
    static void add(Count& c, bool used, float cap) {
        c.seen += 1.0f;
        if (used) c.used += 1.0f;
        if (c.seen >= cap) { c.seen *= 0.5f; c.used *= 0.5f; }   // forget: the text changes
    }
    std::vector<Count> layer_;
    Count all_[kClasses];
};

struct Pred {
    int32_t expert = -1;
    int cls = 0;
    float share = 0;       ///< the gate's estimate when it was predicted
    bool routed = false;   ///< the layer routed it outside the VRAM cache
};

/// Whether every pick of the window has been written (`picks` starts at -1, the GPU writes ids).
inline bool picks_ready(const int32_t* picks, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (*(const volatile int32_t*) (picks + i) < 0) return false;
    return true;
}

/// The window's picks for `layer` ([n_tok][k], best first) as distinct experts that `res_row` (VRAM slot or -1 per
/// expert) does not hold, most promising first.  At most kMaxPred; the best ranks are kept.
/// `memory` ([n_mem][k], may be null): what the route memory says for the same layer.  An expert that both name is a
/// class of its own, with the memory's rank and votes (it has seen this very text).
inline int rank_picks(const int32_t* picks, int64_t n_tok, int64_t k, const int32_t* res_row, int64_t n_expert,
                      const Gate& gate, int64_t layer, Pred* out, const int32_t* memory = nullptr, int64_t n_mem = 0) {
    int n = 0;
    int best[kMaxPred], votes[kMaxPred], who[kMaxPred];
    const auto add = [&](const int32_t* ids, int64_t rows, int witness) {
        const int before = n;
        for (int64_t j = 0; j < k; ++j)
            for (int64_t t = 0; t < rows; ++t) {
                const int32_t e = ids[t * k + j];
                if (e < 0 || e >= n_expert || res_row[e] >= 0) continue;
                int i = 0;
                while (i < n && out[i].expert != e) ++i;
                if (i < before && who[i] != 2) { who[i] = 2; continue; }   // the memory named it first
                if (i < n) { if (i >= before) ++votes[i]; continue; }
                if (n == kMaxPred) continue;
                out[n] = Pred{};
                out[n].expert = e;
                best[n] = (int) j;
                who[n] = witness;
                votes[n++] = 1;
            }
    };
    if (memory != nullptr) add(memory, n_mem, 1);
    if (picks != nullptr) add(picks, n_tok, 0);
    for (int i = 0; i < n; ++i) {
        out[i].cls = class_of(best[i], votes[i], who[i]);
        out[i].share = gate.share(layer, out[i].cls);
    }
    std::stable_sort(out, out + n, [](const Pred& a, const Pred& b) { return a.share > b.share; });
    return n;
}

/// A slot named by the plan of pool call `ref` may be written again from pool call `now` on.  Two calls later the same
/// token group has rung its next layer, which it only does after the layer that read the slot is finished; that holds
/// for a window in one group and in two.  It needs one window in flight at a time (no --pipeline-windows, no --batch).
constexpr bool slot_free(uint64_t ref, uint64_t now) { return ref + 2 <= now; }

}  // namespace strata::core::fs_ring
