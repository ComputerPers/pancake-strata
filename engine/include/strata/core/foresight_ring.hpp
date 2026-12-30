#pragma once
// The host-only rules of the Foresight ring (STRATA_FS_RING, foresight_swap.hpp): which predicted experts are worth a
// copy, in which order, and when a slot may be written again.  No GPU call here, so a CPU test covers it
// (tests/core/foresight_ring_test.cpp).
//
// The gate learns from the routing itself: every prediction is compared with the experts the layer then routes outside
// the VRAM cache, copied or not.  So a class of predictions that is seldom right is not copied, and it is still
// measured without spending a copy on it.  Credits: docs/HOW_IT_WORKS.md, "Foresight ring".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::fs_ring {

constexpr int kMaxPred = 32;   ///< predictions remembered per layer (the best-ranked ones)
constexpr int kRanks = 10;     ///< best rank over the window's tokens, the last class holds the rest
constexpr int kVotes = 3;      ///< tokens that picked the expert: 1, 2, 3 or more
constexpr int kClasses = kRanks * kVotes;

inline int class_of(int best_rank, int votes) {
    return std::clamp(best_rank, 0, kRanks - 1) * kVotes + std::clamp(votes, 1, kVotes) - 1;
}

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

/// The used share a prediction must reach before it is copied (STRATA_FS_RING_MIN), by its best rank or by its layer.
struct Floors {
    float rank[kRanks];
    std::vector<float> layer;   ///< per layer, < 0: the rank's floor holds; empty: no layer has its own
    explicit Floors(float all = 0.40f) { std::fill(rank, rank + kRanks, all); }
    float at(int64_t l, int cls) const {
        if (l >= 0 && (size_t) l < layer.size() && layer[(size_t) l] >= 0.0f) return layer[(size_t) l];
        return rank[cls / kVotes];
    }
};

/// "40": every rank.  "20,25,40": rank 0, rank 1, and rank 2 on.  "0-7:60" or "3:60": these layers, whatever the rank.
/// Percent, 101 and more copy nothing.  false, with `out` as it was, for any other text.
inline bool parse_floors(const char* p, int64_t layers, Floors& out) {
    Floors f = out;
    int ranks = 0;
    auto number = [&p](long& v) {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        v = std::strtol(p, &end, 10);
        p = end;
        return true;
    };
    for (;;) {
        long a = 0, b = 0, v = 0;
        if (!number(a)) return false;
        b = a;
        if (*p == '-') {
            ++p;
            if (!number(b) || b < a || *p != ':') return false;
        }
        if (*p == ':') {
            ++p;
            if (!number(v) || b >= layers) return false;
            if (f.layer.empty()) f.layer.assign((size_t) layers, -1.0f);
            for (long l = a; l <= b; ++l) f.layer[(size_t) l] = (float) std::min(v, 101L) / 100.0f;
        } else {
            if (ranks == kRanks) return false;
            for (int r = ranks; r < kRanks; ++r) f.rank[r] = (float) std::min(a, 101L) / 100.0f;
            ++ranks;
        }
        if (*p == '\0') break;
        if (*p++ != ',') return false;
    }
    out = std::move(f);
    return true;
}

/// How many copies fit before a layer is planned (STRATA_FS_RING_PACE).  The link and the RAM are idle from the end of
/// the CPU's work on one layer to the plan of the next; that time is measured per layer, and the estimate is its average
/// less its average deviation, so that most windows have at least that much.  A copy's time is measured at start and
/// then corrected by what the plans see: up by a quarter when a copy was late, down by 0.5% when one had landed.
class Pace {
public:
    void reset(int64_t layers, double us_per_byte) {
        idle_.assign((size_t) layers, {});
        us_per_byte_ = us_per_byte;
        scale_ = 1.0;
    }
    void idle(int64_t layer, double us) {
        Idle& i = idle_[(size_t) layer];
        us = std::min(us, i.seen ? 4.0 * i.mean + 1.0 : 2000.0);   // a paused GPU is not an idle link to count on
        const double d = i.seen ? us - i.mean : 0.0;
        i.mean = i.seen ? i.mean + d / 16.0 : us;
        i.dev = i.seen ? i.dev + (std::fabs(d) - i.dev) / 16.0 : us / 4.0;
        i.seen = true;
    }
    void landed(bool in_time) { scale_ = std::clamp(scale_ * (in_time ? 0.995 : 1.25), 0.5, 8.0); }
    bool known(int64_t layer) const { return idle_[(size_t) layer].seen; }
    double idle_us(int64_t layer) const {
        const Idle& i = idle_[(size_t) layer];
        return std::max(0.0, i.mean - i.dev);
    }
    double copy_us(uint64_t bytes) const { return us_per_byte_ * scale_ * (double) bytes; }
    double mean_idle_us() const {
        double sum = 0;
        int n = 0;
        for (const Idle& i : idle_)
            if (i.seen) { sum += std::max(0.0, i.mean - i.dev); ++n; }
        return n > 0 ? sum / n : 0.0;
    }

private:
    struct Idle { double mean = 0, dev = 0; bool seen = false; };
    std::vector<Idle> idle_;
    double us_per_byte_ = 0, scale_ = 1.0;
};

/// What became of a prediction: the report counts the right ones by it, which says what each limit costs.
enum Fate : uint8_t { kFateNone = 0, kFateCopied, kFateGated, kFateCapped, kFateUnpinned, kFateNoSlot, kFates };

struct Pred {
    int32_t expert = -1;
    int cls = 0;
    float share = 0;       ///< the gate's estimate when it was predicted
    bool routed = false;   ///< the layer routed it outside the VRAM cache
    Fate fate = kFateNone;
};

/// STRATA_FS_RING_STATS: the tables that STRATA_FS_RING_MIN, _COPIES and _PACE are chosen from.
struct Stats {
    struct Class { uint64_t seen = 0, right = 0; };
    struct Layer { uint64_t n = 0, no_miss = 0, miss = 0, pred = 0, right = 0, served = 0, idle_n = 0; double idle_us = 0; };
    Class cls[kClasses];
    std::vector<Layer> layer;
    uint64_t host_n = 0;
    double host_us = 0;        ///< the host's time in ForesightSwap::layer_done

    std::string text() const {
        char b[160];
        std::string o = "foresight ring, right predictions by best rank (picked by 1 token, 2, 3 or more):";
        for (int r = 0; r < kRanks; ++r) {
            std::snprintf(b, sizeof b, "%s %d", r > 0 ? ";" : "", r);
            o += b;
            for (int v = 0; v < kVotes; ++v) {
                const Class& c = cls[r * kVotes + v];
                std::snprintf(b, sizeof b, " %.0f%%/%llu", c.seen > 0 ? 100.0 * (double) c.right / (double) c.seen : 0.0,
                              (unsigned long long) c.seen);
                o += b;
            }
        }
        o += "\nforesight ring by layer (per window: misses, predictions, right ones, served; windows without a miss; idle us):";
        for (size_t l = 0; l < layer.size(); ++l) {
            const Layer& y = layer[l];
            if (y.n == 0) continue;
            const double n = (double) y.n;
            std::snprintf(b, sizeof b, " %zu: %.2f %.2f %.2f %.2f %.0f%% %.0f;", l, (double) y.miss / n, (double) y.pred / n,
                          (double) y.right / n, (double) y.served / n, 100.0 * (double) y.no_miss / n,
                          y.idle_n > 0 ? y.idle_us / (double) y.idle_n : 0.0);
            o += b;
        }
        std::snprintf(b, sizeof b, "\nforesight ring: %.1f us of the host's time per layer to score and choose",
                      host_n > 0 ? host_us / (double) host_n : 0.0);
        return o + b;
    }
};

/// Whether every pick of the window has been written (`picks` starts at -1, the GPU writes ids).
inline bool picks_ready(const int32_t* picks, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (*(const volatile int32_t*) (picks + i) < 0) return false;
    return true;
}

/// The window's picks for `layer` ([n_tok][k], best first) as distinct experts that `res_row` (VRAM slot or -1 per
/// expert) does not hold, most promising first.  At most kMaxPred; the best ranks are kept.
inline int rank_picks(const int32_t* picks, int64_t n_tok, int64_t k, const int32_t* res_row, int64_t n_expert,
                      const Gate& gate, int64_t layer, Pred* out) {
    int n = 0;
    int best[kMaxPred], votes[kMaxPred];
    for (int64_t j = 0; j < k; ++j)
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t e = picks[t * k + j];
            if (e < 0 || e >= n_expert || res_row[e] >= 0) continue;
            int i = 0;
            while (i < n && out[i].expert != e) ++i;
            if (i < n) { ++votes[i]; continue; }
            if (n == kMaxPred) continue;
            out[n] = Pred{};
            out[n].expert = e;
            best[n] = (int) j;
            votes[n++] = 1;
        }
    for (int i = 0; i < n; ++i) {
        out[i].cls = class_of(best[i], votes[i]);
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
