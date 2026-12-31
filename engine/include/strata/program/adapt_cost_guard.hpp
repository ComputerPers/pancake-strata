#pragma once
// STRATA_ADAPT_COST_GUARD (off by default): holds the adaptive tier's swaps to what they cost.
//
// With the experts resident in RAM (no page-locked arena; Flash-Next IQ3_S has 2 MB an expert) a round of the
// blocking tier copies the evicted experts back, copies the new ones in and moves host memory, and the decode loop waits for it: 13 to 33 ms a
// round on an RX 7900 XT, against 1 to 2 ms with the arena.  The loop feeds this state machine three host times per window (the window, the
// tier's wait and join in it, the verifier's CPU-expert time) and asks it once per round:
//   (a) share: when the tier takes more than STRATA_ADAPT_COST_SHARE percent (default 5) of the time between two rounds, the swaps are cut in
//       proportion, not below 8; at 8 the period doubles instead (up to x8).  Relaxed below half the target.
//   (b) benefit: the fall of the CPU-expert time per window, credited for 256 windows.  Two rounds in a row that cost more than that double the
//       period; a rise of the CPU-expert time (a new topic) sets it back to 1.
// Mode 1: with the experts resident in RAM only.  Mode 2: always.  Which expert runs where changes, not which experts are computed.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::program {

class AdaptCostGuard {
public:
    struct Cfg {
        int mode = 0;            // 0 off, 1 resident RAM mode only, 2 every mode
        double share = 0.05;     // target share of the window time (fraction)
        int lo = 8;              // the budget is never cut below this
        int mult_max = 8;        // the period is never lengthened beyond x this
        double horizon = 256.0;  // windows a swap's gain is credited for
    };
    struct Decision {
        int cap = INT_MAX;       // swaps cap for the coming round (INT_MAX: none)
        int mult = 1;            // round period multiplier
        double cost_ms = 0;      // the closed cycle's tier cost, ms
        double cost_pw = 0;      // ... per window
        double share = 0;        // ... as a fraction of the window time
        double benefit_ms = 0;   // the credited benefit, ms
        const char* why = "";    // "", "share", "share-period", "relax", "benefit", "benefit-relax", "drift"
        bool changed = false;
    };

    // ---- pure helpers (tested one by one)
    static int parse_mode(const char* v) { return v != nullptr && v[0] >= '1' && v[0] <= '2' && v[1] == '\0' ? v[0] - '0' : 0; }
    /// STRATA_ADAPT_COST_SHARE: percent, (0, 50]; anything else is the default 5.
    static double parse_share(const char* v) {
        if (v == nullptr || v[0] == '\0') return 0.05;
        char* e = nullptr;
        const double p = std::strtod(v, &e);
        return (e != v && *e == '\0' && p > 0.0 && p <= 50.0) ? p / 100.0 : 0.05;
    }
    /// The budget that brings a cost of `share` down to `target`, the cost taken as proportional to the swaps; at least `lo`, strictly below `budget`
    /// (when `budget` > lo).
    static int cap_for_share(int budget, double share, double target, int lo) {
        if (share <= target || budget <= lo) return std::max(budget, lo);
        const int c = (int) ((double) budget * target / share);
        return std::max(lo, std::min(c, budget - 1));
    }
    static std::string line(int budget, int every, double cost_pw, double share) {
        char b[160];
        std::snprintf(b, sizeof b, "adaptive tier: budget %d, every %d, cost %.2f ms/window = %.1f%%", budget, every, cost_pw, 100.0 * share);
        return b;
    }

    static Cfg cfg_from_env() {
        Cfg c;
        c.mode = parse_mode(std::getenv("STRATA_ADAPT_COST_GUARD"));
        c.share = parse_share(std::getenv("STRATA_ADAPT_COST_SHARE"));
        return c;
    }
    static AdaptCostGuard from_env() { return AdaptCostGuard(cfg_from_env()); }
    AdaptCostGuard() {}
    explicit AdaptCostGuard(const Cfg& c) : c_(c) {}

    bool on() const { return c_.mode > 0; }
    /// The guard acts in this mode of the tier (`resident`: the resident RAM mode)?
    bool active(bool resident) const { return c_.mode == 2 || (c_.mode == 1 && resident); }
    const Cfg& cfg() const { return c_; }
    int cap() const { return cap_ > 0 ? cap_ : INT_MAX; }
    int mult() const { return std::max(mult_share_, mult_ben_); }

    /// A request starts: its totals restart, the period goes back to 1 (a new prompt moves the routing), the learned cap stays.
    void request_begin() {
        req_n_ = 0; req_win_ = req_adapt_ = 0;
        cyc_n_ = 0; cyc_win_ = cyc_adapt_ = cyc_pool_ = 0;
        have_prev_ = false; gain_ema_ = 0; have_gain_ = false; lose_ = 0;
        mult_share_ = mult_ben_ = 1;
    }
    /// One steady decode window (not a first / merged one): its total ms, the tier's wait + join ms inside it, the verifier's per-layer host ms.
    void window(double win_ms, double adapt_ms, double pool_ms) {
        ++cyc_n_; cyc_win_ += win_ms; cyc_adapt_ += adapt_ms; cyc_pool_ += pool_ms;
        ++req_n_; req_win_ += win_ms; req_adapt_ += adapt_ms;
    }
    long long request_windows() const { return req_n_; }
    double request_cost_pw() const { return req_n_ > 0 ? req_adapt_ / (double) req_n_ : 0.0; }
    double request_share() const { return req_win_ > 0 ? req_adapt_ / req_win_ : 0.0; }

    /// A round is posted: close the cycle.  `requested` is the budget the round would take without the guard.
    Decision round(int requested) {
        Decision d;
        d.cap = cap();
        d.mult = mult();
        if (cyc_n_ < 2 || cyc_win_ <= 0) return d;           // too little to judge: keep going, the cycle stays open
        const double target = c_.share;
        d.cost_ms = cyc_adapt_;
        d.cost_pw = cyc_adapt_ / (double) cyc_n_;
        d.share = cyc_adapt_ / cyc_win_;
        const double pool_cur = cyc_pool_ / (double) cyc_n_;
        bool drift = false;
        if (have_prev_) {
            if (pool_cur > pool_prev_ * 1.15 + 0.5) {        // the CPU-expert work rose: the routing moved
                drift = true;
                gain_ema_ = 0; have_gain_ = false; lose_ = 0;
                if (mult_ben_ != 1) { mult_ben_ = 1; d.why = "drift"; }
            } else {
                const double gain = pool_prev_ - pool_cur;
                gain_ema_ = have_gain_ ? 0.5 * gain_ema_ + 0.5 * gain : gain;
                have_gain_ = true;
            }
        }
        d.benefit_ms = std::max(0.0, gain_ema_) * c_.horizon;
        // (b) the benefit against the cost
        if (have_prev_ && have_gain_ && !drift) {
            if (d.benefit_ms < d.cost_ms) {
                if (++lose_ >= 2) {
                    lose_ = 0;
                    if (mult_ben_ < c_.mult_max) { mult_ben_ = std::min(c_.mult_max, mult_ben_ * 2); d.why = "benefit"; }
                }
            } else {
                lose_ = 0;
                if (d.benefit_ms > 2.0 * d.cost_ms && mult_ben_ > 1) { mult_ben_ /= 2; d.why = "benefit-relax"; }
            }
        }
        // (a) the share cap
        const int eff = std::min(std::max(1, requested), cap());
        if (d.share > target * 1.1) {
            if (eff > c_.lo) { cap_ = cap_for_share(eff, d.share, target, c_.lo); d.why = "share"; }
            else if (mult_share_ < c_.mult_max) { mult_share_ = std::min(c_.mult_max, mult_share_ * 2); d.why = "share-period"; }
        } else if (d.share < 0.5 * target) {
            if (mult_share_ > 1) { mult_share_ /= 2; d.why = "relax"; }
            else if (cap_ > 0) {
                cap_ = cap_ + cap_ / 4 + 1;
                if (cap_ >= requested) cap_ = 0;
                d.why = "relax";
            }
        }
        pool_prev_ = pool_cur;
        have_prev_ = true;
        cyc_n_ = 0; cyc_win_ = cyc_adapt_ = cyc_pool_ = 0;
        d.cap = cap();
        d.mult = mult();
        d.changed = d.why[0] != '\0';
        return d;
    }

private:
    Cfg c_;
    int cap_ = 0;                                           // 0: no cap
    int mult_share_ = 1, mult_ben_ = 1;
    int cyc_n_ = 0, lose_ = 0;
    long long req_n_ = 0;
    double cyc_win_ = 0, cyc_adapt_ = 0, cyc_pool_ = 0, req_win_ = 0, req_adapt_ = 0;
    double pool_prev_ = 0, gain_ema_ = 0;
    bool have_prev_ = false, have_gain_ = false;
};

}  // namespace strata::program
