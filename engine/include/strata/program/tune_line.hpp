#pragma once
// STRATA_TUNE=1 (off by default): the serve loop's line `TUNE key=value ...`, which changes a FIXED list of settings of the
// running engine between requests.  Idea and first form: Strata PR #5516 (rwkeyes, e929c26411).  This header is the whole
// parsing and range rule; program/generate.cpp only hands it the values the engine started with and applies the result.
//
// Every setting here is one the engine reads each time it uses it, and no value may ask for more than the start sized:
//   adapt_every         1..1024        rounds of the adaptive expert tier (the tier must be on since the start)
//   adapt_swaps         1..start       the tier's buffers were sized for the start value
//   adapt_decay         0..1           (the tier must be on)
//   adapt_min_gain      0..16          (the tier must be on)
//   spec_min_p          0..1           (a drafter must be loaded)
//   pcie_frac           0..1           (not when the engine sets the share itself or the start fixes it)
//   prompt_cache        0..start       checkpoints kept; 0 takes and reuses none (the start value must be above 0)
//   prompt_cache_every  0, 256..1048576   (the start value of prompt_cache must be above 0)
//   short_read          0..start       a larger read through the decode windows may need what the start did not set up
// `key=start` restores the value the engine started with.  A line is applied whole or not at all.
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>

namespace strata::program::tune {

struct Settings {
    int adapt_every = 0;
    int adapt_swaps = 0;
    double adapt_decay = 0.0;
    double adapt_min_gain = 0.0;
    double spec_min_p = 0.0;
    double pcie_frac = 0.0;
    int prompt_cache = 0;
    int64_t prompt_cache_every = 0;
    int64_t short_read = 0;
};

struct Facts {
    Settings start;                        // what the engine runs with when the serve loop begins
    bool adaptive_tier = false;            // the adaptive expert tier is on
    bool drafting = false;                 // a drafter is loaded
    const char* pcie_fixed = nullptr;      // why pcie_frac cannot change here; null: it can
};

inline bool is_tune_line(std::string_view line) {
    return line.substr(0, 4) == "TUNE" && (line.size() == 4 || line[4] == ' ');
}

namespace detail {

// A finite decimal number that is the whole of `s`.  No blanks, no hex, no inf / nan.
inline bool number(const std::string& s, double& v) {
    if (s.empty() || s.size() > 32 || s.find_first_not_of("0123456789.+-eE") != std::string::npos) return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtod(s.c_str(), &end);
    return errno == 0 && end == s.c_str() + s.size() && std::isfinite(v);
}

inline std::string shown(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.10g", v);
    return b;
}

}  // namespace detail

// Applies `line` to `now`.  True: `reply` is "TUNED key=value ..." (the values now in force for the keys named).  False:
// `reply` is the reason, and `now` is unchanged.
inline bool apply(std::string_view line, const Facts& f, Settings& now, std::string& reply) {
    if (!is_tune_line(line)) {
        reply = "not a TUNE line";
        return false;
    }
    Settings next = now;
    std::string done;
    size_t p = 4;
    while (p < line.size()) {
        if (line[p] == ' ' || line[p] == '\r') {
            ++p;
            continue;
        }
        size_t e = p;
        while (e < line.size() && line[e] != ' ' && line[e] != '\r') ++e;
        const std::string tok(line.substr(p, e - p));
        p = e;
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == tok.size()) {
            reply = "'" + tok + "' is not key=value";
            return false;
        }
        const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
        const bool to_start = val == "start";
        double v = 0.0;
        if (!to_start && !detail::number(val, v)) {
            reply = key + ": '" + val + "' is not a number";
            return false;
        }
        const auto real = [&](double Settings::*m, double lo, double hi) {
            if (to_start) v = f.start.*m;
            else if (v < lo || v > hi) {
                reply = key + " must be " + detail::shown(lo) + " to " + detail::shown(hi) + ", or start";
                return false;
            }
            next.*m = v;
            done += " " + key + "=" + detail::shown(v);
            return true;
        };
        // a whole number in [lo, hi]; `zero` allows 0 as well
        const auto whole = [&](auto Settings::*m, int64_t lo, int64_t hi, bool zero = false) {
            if (to_start) v = (double) (f.start.*m);
            else if (v != std::floor(v) || !((v >= (double) lo && v <= (double) hi) || (zero && v == 0.0))) {
                reply = key + " must be a whole number" + (zero ? ", 0 or " : " ") + std::to_string((long long) lo) + " to " +
                        std::to_string((long long) hi) + ", or start";
                return false;
            }
            next.*m = static_cast<std::remove_reference_t<decltype(next.*m)>>(v);
            done += " " + key + "=" + std::to_string((long long) (next.*m));
            return true;
        };
        const auto need = [&](bool ok, const char* why) {
            if (!ok) reply = key + ": " + why;
            return ok;
        };
        const char* const no_tier = "the adaptive expert tier is off in this start";
        const char* const no_cache = "this engine started with --prompt-cache 0";
        bool ok = false;
        if (key == "adapt_every") ok = need(f.adaptive_tier, no_tier) && whole(&Settings::adapt_every, 1, 1024);
        else if (key == "adapt_swaps") ok = need(f.adaptive_tier, no_tier) && whole(&Settings::adapt_swaps, 1, f.start.adapt_swaps);
        else if (key == "adapt_decay") ok = need(f.adaptive_tier, no_tier) && real(&Settings::adapt_decay, 0.0, 1.0);
        else if (key == "adapt_min_gain") ok = need(f.adaptive_tier, no_tier) && real(&Settings::adapt_min_gain, 0.0, 16.0);
        else if (key == "spec_min_p") ok = need(f.drafting, "no drafter is loaded") && real(&Settings::spec_min_p, 0.0, 1.0);
        else if (key == "pcie_frac") ok = need(f.pcie_fixed == nullptr, f.pcie_fixed) && real(&Settings::pcie_frac, 0.0, 1.0);
        else if (key == "prompt_cache") ok = need(f.start.prompt_cache > 0, no_cache) && whole(&Settings::prompt_cache, 0, f.start.prompt_cache);
        else if (key == "prompt_cache_every")
            ok = need(f.start.prompt_cache > 0, no_cache) && whole(&Settings::prompt_cache_every, 256, 1048576, true);
        else if (key == "short_read") ok = whole(&Settings::short_read, 0, f.start.short_read);
        else
            reply = "unknown setting '" + key + "' (known: adapt_every adapt_swaps adapt_decay adapt_min_gain spec_min_p "
                    "pcie_frac prompt_cache prompt_cache_every short_read)";
        if (!ok) return false;
    }
    if (done.empty()) {
        reply = "needs at least one key=value";
        return false;
    }
    now = next;
    reply = "TUNED" + done;
    return true;
}

}  // namespace strata::program::tune
