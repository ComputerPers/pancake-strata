// STRATA_TUNE (strata/program/tune_line.hpp): the fixed list, the ranges, and all-or-nothing.  Host only.
#include "strata/program/tune_line.hpp"

#include <cstdio>
#include <string>

namespace tune = strata::program::tune;

static int fails = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);        \
            ++fails;                                                         \
        }                                                                    \
    } while (0)

static tune::Facts facts() {
    tune::Facts f;
    f.start.adapt_every = 2;
    f.start.adapt_swaps = 192;
    f.start.adapt_decay = 0.92;
    f.start.adapt_min_gain = 1.0;
    f.start.spec_min_p = 0.5;
    f.start.pcie_frac = 1.0;
    f.start.prompt_cache = 6;
    f.start.prompt_cache_every = 16384;
    f.start.short_read = 64;
    f.adaptive_tier = true;
    f.drafting = true;
    return f;
}

static bool refused(const tune::Facts& f, const char* line, const char* why) {
    tune::Settings s = f.start;
    std::string reply;
    const bool ok = tune::apply(line, f, s, reply);
    const bool unchanged = s.prompt_cache == f.start.prompt_cache && s.spec_min_p == f.start.spec_min_p &&
                           s.adapt_swaps == f.start.adapt_swaps && s.short_read == f.start.short_read;
    if (ok || !unchanged || reply.find(why) == std::string::npos) {
        std::fprintf(stderr, "  '%s' -> %s '%s'\n", line, ok ? "applied" : "refused", reply.c_str());
        return false;
    }
    return true;
}

int main() {
    CHECK(tune::is_tune_line("TUNE"));
    CHECK(tune::is_tune_line("TUNE prompt_cache=0"));
    CHECK(!tune::is_tune_line("TUNED x"));
    CHECK(!tune::is_tune_line("GEN 4 1,2"));
    CHECK(!tune::is_tune_line("TUN"));
    CHECK(!tune::is_tune_line(""));

    const tune::Facts f = facts();
    tune::Settings s = f.start;
    std::string reply;
    CHECK(tune::apply("TUNE prompt_cache=0 spec_min_p=0.4", f, s, reply));
    CHECK(s.prompt_cache == 0 && s.spec_min_p == 0.4);
    CHECK(reply == "TUNED prompt_cache=0 spec_min_p=0.4");
    CHECK(tune::apply("TUNE prompt_cache=start spec_min_p=start", f, s, reply));
    CHECK(s.prompt_cache == 6 && s.spec_min_p == 0.5);
    CHECK(reply == "TUNED prompt_cache=6 spec_min_p=0.5");
    CHECK(tune::apply("TUNE adapt_every=8 adapt_swaps=16 adapt_decay=0.7 adapt_min_gain=0 pcie_frac=0 prompt_cache_every=0 short_read=0\r",
                      f, s, reply));
    CHECK(s.adapt_every == 8 && s.adapt_swaps == 16 && s.adapt_decay == 0.7 && s.adapt_min_gain == 0.0 && s.pcie_frac == 0.0);
    CHECK(s.prompt_cache_every == 0 && s.short_read == 0);
    CHECK(tune::apply("TUNE prompt_cache_every=256 adapt_every=1024 pcie_frac=1e0", f, s, reply));
    CHECK(s.prompt_cache_every == 256 && s.adapt_every == 1024 && s.pcie_frac == 1.0);

    CHECK(refused(f, "TUNE", "at least one"));
    CHECK(refused(f, "TUNE   ", "at least one"));
    CHECK(refused(f, "TUNE spec=4", "unknown setting"));
    CHECK(refused(f, "TUNE max_context=100000", "unknown setting"));
    CHECK(refused(f, "TUNE prefill_chunk=512", "unknown setting"));
    CHECK(refused(f, "TUNE spec_min_p", "not key=value"));
    CHECK(refused(f, "TUNE =1", "not key=value"));
    CHECK(refused(f, "TUNE spec_min_p=", "not key=value"));
    CHECK(refused(f, "TUNE spec_min_p=abc", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=nan", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=inf", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=0x1", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=1e999", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=0.4x", "not a number"));
    CHECK(refused(f, "TUNE spec_min_p=1.5", "0 to 1"));
    CHECK(refused(f, "TUNE spec_min_p=-0.1", "0 to 1"));
    CHECK(refused(f, "TUNE adapt_every=0", "1 to 1024"));
    CHECK(refused(f, "TUNE adapt_every=2.5", "whole number"));
    CHECK(refused(f, "TUNE adapt_every=1025", "1 to 1024"));
    CHECK(refused(f, "TUNE adapt_swaps=193", "1 to 192"));
    CHECK(refused(f, "TUNE adapt_swaps=0", "1 to 192"));
    CHECK(refused(f, "TUNE adapt_min_gain=17", "0 to 16"));
    CHECK(refused(f, "TUNE prompt_cache=7", "0 to 6"));
    CHECK(refused(f, "TUNE prompt_cache=-1", "0 to 6"));
    CHECK(refused(f, "TUNE prompt_cache_every=100", "0 or 256"));
    CHECK(refused(f, "TUNE short_read=65", "0 to 64"));
    CHECK(refused(f, "TUNE short_read=99999999999999999999", "0 to 64"));
    CHECK(refused(f, "TUNE prompt_cache=0 spec_min_p=2", "0 to 1"));   // all or nothing: the good half is not applied
    CHECK(refused(f, "TUNE prompt_cache=0 bogus=1", "unknown setting"));

    tune::Facts off = f;
    off.adaptive_tier = false;
    off.drafting = false;
    off.pcie_fixed = "the engine measures the share itself";
    off.start.prompt_cache = 0;
    CHECK(refused(off, "TUNE adapt_every=4", "tier is off"));
    CHECK(refused(off, "TUNE adapt_swaps=4", "tier is off"));
    CHECK(refused(off, "TUNE adapt_decay=0.5", "tier is off"));
    CHECK(refused(off, "TUNE adapt_min_gain=1", "tier is off"));
    CHECK(refused(off, "TUNE spec_min_p=0.4", "no drafter"));
    CHECK(refused(off, "TUNE pcie_frac=0.5", "measures the share"));
    CHECK(refused(off, "TUNE prompt_cache=0", "--prompt-cache 0"));
    CHECK(refused(off, "TUNE prompt_cache_every=0", "--prompt-cache 0"));

    if (fails != 0) {
        std::fprintf(stderr, "tune_line_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("tune_line_test: ok");
    return 0;
}
