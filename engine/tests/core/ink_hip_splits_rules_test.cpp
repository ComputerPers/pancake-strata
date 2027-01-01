// STRATA_INK_DEC_SPLITS: the values it takes, the splits of a row, and that the splits cover every key once (src/inkling2/hip/ink_hip_splits_rules.h). No GPU.
#include <cstdio>
#include <initializer_list>

#include "ink_hip_splits_rules.h"

using namespace strata::inkling2::decsplit;

static int fails = 0;
static void chk(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAIL: %s\n", what); }
}

int main() {
    chk(dec_splits_parse(nullptr) == 4 && dec_splits_parse("") == 4 && dec_splits_parse("0") == 4, "off is the default 4");
    chk(dec_splits_parse("8") == 8 && dec_splits_parse("16") == 16 && dec_splits_parse("32") == 32, "8, 16, 32");
    chk(dec_splits_parse("5") == 4 && dec_splits_parse("-8") == 4 && dec_splits_parse("16x") == 4 && dec_splits_parse("64") == 4, "anything else is 4");
    chk(dec_splits_min_ctx_parse(nullptr) == 8192 && dec_splits_min_ctx_parse("0") == 0 && dec_splits_min_ctx_parse("x") == 8192, "threshold");
    chk(dec_splits_eff(16, 0, 8191, 8192) == 4 && dec_splits_eff(16, 0, 8192, 8192) == 16, "a row's own position decides");
    chk(dec_splits_eff(16, 1024, 100000, 8192) == 4, "a sliding-window visit keeps 4");
    chk(part_slots(1, 4) == 16 && part_slots(2048, 4) == 8192, "the default size of the partials is as before");
    chk(part_slots(2048, 16) == 8192 && part_slots(64, 32) == 2048 && part_slots(1, 16) == 64, "the splits of up to 64 rows fit");
    for (int n : {4, 8, 16, 32})
        for (int swa : {0, 1024})
            for (int pos : {0, 3, 31, 1023, 1024, 8192, 40001}) {
                int next = (swa > 0 && pos >= swa) ? pos - swa + 1 : 0;
                for (int sp = 0; sp < n; ++sp) {
                    const SplitRange r = dec_split_range(n, sp, swa, pos);
                    if (r.beg >= r.end) continue;
                    if (r.beg != next) { chk(false, "a gap or an overlap between two splits"); break; }
                    next = r.end;
                }
                chk(next == pos + 1, "the splits end at the row's own position");
            }
    std::printf(fails == 0 ? "ink_hip_splits_rules_test: OK\n" : "ink_hip_splits_rules_test: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
