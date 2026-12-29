// The host-only rules of a DMTP round (core/dflash2_dmtp.hpp): the block's tokens, how many rows it scores, the order of the proposals, and which packs and
// switches go together.  The forward pass itself needs a GPU and a DMTP pack.
#include "strata/core/dflash2_dmtp.hpp"

#include <cstdio>
#include <cstring>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}

int main() {
    // the block: the anchor, T1, then masks
    int32_t block[kDmtpBlockRows + 1];
    for (int32_t& t : block) t = -7;
    dmtp_block_tokens(11, 22, 99, block);
    check(block[0] == 11 && block[1] == 22, "rows 0 and 1 hold the anchor and T1");
    for (int i = kDmtpKnownRows; i < kDmtpBlockRows; ++i) check(block[i] == 99, "every other row is a mask");
    check(block[kDmtpBlockRows] == -7, "nothing is written past the block");

    // a window of n + 1 rows uses n proposals, the first of them the MTP's
    check(dmtp_tail_rows(0) == 0 && dmtp_tail_rows(1) == 0, "T1 alone needs no block row");
    for (int n = 2; n <= 7; ++n) check(dmtp_tail_rows(n) == n - 1, "one block row per proposal after T1");
    check(dmtp_tail_rows(20) == kDmtpBlockRows - kDmtpKnownRows, "never past the block");

    // the merge, for every window the switch takes
    const int32_t tail[6] = {101, 102, 103, 104, 105, 106};
    const float tail_p[6] = {0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f};
    for (int spec = 3; spec <= 8; ++spec) {
        const int m = dmtp_tail_rows(spec - 1);
        int32_t d[8];
        float p[8];
        for (int i = 0; i < 8; ++i) { d[i] = -7; p[i] = -7.0f; }
        dmtp_merge(100, 0.9f, tail, tail_p, m, d, p, 7);
        check(d[0] == 100 && p[0] == 0.9f, "T1 comes first, with the MTP's probability");
        for (int i = 1; i < 7; ++i) {
            const bool made = i < spec - 1;
            check(d[i] == (made ? 100 + i : 0), "then the block's tokens in order, then token 0");
            check(p[i] == (made ? tail_p[i - 1] : 0.0f), "a proposal nobody made has probability 0");
        }
        check(d[7] == -7 && p[7] == -7.0f, "nothing is written past cap");
    }
    {   // the MTP had no cell left: no proposal at all
        int32_t d[7] = {5, 5, 5, 5, 5, 5, 5};
        float p[7] = {1, 1, 1, 1, 1, 1, 1};
        dmtp_merge(0, 0.0f, nullptr, nullptr, -1, d, p, 7);
        for (int i = 0; i < 7; ++i) check(d[i] == 0 && p[i] == 0.0f, "no proposals: all entries cleared");
        dmtp_merge(3, 0.5f, nullptr, nullptr, 0, d, nullptr, 7);
        check(d[0] == 3 && d[1] == 0, "probabilities are optional");
    }

    // packs: a version 1 reader must never accept a pack whose block needs T1, and a half-written one is refused
    check(dmtp_pack_error(kDf2PackPlain, false, 0) == nullptr, "a plain pack");
    check(dmtp_pack_error(kDf2PackDmtp, true, 3) == nullptr, "a DMTP pack");
    check(dmtp_pack_error(kDf2PackPlain, true, 3) != nullptr && dmtp_pack_error(kDf2PackPlain, false, 3) != nullptr &&
          dmtp_pack_error(kDf2PackPlain, true, 0) != nullptr, "version 1 has no conditioner");
    check(dmtp_pack_error(kDf2PackDmtp, true, 2) != nullptr && dmtp_pack_error(kDf2PackDmtp, true, 0) != nullptr &&
          dmtp_pack_error(kDf2PackDmtp, false, 3) != nullptr, "version 2 has all of it");
    check(dmtp_pack_error(0, false, 0) != nullptr && dmtp_pack_error(3, true, 3) != nullptr, "an unknown version");

    // the switch and the pack agree or the start ends, with the other switch named
    check(dmtp_switch_error(false, false) == nullptr && dmtp_switch_error(true, true) == nullptr, "matching switch and pack");
    const char* plain = dmtp_switch_error(true, false);
    const char* dmtp = dmtp_switch_error(false, true);
    check(plain != nullptr && std::strstr(plain, "--draft dflash2") != nullptr, "a plain pack names --draft dflash2");
    check(dmtp != nullptr && std::strstr(dmtp, "--draft dmtp") != nullptr, "a DMTP pack names --draft dmtp");

    for (int spec = 0; spec <= 20; ++spec) check(dmtp_window_ok(spec) == (spec >= 3 && spec <= 8), "windows of 3 to 8");

    if (fails == 0) std::printf("dflash2_dmtp_test: OK\n");
    return fails == 0 ? 0 : 1;
}
