// DMTP: a DFlash2 block that starts from the MTP's token (Shen and Huang, arXiv:2611.37561).  The host-only rules of the round, shared by the drafter,
// the program and the tests; the forward pass is Dflash2Drafter::draft_dmtp (dflash2.hpp).
//
// A plain DFlash2 block is [A, MASK x7]: A is the last committed token and rows 1..7 propose T1..T7.  A DMTP block is [A, T1, MASK x6]: the target's own MTP
// proposes T1 first, T1's embedding row gets a trained residual made from that embedding and from the row the MTP's head read
// (E(T1) + W [norm1(E(T1)); norm2(h_MTP)]), and rows 2..7 propose T2..T7.  So a round still proposes 7 tokens: T1 from the MTP, 6 from the block.
#pragma once

#include <cstdint>

namespace strata::core {

inline constexpr int kDmtpBlockRows = 8;      ///< Dflash2Drafter::kRows
inline constexpr int kDmtpKnownRows = 2;      ///< the block rows that hold a known token: the anchor and T1
inline constexpr uint32_t kDf2PackPlain = 1;  ///< DF2P version of a DFlash2 pack
inline constexpr uint32_t kDf2PackDmtp = 2;   ///< DF2P version of a DMTP pack: every reader that does not know the conditioner refuses the file

/// The block's token rows.
inline constexpr void dmtp_block_tokens(int32_t anchor, int32_t t1, int32_t mask, int32_t* out) {
    out[0] = anchor;
    out[1] = t1;
    for (int i = kDmtpKnownRows; i < kDmtpBlockRows; ++i) out[i] = mask;
}

/// How many block rows the head and the selector run for when a window can use `n_drafts` proposals (T1 is the MTP's): rows 2 .. n_drafts.
inline constexpr int dmtp_tail_rows(int n_drafts) {
    const int most = kDmtpBlockRows - kDmtpKnownRows;
    const int n = n_drafts - 1;
    return n < 0 ? 0 : n > most ? most : n;
}

/// The round's proposals in window order: T1, then the block's.  `cap` entries are written; those past the proposals are token 0 with probability 0.
inline constexpr void dmtp_merge(int32_t t1, float p1, const int32_t* tail, const float* tail_p, int n_tail, int32_t* drafts, float* probs, int cap) {
    for (int i = 0; i < cap; ++i) {
        const bool made = i <= n_tail;
        drafts[i] = !made ? 0 : i == 0 ? t1 : tail[i - 1];
        if (probs != nullptr) probs[i] = !made ? 0.0f : i == 0 ? p1 : tail_p[i - 1];
    }
}

/// What is wrong with a pack's version, its `cfg dmtp` key and its conditioner tensors (0..3 found), or nullptr.
inline constexpr const char* dmtp_pack_error(uint32_t version, bool cfg_dmtp, int conditioner_tensors) {
    if (version != kDf2PackPlain && version != kDf2PackDmtp) return "unknown DF2P version";
    if (version == kDf2PackPlain && (cfg_dmtp || conditioner_tensors != 0)) return "a version 1 pack with a DMTP conditioner (pack it again)";
    if (version == kDf2PackDmtp && (!cfg_dmtp || conditioner_tensors != 3)) return "a version 2 pack without a whole DMTP conditioner";
    return nullptr;
}

/// `--draft dmtp` and the pack must agree: each kind of drafter was trained for its own block.  nullptr when they do.
inline constexpr const char* dmtp_switch_error(bool want_dmtp, bool pack_dmtp) {
    if (want_dmtp && !pack_dmtp) return "--draft dmtp needs a DMTP pack; this one is a plain DFlash2 pack (use --draft dflash2)";
    if (!want_dmtp && pack_dmtp) return "this is a DMTP pack: its block starts from the MTP's token (use --draft dmtp with --mtp)";
    return nullptr;
}

/// The smallest and the widest verify window of `--draft dmtp`: under 3 rows the block has nothing to propose, over 8 there is no second block.
inline constexpr bool dmtp_window_ok(int spec) { return spec >= 3 && spec <= kDmtpBlockRows; }

}  // namespace strata::core
