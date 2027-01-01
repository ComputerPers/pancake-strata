// src/inkling2/hip/ink_hip_splits_rules.h - the host and device rules of STRATA_INK_DEC_SPLITS: how many K/V splits a row's decode attention uses.
// No GPU and no HIP call here: tests/core/ink_hip_splits_rules_test.cpp checks it.
// The idea of more splits for a long context is from maakiopus/Strata 25184b85a and pengin0503/Strata 085f72582; the code is our own.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

namespace strata::inkling2::decsplit {

inline constexpr int kDecSplitsBase = 4;            // the default split count of k3_flash_splitkv_part / _reduce
inline constexpr int kDecSplitsMinCtxDefault = 8192;
inline constexpr int kDecSplitsMaxRows = 64;        // more rows than this keep the default split count (a prefill chunk never comes here)

// Partials per head for a batch of up to B rows: 4 a row, or dec_splits for the first kDecSplitsMaxRows of them, whichever is more.
constexpr unsigned long long part_slots(int B, int dec_splits) noexcept {
    const int rows = B < 4 ? 4 : B, dyn = rows < kDecSplitsMaxRows ? rows : kDecSplitsMaxRows;
    const unsigned long long a = 4ull * static_cast<unsigned>(rows), b = static_cast<unsigned long long>(dec_splits) * static_cast<unsigned>(dyn);
    return a > b ? a : b;
}

// STRATA_INK_DEC_SPLITS value -> split count: 8, 16 and 32 are taken, everything else (unset, 0, 4, 5, -3, text) is the default 4.
inline int dec_splits_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsBase;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000) return kDecSplitsBase;
        n = n * 10 + (*p - '0');
    }
    return (n == 8 || n == 16 || n == 32) ? n : kDecSplitsBase;
}

inline int dec_splits_min_ctx_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsMinCtxDefault;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 100000000) return kDecSplitsMinCtxDefault;
        n = n * 10 + (*p - '0');
    }
    return n;
}

// Splits used by ONE row: a function of the row's own position only (never of the batch), so a row walks its keys the same way in a
// decode step and in a verify batch.  A sliding-window visit (swa_window > 0) always keeps the default 4.
constexpr int dec_splits_eff(int n_cfg, int swa_window, int cur_pos, int min_ctx) noexcept {
    return (n_cfg > kDecSplitsBase && swa_window <= 0 && cur_pos >= min_ctx) ? n_cfg : kDecSplitsBase;
}

// The key range [beg, end) of split `sp` of `n` splits for a row at position cur_pos (the default formula of k3_flash_splitkv_part).
struct SplitRange { int beg; int end; };
constexpr SplitRange dec_split_range(int n, int sp, int swa_window, int cur_pos) noexcept {
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    const int total = cur_pos - k_start + 1;
    const int chunk = (total + n - 1) / n;
    const int beg = k_start + sp * chunk;
    const int e = beg + chunk;
    return SplitRange{beg, (cur_pos + 1 < e) ? (cur_pos + 1) : e};
}

}  // namespace strata::inkling2::decsplit
