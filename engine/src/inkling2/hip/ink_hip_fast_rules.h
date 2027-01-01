// src/inkling2/hip/ink_hip_fast_rules.h - STRATA_INK_GFX11_FAST taken apart: the five parts of the fast set as bits, and how the switches select them.
// No GPU and no HIP call here: tests/core/ink_hip_fast_rules_test.cpp checks it.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

namespace strata::inkling2::fastset {

// STRATA_INK_GFX11_FAST=1 is all five; STRATA_INK_FAST_<NAME>=1 is one of them.  No kernel differs between the two: only the host conditions are split.
//   1  CHUNK        prefill chunk of STRATA_INK_GFX11_CHUNK rows (default 2048) and the dispatch guard's cap set to it: the shipped kernels, bigger batches
//   2  ATTN_SWA     sliding-window visits of a contiguous single-slot prefill batch of 64 rows or more: fp16 WMMA flash kernel, fixed ring (window + 64)
//   4  ATTN_GLOBAL  global visits of the same batches through the same fp16 kernel
//   8  LOOPCTRL     the 3 attention loop controllers and the post-norm in one launch, for batches of 16 rows or fewer (decode step, verify window)
//   16 FLUSH        the periodic stream flush of a prefill batch is an event record and query, not a synchronise
inline constexpr unsigned kChunk = 1u, kAttnSwa = 2u, kAttnGlobal = 4u, kLoopCtrl = 8u, kFlush = 16u, kAll = 31u;

// "1" switches a flag on; unset, empty or anything else leaves it off.
inline bool flag_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// The bit set of the six switches' values: the bundle is every bit, the others add to it nothing.
inline unsigned fast_bits(const char* bundle, const char* chunk, const char* swa, const char* global, const char* ctrl, const char* flush) noexcept {
    if (flag_on(bundle)) return kAll;
    return (flag_on(chunk) ? kChunk : 0u) | (flag_on(swa) ? kAttnSwa : 0u) | (flag_on(global) ? kAttnGlobal : 0u) |
           (flag_on(ctrl) ? kLoopCtrl : 0u) | (flag_on(flush) ? kFlush : 0u);
}

// Only the flush leaves every output bit as it was: fp16 operands (attention), another reduction order (loop controllers), other batch sizes (chunk).
constexpr bool fast_bits_exact(unsigned bits) noexcept { return (bits & ~kFlush) == 0u; }

}  // namespace strata::inkling2::fastset
