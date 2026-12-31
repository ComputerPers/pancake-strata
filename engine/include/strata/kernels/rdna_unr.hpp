// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/kernels/rdna_unr.hpp - STRATA_RDNA_UNR (default off): how often the super-block loop of the RDNA dense decode GEMVs
// (rdna_mmvq.cu: rdna_q6k_kernel, rdna_kq_kernel) is unrolled.
//
// The tree's counts are 5 for 1..2 columns, 3 for 3..4 and 2 for 5..8 (IQ3_S: always 2).  A 2048-wide matrix has 8 super-blocks a row, so 5 and 3
// leave a remainder loop.  STRATA_RDNA_UNR=1 takes the count that was fastest per format and column count in a microbenchmark on an RX 7900 XT
// (rdna_unr_parity --time); STRATA_RDNA_UNR=2 takes 2 everywhere.
// The loop is one FMA chain a column, `acc[c] = fmaf(..., acc[c])`, and `#pragma unroll N` copies its body without reordering the chain, so every
// output is meant to be bitwise the default's (test rdna_unr_parity compares the bytes on the card).
// Plain constexpr host code: the counts are template arguments, never evaluated on the device.
#pragma once

namespace strata::kernels {

/// The count without the switch.  fmt: the ggml type (12 Q4_K, 13 Q5_K, 14 Q6_K, 21 IQ3_S, 23 IQ4_XS); nc: columns of the launch, 1..8.
constexpr int rdna_unr_default(int fmt, int nc) { return fmt == 21 ? 2 : nc <= 2 ? 5 : nc <= 4 ? 3 : 2; }

/// STRATA_RDNA_UNR=1.  Measured: Q6_K and IQ4_XS and IQ3_S at 1, 2, 4 and 6 columns, Q4_K and Q5_K at 4 and 6.  Q4_K / Q5_K at 1..2 columns and
/// the odd column counts follow their neighbours and are not measured.
constexpr int rdna_unr_tuned(int fmt, int nc) {
    if (fmt == 14) return nc <= 4 ? 4 : 2;
    if (fmt == 21) return nc == 1 ? 4 : 2;
    return nc <= 2 ? 4 : 2;
}

/// The count a launch uses.  mode: 0 = off, 1 = tuned, 2 = always 2.  Rows of fewer than 1024 values (under 4 super-blocks) take 2 in both modes.
constexpr int rdna_unr_pick(int fmt, int nc, int n_in, int mode) {
    if (mode == 1) return n_in < 1024 ? 2 : rdna_unr_tuned(fmt, nc);
    return mode == 2 ? 2 : rdna_unr_default(fmt, nc);
}

/// Test hook (rdna_unr_parity): replaces STRATA_RDNA_UNR for the process; -1 = the environment again.  Does nothing where the kernels are not built.
void rdna_unr_test_mode(int mode);

}  // namespace strata::kernels
