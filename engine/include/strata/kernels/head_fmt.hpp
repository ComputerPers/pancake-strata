// include/strata/kernels/head_fmt.hpp - output head kernels per weight format, NVIDIA builds only (STRATA_HAVE_Q5K_HEAD), for
// STRATA_Q5K_HEAD=1 (the verify window's head) and STRATA_MTP_PROXY=1 (the MTP draft head).  Formats: Q5_K, whose kernels are basalt's
// (q5k_head.hpp), and IQ4_XS, Q6_K, Q4_K on the same design (head_fmt.cu).
//
//   gemv         the head product for 1..8 columns: one warp a row, which holds what native_mmvq's four warps of the one-column kernel do
//                (lane L stands for its threads L, L + 32, L + 64, L + 96, whose sums it keeps apart and adds in the same order before the
//                same xor tree), and the columns' activations read once a block into shared memory.  The bits are the one-column kernel's
//   proxy_*      the draft head's greedy pick in two stages from a 2-bit copy of its rows: every row scored from the copy, the rows
//                near the best scored again exactly (the gemv's arithmetic), the exact best is the pick
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct HeadFmt {
    int type;   // the ggml type of the rows
    /// y[j * n_out + r] = row r . column j.  False, nothing launched: n_in is no multiple of 256 or over 8192, or more than 8 columns
    bool (*gemv)(const void* rows, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
    /// The copy is for rows of 2560 weights: bytes for n_cap rows, the scratch (zeroed once), and rows [row0, row0 + n) into the copy
    size_t (*proxy_bytes)(int64_t n_cap);
    size_t (*proxy_scratch_bytes)(int64_t n_cap);
    void (*proxy_pack)(const void* rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream);
    /// The argmax of rows [0, n_rows) through `map` (a negative entry skips its row) and its softmax probability, one column
    bool (*proxy_top1)(const void* proxy, const void* rows, const void* x_q8_1, int n_rows, int64_t n_cap, const int32_t* map, int* out_id,
                       float* out_prob, void* scratch, void* stream);
};
/// The kernels of a head format: ggml types 13 (Q5_K), 23 (IQ4_XS), 14 (Q6_K), 12 (Q4_K); nullptr for another type
const HeadFmt* head_fmt(int ggml_type);

}  // namespace strata::kernels
