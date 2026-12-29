// include/strata/core/row_stride.hpp - STRATA_ROW_PAD: matrix rows a multiple of 2 KiB apart, moved off that spacing.
//
// On gfx11 (RDNA3 / RDNA3.5) rows whose spacing is a multiple of 2,048 bytes and that are read together land on the same
// L2 / Infinity Cache channels.  One cache line (128 B) more per row spreads them.  The values and their order do not
// change, only where a row starts, so every result keeps its bits.
// The rule and the numbers are vLLM's (#55090, #56301), SGLang's (#46327) and llama.cpp's (#26621, open); no code was taken.
//
// Which rows of ours have the spacing (Qwen4-35B-A3B, n_embd 2048, hc 4 / Flash-Next, n_embd 2560, hc 4):
//   hyper-connection down, BF16         16,384 B / 20,480 B   yes / yes
//   router, BF16                         4,096 B /  5,120 B   yes / no (every second row only: the rule leaves it)
//   FP16 activations of the experts      4,096 B /  5,120 B   yes / no
//   q8_1 activations of the experts      2,304 B /  2,880 B   no
//   hyper-connection down, Q8_0          8,704 B / 10,880 B   no
//
// Pure rules, no GPU call: row_stride_test.cpp runs them on the CPU.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>

namespace strata::core {

inline constexpr int64_t kRowAliasBytes = 2048;   ///< a row spacing that is a multiple of this is moved
inline constexpr int64_t kRowPadBytes = 128;      ///< by one cache line

/// Elements to add to a row of `k` elements of `elem_bytes` each; 0 when the spacing is fine as it is.
constexpr int64_t row_pad_elems(int64_t k, int64_t elem_bytes) {
    return k > 0 && elem_bytes > 0 && (k * elem_bytes) % kRowAliasBytes == 0 ? kRowPadBytes / elem_bytes : 0;
}

/// The parts of STRATA_ROW_PAD, as bits.
enum RowPadPart : int {
    kRowPadHc = 1,       ///< "hc": the BF16 hyper-connection down rows of the layers (decode)
    kRowPadRouter = 2,   ///< "router": the BF16 router rows (decode)
    kRowPadPrompt = 4,   ///< "prompt": the FP16 activations native_h11p_kernel reads (prompt experts)
    kRowPadAll = 7,
};

/// "1" or "all": every part.  A comma list of the names above: those.  Unset, empty, "0" or an unknown name: -1 for the
/// unknown name (the caller says so and pads nothing), else 0.
inline int row_pad_parse(const char* text) {
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "0") == 0) return 0;
    if (std::strcmp(text, "1") == 0 || std::strcmp(text, "all") == 0) return kRowPadAll;
    int parts = 0;
    for (const char* p = text;;) {
        const char* e = std::strchr(p, ',');
        const std::string name(p, e != nullptr ? (size_t) (e - p) : std::strlen(p));
        if (name == "hc") parts |= kRowPadHc;
        else if (name == "router") parts |= kRowPadRouter;
        else if (name == "prompt") parts |= kRowPadPrompt;
        else return -1;
        if (e == nullptr) return parts;
        p = e + 1;
    }
}

/// The names of the pack's tensors the two weight parts ask for (the loader still applies row_pad_elems to each).
inline void row_pad_names(int parts, int64_t n_layers, std::set<std::string>& out) {
    for (int64_t l = 0; l < n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        if (parts & kRowPadHc) { out.insert(blk + "hc_attn_down.weight"); out.insert(blk + "hc_ffn_down.weight"); }
        if (parts & kRowPadRouter) out.insert(blk + "ffn_gate_inp.weight");
    }
}

/// `rows` rows of `row_bytes` at the start of `buf`, moved in place to `stride` bytes apart; the gaps become zero.
/// `buf` holds rows * stride bytes.
inline void spread_rows(uint8_t* buf, uint64_t rows, uint64_t row_bytes, uint64_t stride) {
    for (uint64_t r = rows; r-- > 0;) {   // the last row first: its new place is behind every row not moved yet
        std::memmove(buf + r * stride, buf + r * row_bytes, (size_t) row_bytes);
        std::memset(buf + r * stride + row_bytes, 0, (size_t) (stride - row_bytes));
    }
}

}  // namespace strata::core
