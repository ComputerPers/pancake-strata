// src/core/row_stride_test.cpp - STRATA_ROW_PAD's rules (row_stride.hpp): which row spacings are moved, the switch's words, the
// tensor names, and the host-side spreading of rows.  CPU only.
#include "strata/core/row_stride.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
}

int main() {
    // Qwen4-35B-A3B: hyper-connection down 8192 BF16, router 2048 BF16, expert inputs 2048 FP16
    check(row_pad_elems(8192, 2) == 64 && row_pad_elems(2048, 2) == 64, "Qwen4's rows are moved by 128 B");
    // Flash-Next: down 10240 BF16 yes, router 2560 BF16 (5,120 B) no
    check(row_pad_elems(10240, 2) == 64 && row_pad_elems(2560, 2) == 0, "Flash-Next: the down rows only");
    check(row_pad_elems(2304, 1) == 0 && row_pad_elems(1024, 2) == 64 && row_pad_elems(512, 2) == 0 && row_pad_elems(2048, 1) == 128, "other spacings");
    check(row_pad_elems(0, 2) == 0 && row_pad_elems(-2048, 2) == 0 && row_pad_elems(2048, 0) == 0, "nonsense shapes");
    for (int64_t k : {1024, 2048, 4096, 8192, 10240})
        check(row_pad_elems(k + row_pad_elems(k, 2), 2) == 0, "a moved spacing is no multiple any more");

    check(row_pad_parse(nullptr) == 0 && row_pad_parse("") == 0 && row_pad_parse("0") == 0, "off");
    check(row_pad_parse("1") == kRowPadAll && row_pad_parse("all") == kRowPadAll, "every part");
    check(row_pad_parse("hc") == kRowPadHc && row_pad_parse("router,hc") == (kRowPadHc | kRowPadRouter) && row_pad_parse("prompt") == kRowPadPrompt, "parts");
    check(row_pad_parse("2") == -1 && row_pad_parse("hc,") == -1 && row_pad_parse("hc,x") == -1 && row_pad_parse(" hc") == -1, "unknown words are refused");

    std::set<std::string> n;
    row_pad_names(kRowPadHc, 2, n);
    check(n.size() == 4 && n.count("blk.0.hc_attn_down.weight") && n.count("blk.1.hc_ffn_down.weight"), "the down names");
    n.clear();
    row_pad_names(kRowPadRouter, 3, n);
    check(n.size() == 3 && n.count("blk.2.ffn_gate_inp.weight"), "the router names");
    n.clear();
    row_pad_names(kRowPadPrompt, 3, n);
    check(n.empty(), "the prompt part names no tensor");

    const uint64_t rows = 7, row = 2048, stride = row + 128;
    std::vector<uint8_t> b(rows * stride, 0xEE), want(rows * stride, 0);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t j = 0; j < row; ++j) b[r * row + j] = want[r * stride + j] = (uint8_t) (r * 31 + j * 7 + 1);
    spread_rows(b.data(), rows, row, stride);
    check(b == want, "spread_rows: every row at its place, the gaps zero");

    std::printf("row_stride_test: %d failed\n", fails);
    return fails != 0;
}
