// strata/kernels/mmvq_wave_rows.hpp - STRATA_MMVQ_WAVE_ROWS (off by default): rows a wavefront of the wave64 GEMV kernel, by shape.
//
// native_mmvq_wave_kernel (gfx906 builds) can take 1, 2 or 4 output rows a wavefront.  STRATA_MMVQ_WAVE_R sets one number for every
// large matrix; this table sets it for a weight shape and a column count.  A row's arithmetic and its order do not depend on the number,
// so every output keeps its bits.  Values:
//   unset / 0   off
//   1           the built-in table, measured on an MI50 by phoenixclyde (Strata fork, commit 5a76830ebd, MIT)
//   a table     "N_INxN_OUT:r1,r2,...,r8[;N_INxN_OUT:...]", the rows for 1 to 8 columns; 2 and 4 count, anything else is 1
// A shape that is not in the table, and more than 8 columns, keep the rule of STRATA_MMVQ_WAVE_R.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

struct WaveRowsEntry { int n_in, n_out; unsigned char r[8]; };
constexpr int kWaveRowsMax = 64;
struct WaveRowsTable {
    int n = 0, skipped = 0;
    WaveRowsEntry e[kWaveRowsMax] = {};
};

// a cell is above 1 only where it beat one row by 3 % or more there; 4 rows at 6 columns spill the sums (-40 %)
constexpr WaveRowsEntry kWaveRowsGfx906[] = {
    { 2560, 10240, {1, 4, 4, 4, 2, 2, 2, 2}},   // GDN q/k/v
    { 2560,  6144, {1, 2, 2, 2, 2, 2, 2, 2}},   // GDN gate
    { 6144,  2560, {1, 2, 4, 4, 2, 2, 2, 2}},   // GDN and attention output
    { 2560, 12288, {1, 2, 2, 2, 2, 2, 2, 2}},   // attention q
    { 2560,   512, {1, 1, 2, 2, 2, 2, 2, 2}},   // attention k / v
    {10240,   320, {1, 1, 2, 2, 2, 2, 2, 2}},   // hyper-connection down
    {  320, 10240, {1, 2, 2, 2, 2, 1, 2, 1}},   // hyper-connection up
    { 2560,   640, {1, 1, 2, 2, 2, 2, 2, 2}},   // shared expert gate / up
    {  640,  2560, {1, 1, 2, 2, 2, 2, 2, 2}},   // shared expert down
};

inline WaveRowsTable wave_rows_parse(const char* s) {
    WaveRowsTable t;
    if (s == nullptr || s[0] == '\0' || std::strcmp(s, "0") == 0) return t;
    if (std::strcmp(s, "1") == 0) {
        for (const WaveRowsEntry& e : kWaveRowsGfx906) t.e[t.n++] = e;
        return t;
    }
    for (const char* p = s; *p != '\0';) {
        while (*p == ';' || *p == ' ') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        WaveRowsEntry e{0, 0, {1, 1, 1, 1, 1, 1, 1, 1}};
        const long ni = std::strtol(p, &end, 10);
        bool ok = end != p && *end == 'x' && ni > 0 && ni <= 1 << 24;
        long no = 0;
        if (ok) {
            p = end + 1;
            no = std::strtol(p, &end, 10);
            ok = end != p && *end == ':' && no > 0 && no <= 1 << 24;
        }
        if (ok) {
            p = end + 1;
            for (int c = 0; c < 8; ++c) {
                const long r = std::strtol(p, &end, 10);
                if (end == p) break;
                e.r[c] = (unsigned char) (r == 2 || r == 4 ? r : 1);
                p = end;
                if (*p != ',') break;
                ++p;
            }
        }
        if (ok && t.n < kWaveRowsMax) {
            e.n_in = (int) ni;
            e.n_out = (int) no;
            t.e[t.n++] = e;
        } else {
            ++t.skipped;
        }
        while (*p != '\0' && *p != ';') ++p;
    }
    return t;
}

/// rows a wavefront for this call: 1, 2 or 4; 0 = not in the table
inline int wave_rows_for(const WaveRowsTable& t, int ncols, int n_in, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    for (int i = 0; i < t.n; ++i)
        if (t.e[i].n_in == n_in && t.e[i].n_out == n_out) return t.e[i].r[ncols - 1];
    return 0;
}

inline const WaveRowsTable& wave_rows_table() {
    static const WaveRowsTable t = [] {
        const char* v = std::getenv("STRATA_MMVQ_WAVE_ROWS");
        const WaveRowsTable w = wave_rows_parse(v);
        if (w.n + w.skipped > 0)
            std::fprintf(stderr, "strata: STRATA_MMVQ_WAVE_ROWS=%s: rows a wavefront by shape for the wave64 GEMV kernel, %d shapes%s (the same bits)\n",
                         std::strcmp(v, "1") == 0 ? "1" : "<table>", w.n, w.skipped > 0 ? ", unreadable entries skipped" : "");
        return w;
    }();
    return t;
}

}  // namespace strata::kernels
