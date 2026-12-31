// src/kernels/mmvq_wave_rows_test.cpp - the table of STRATA_MMVQ_WAVE_ROWS: values, lookups and unreadable entries (host only).
#include "strata/kernels/mmvq_wave_rows.hpp"

using namespace strata::kernels;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAILED: %s\n", what); ++fails; }
}

int main() {
    check(wave_rows_parse(nullptr).n == 0 && wave_rows_parse("").n == 0 && wave_rows_parse("0").n == 0, "unset, empty and 0 are off");
    const WaveRowsTable b = wave_rows_parse("1");
    check(b.n == 9 && b.skipped == 0, "1 is the built-in table");
    check(wave_rows_for(b, 1, 2560, 10240) == 1 && wave_rows_for(b, 3, 2560, 10240) == 4 && wave_rows_for(b, 8, 2560, 10240) == 2, "cells of a built-in shape");
    check(wave_rows_for(b, 3, 2560, 151936) == 0 && wave_rows_for(b, 9, 2560, 10240) == 0 && wave_rows_for(b, 0, 2560, 10240) == 0, "outside the table");
    for (int i = 0; i < b.n; ++i)
        for (int c = 1; c <= 8; ++c) {
            const int r = wave_rows_for(b, c, b.e[i].n_in, b.e[i].n_out);
            check((r == 1 || r == 2 || r == 4) && (r < 4 || c <= 4), "a built-in cell is 1, 2 or 4, and 4 only up to 4 columns");
        }
    const WaveRowsTable t = wave_rows_parse("2560x10240:1,4,4 ;6144x2560:2,3,0,-4,4;");
    check(t.n == 2 && t.skipped == 0, "two entries");
    check(wave_rows_for(t, 2, 2560, 10240) == 4 && wave_rows_for(t, 4, 2560, 10240) == 1, "missing columns take one row");
    check(wave_rows_for(t, 1, 6144, 2560) == 2 && wave_rows_for(t, 2, 6144, 2560) == 1 && wave_rows_for(t, 4, 6144, 2560) == 1 && wave_rows_for(t, 5, 6144, 2560) == 4,
          "only 2 and 4 count");
    const WaveRowsTable bad = wave_rows_parse("x;2560:2;-5x7:2;99999999999x2:2;640x2560:2,2");
    check(bad.n == 1 && bad.skipped == 4 && wave_rows_for(bad, 2, 640, 2560) == 2, "unreadable entries are skipped");
    char many[2048] = "";
    for (int i = 0; i < kWaveRowsMax + 3; ++i) std::snprintf(many + std::strlen(many), sizeof many - std::strlen(many), "%dx32:2;", 32 * (i + 1));
    const WaveRowsTable full = wave_rows_parse(many);
    check(full.n == kWaveRowsMax && full.skipped == 3, "a full table takes no more");
    std::printf("mmvq_wave_rows_test: %s\n", fails == 0 ? "ok" : "FAILED");
    return fails == 0 ? 0 : 1;
}
