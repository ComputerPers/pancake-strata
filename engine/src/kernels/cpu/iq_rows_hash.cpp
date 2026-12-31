// src/kernels/cpu/iq_rows_hash.cpp - the build options of iq_avx2.cpp that must not move a bit (STRATA_CPU_UNROLL_HINTS: unroll hints on the
// accumulator-indexed loops; STRATA_CPU_GRID_GPR: the grid indices through two general registers).  Prints one FNV-1a hash per (function, ggml type, variant, token count, row range) of the AVX2 i-quant rows on
// seeded random blocks and activations.  CMake builds it twice, with iq_avx2.cpp as the default build has it (iq_rows_hash) and with every
// such option on (iq_rows_hash_opts); ctest writes the first one's lines to a file and checks the second one's against them.
//
//     iq_rows_hash [--write FILE | --check FILE]
//
// Covered: iq256_rows, iq256_gu_rows (the main engine's rows), iq256x_rows (ggml's float order) and iq256_gu_rows_exact_one, every variant this
// CPU runs (gather, AVX-VNNI), IQ2_XXS IQ2_XS IQ3_XXS IQ3_S IQ2_S IQ4_XS IQ1_M, 1..8 tokens, whole rows and a row range off the vector
// boundaries.  SKIP (77) without AVX2.  No model, no GPU, no ggml.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kMaxT = 8;
constexpr int kRows = 40;
constexpr size_t kActBytes = 4 + 256 + 32;   // a Q8_K block: d, qs[256], bsums[16]

/// bytes of one 256-value block, and where its fp16 scale is (IQ1_M keeps it in the top nibbles of its scale words: random bits do there)
struct Fmt { int type, block; bool front_scale; };
constexpr Fmt kFmts[] = {{16, 66, true}, {17, 74, true}, {18, 98, true}, {21, 110, true}, {22, 82, true}, {23, 136, true}, {29, 56, false}};

uint64_t mix(uint64_t& s) {   // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// random bytes, then a finite fp16 scale of about 2^-11 .. 2^-8 at the front of a block (IQ1_M: a finite exponent in its last nibble)
void fill_blocks(std::vector<uint8_t>& p, const Fmt& f, uint64_t& seed) {
    for (size_t i = 0; i < p.size(); i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p.data() + i, &v, std::min<size_t>(8, p.size() - i));
    }
    for (size_t o = 0; o + (size_t) f.block <= p.size(); o += (size_t) f.block) {
        const uint64_t v = mix(seed);
        if (f.front_scale) {
            const uint16_t h = (uint16_t) (((v >> 20) & 1) << 15 | (4 + (v >> 10) % 4) << 10 | (v & 0x3ff));
            std::memcpy(p.data() + o, &h, 2);
        } else {
            p[o + 55] = (uint8_t) ((p[o + 55] & 0x0f) | 0x10);   // the scale's top nibble: sign +, exponent 4..7
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string write_to, check_from;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--write" && i + 1 < argc) write_to = argv[++i];
        else if (std::string(argv[i]) == "--check" && i + 1 < argc) check_from = argv[++i];
        else { std::fprintf(stderr, "usage: iq_rows_hash [--write FILE | --check FILE]\n"); return 2; }
    }
    if (!cpu::cpu_avx2_ok()) { std::printf("SKIP: no AVX2\n"); return 77; }
    std::vector<std::string> lines;
    const int variants = cpu::iq256_variants();
    uint64_t seed = 0xC0FFEE1234ull;
    size_t odd = 0;   // a value that is not finite, or a whole output of one value, would prove nothing
    for (const int n : {2560, 512}) {
        // activations: kMaxT tokens, quantized as the engine does (q8k_quant_avx2)
        std::vector<uint8_t> act((size_t) kMaxT * (size_t) (n / 256) * kActBytes);
        std::mt19937 rng(7u + (unsigned) n);
        std::vector<float> x((size_t) n);
        const void* ap[kMaxT];
        for (int t = 0; t < kMaxT; ++t) {
            for (auto& v : x) v = ((float) (rng() >> 8) / 8388608.f - 1.f) * (1.f + (float) (rng() & 3));
            uint8_t* y = act.data() + (size_t) t * (size_t) (n / 256) * kActBytes;
            cpu::q8k_quant_avx2(x.data(), y, n);
            ap[t] = y;
        }
        for (const Fmt& f : kFmts) {
            const int type = f.type;
            const bool main_ok = cpu::iq256_supported(type), ex_ok = cpu::iq256x_supported(type);
            if (!main_ok && !ex_ok) continue;
            const size_t rb = (size_t) (n / 256) * (size_t) f.block;
            std::vector<uint8_t> blob(2 * (size_t) kRows * rb);
            fill_blocks(blob, f, seed);
            const int ranges[2][2] = {{0, kRows}, {3, kRows - 2}};
            for (int nt = 1; nt <= kMaxT; ++nt)
                for (const auto& rg : ranges) {
                    const int r0 = rg[0], r1 = rg[1];
                    std::vector<float> o((size_t) nt * kRows, 0.f);
                    float* op[kMaxT];
                    for (int t = 0; t < nt; ++t) op[t] = o.data() + (size_t) t * kRows;
                    auto line = [&](const char* fn, int v) {
                        char b[160];
                        std::snprintf(b, sizeof b, "%s type=%d n=%d v=%d nt=%d rows=%d..%d %016llx", fn, type, n, v, nt, r0, r1,
                                      (unsigned long long) fnv(o.data(), o.size()));
                        lines.push_back(b);
                        bool same = true;
                        for (int r = r0; r < r1; ++r) {
                            same = same && o[(size_t) r] == o[(size_t) r0];
                            if (!(o[(size_t) r] - o[(size_t) r] == 0.f)) { ++odd; break; }
                        }
                        if (same) ++odd;
                        std::fill(o.begin(), o.end(), 0.f);
                    };
                    for (int s = 0; s <= variants; ++s) {
                        if ((s & ~variants) != 0 || !main_ok) continue;
                        cpu::iq256_rows_v(s, type, blob.data(), rb, n, ap, nt, op, r0, r1);
                        line("rows", s);
                        cpu::iq256_gu_rows_v(s, type, blob.data(), rb, (size_t) kRows * rb, n, ap, nt, op, r0, r1);
                        line("gu", s);
                    }
                    if (ex_ok) {   // the DeepSeek lane's rows (no variant argument)
                        cpu::iq256x_rows(type, blob.data(), rb, n, ap, nt, op, r0, r1);
                        line("rowsx", 0);
                    }
                    if (nt == 1 && (type == 16 || type == 17 || type == 18 || type == 21 || type == 22)) {
                        cpu::iq256_gu_rows_exact_one(type, blob.data(), rb, (size_t) kRows * rb, n, ap[0], op[0], r0, r1);
                        line("one", 0);
                    }
                }
        }
    }
    std::printf("iq_rows_hash: %zu lines, %zu outputs not usable\n", lines.size(), odd);
    if (odd != 0 || lines.empty()) return 1;
    if (!write_to.empty()) {
        std::ofstream f(write_to);
        for (const auto& l : lines) f << l << "\n";
        if (!f.good()) { std::printf("iq_rows_hash: cannot write %s\n", write_to.c_str()); return 1; }
    }
    if (!check_from.empty()) {
        std::ifstream f(check_from);
        std::string s;
        size_t i = 0, bad = 0;
        while (std::getline(f, s)) {
            if (i >= lines.size() || lines[i] != s) { if (bad++ < 5) std::printf("DIFF line %zu: want '%s'\n", i, s.c_str()); }
            ++i;
        }
        if (i != lines.size()) { std::printf("DIFF: %zu lines in the file, %zu now\n", i, lines.size()); ++bad; }
        if (bad == 0) std::printf("iq_rows_hash: every line equal\n");
        else std::printf("iq_rows_hash: %zu DIFFERENCES\n", bad);
        return bad == 0 ? 0 : 1;
    }
    return 0;
}
