// src/kernels/cpu/iq_avx2_gemm_parity.cpp - the packed GEMM rows of IQ4_XS and IQ2_XS experts (iq_avx2_gemm.inl) bit for bit
// against the rows they stand in for, and their speed.  No GPU, no model: random blocks and random activations.
//
//     iq_avx2_gemm_parity
//         1..33 and 64 tokens, whole and partial row ranges, four row lengths: each token's rows against iq256_rows /
//         iq256_gu_rows for that token alone, and in ggml's order against ggml-cpu's vec_dot; the largest values both
//         sides can hold (nothing may saturate); and what the engine's dispatch returns (native_gu_rows, native_down_rows
//         and the window-invariant pair, 1..8 tokens; run it with STRATA_IQ256_GEMM set and unset).
//     iq_avx2_gemm_parity --bench [--nt 1,4,8,32] [--threads 1,16] [--mb 512] [--hot K] [--reps 2] [--pairs iq4_xs/q4_K,iq2_xs/q2_0]
//         ms per expert and thread: "engine" is what the pool calls today, jobs of at most 8 tokens; "gemm" one call for all the
//         tokens; "wide" (IQ2_XS) the DeepSeek lane's many-token rows (iq256x_rows).  Every thread walks its own experts, --mb
//         in all, so the weights stream from DRAM; --hot K: K experts a thread, over and over (from the caches).  One pass
//         of every setup is thrown away, then --reps passes are printed one by one.  The outputs are compared as well.
//         Down rows of another format are the engine's in both ("expert" is then what the gate/up rows are worth of a whole one).
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

namespace {

uint64_t mix(uint64_t& s) {   // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

const ggml_type_traits_cpu* traits_cpu(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }
const char* type_name(int type) { return ggml_type_name((ggml_type) type); }

// random bytes, then a sane fp16 scale at the front of every block (each format here starts its block with it)
void fill_blocks(uint8_t* p, size_t bytes, int type, uint64_t& seed) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        const ggml_fp16_t h = ggml_fp32_to_fp16((0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f);
        std::memcpy(p + o, &h, 2);
        if (type == GGML_TYPE_Q4_K) std::memcpy(p + o + 2, &h, 2);   // (its second scale)
    }
}

// `count` Q8_K activations of n values
struct Acts {
    std::vector<uint8_t> mem;
    std::vector<const void*> p;
    Acts(int n, int count, unsigned seed, float sd = 1.f) {
        const size_t b = ggml_row_size(GGML_TYPE_Q8_K, n);
        mem.resize((size_t) count * b);
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, sd);
        std::vector<float> x((size_t) n);
        for (int t = 0; t < count; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::q8k_quant_avx2(x.data(), mem.data() + (size_t) t * b, n);
            p.push_back(mem.data() + (size_t) t * b);
        }
    }
};

struct Out {   // nt x rows floats, with the pointers the kernels take
    std::vector<float> v;
    std::vector<float*> p;
    Out(int nt, int rows) : v((size_t) nt * rows, -1.f) { for (int t = 0; t < nt; ++t) p.push_back(&v[(size_t) t * rows]); }
};

size_t differ(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}

constexpr int kMaxT = 64;
const std::vector<int>& widths() {
    static const std::vector<int> v = [] { std::vector<int> w; for (int t = 1; t <= 33; ++t) w.push_back(t); w.push_back(64); return w; }();
    return v;
}

int check_rows(int type, int n) {
    constexpr int R = 75;   // more than two panels of rows, and not a whole number of them
    const size_t rb = ggml_row_size((ggml_type) type, n);
    std::vector<uint8_t> w((size_t) 2 * R * rb);   // R gate rows, R up rows
    uint64_t seed = 0x6e330000ull + (uint64_t) type * 4096 + (uint64_t) n;
    fill_blocks(w.data(), w.size(), type, seed);
    const Acts a(n, kMaxT, 1000u + (unsigned) (type + n));
    Out one(kMaxT, R), one_ff(kMaxT, R), dot(kMaxT, R), dot_ff(kMaxT, R);
    double num = 0, den = 0;
    for (int t = 0; t < kMaxT; ++t) {
        cpu::iq256_rows_v(0, type, w.data(), rb, n, &a.p[(size_t) t], 1, &one.p[(size_t) t], 0, R);
        cpu::iq256_gu_rows_v(0, type, w.data(), rb, (size_t) R * rb, n, &a.p[(size_t) t], 1, &one_ff.p[(size_t) t], 0, R);
        for (int r = 0; r < R; ++r) {
            float g = 0.f, u = 0.f;
            traits_cpu(type)->vec_dot(n, &g, 0, w.data() + (size_t) r * rb, 0, a.p[(size_t) t], 0, 1);
            traits_cpu(type)->vec_dot(n, &u, 0, w.data() + (size_t) (R + r) * rb, 0, a.p[(size_t) t], 0, 1);
            dot.p[(size_t) t][r] = g;
            dot_ff.p[(size_t) t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
    size_t bad[2] = {0, 0}, spill = 0, values = 0;
    for (const int nt : widths())
        for (const auto& [r0, r1] : std::vector<std::pair<int, int>>{{0, R}, {5, 42}, {R - 1, R}})
            for (int order = 0; order < 2; ++order) {
                Out d(nt, R), f(nt, R);
                cpu::iq256_gemm_rows(type, order != 0, w.data(), rb, n, a.p.data(), nt, d.p.data(), r0, r1);
                cpu::iq256_gemm_gu_rows(type, order != 0, w.data(), rb, (size_t) R * rb, n, a.p.data(), nt, f.p.data(), r0, r1);
                for (int t = 0; t < nt; ++t) {
                    const size_t len = (size_t) (r1 - r0);
                    bad[order] += differ(d.p[(size_t) t] + r0, (order ? dot : one).p[(size_t) t] + r0, len);
                    bad[order] += differ(f.p[(size_t) t] + r0, (order ? dot_ff : one_ff).p[(size_t) t] + r0, len);
                    values += 2 * len;
                    for (int r = 0; r < R; ++r) {
                        if (r < r0 || r >= r1) spill += (d.p[(size_t) t][r] != -1.f) + (f.p[(size_t) t][r] != -1.f);
                        else if (order == 0) {
                            num = std::max(num, std::fabs((double) d.p[(size_t) t][r] - dot.p[(size_t) t][r]));
                            den = std::max(den, std::fabs((double) dot.p[(size_t) t][r]));
                        }
                    }
                }
            }
    std::printf("  %-7s n %4d: %zu values; differ from iq256_rows: %zu bits-unequal, from ggml's dot (its order): %zu; "
                "outside the rows: %zu; largest error of the engine's order against ggml's dot: %.1e of the largest value\n",
                type_name(type), n, values, bad[0], bad[1], spill, num / (den + 1e-30));
#if defined(STRATA_TEST_GGML_WITHOUT_AVX2)
    bad[1] = 0;   // an older-CPU build (STRATA_ISA_FLOOR): ggml-cpu has no AVX2/FMA there and rounds its dot differently
#endif
    return bad[0] + bad[1] + spill == 0 ? 0 : 1;
}

// The largest products: every weight at its largest magnitude and scale, every activation at +-127 (and -128, which only a
// degenerate block holds) with the sign that makes all products of a pair add up.  Against an integer reference in double.
int check_extremes(int type) {
    constexpr int n = 512;
    const size_t bs = ggml_type_size((ggml_type) type);
    std::vector<uint8_t> w(2 * bs, 0);
    const ggml_fp16_t one = ggml_fp32_to_fp16(1.f);
    for (int b = 0; b < 2; ++b) {
        uint8_t* p = &w[(size_t) b * bs];
        std::memcpy(p, &one, 2);
        if (type == 17) {
            for (int k = 0; k < 32; ++k) { p[2 + 2 * k] = 0xFF; p[3 + 2 * k] = b ? 0xFF : 0x01; }   // grid entry 511, all signs set or none
            std::memset(p + 66, 0xFF, 8);                                                           // scale 31
        }   // IQ4_XS: index 0 everywhere = -127, sub-scale 0 - 32
    }
    std::vector<float> x((size_t) n);
    traits_cpu(type);   // (the weights as ggml dequantizes them)
    ggml_get_type_traits((ggml_type) type)->to_float(w.data(), x.data(), n);
    float biggest = 0.f;
    for (const float v : x) biggest = std::max(biggest, std::fabs(v));
    int failures = 0;
    for (const int mag : {127, 128})
        for (const int dir : {1, -1}) {
            std::vector<uint8_t> act(ggml_row_size(GGML_TYPE_Q8_K, n), 0);
            double want = 0;
            for (int b = 0; b < 2; ++b) {
                uint8_t* y = &act[(size_t) b * (act.size() / 2)];
                const float d = 1.f;
                std::memcpy(y, &d, 4);
                for (int i = 0; i < 256; ++i) {
                    const float wv = x[(size_t) (256 * b + i)];
                    const int q = std::clamp((wv * (float) dir > 0 ? 1 : -1) * mag, -128, 127);
                    ((int8_t*) y)[4 + i] = (int8_t) q;
                    want += (double) wv * q;
                }
            }
            for (const int nt : {1, 8, 19}) {
                const std::vector<const void*> ap((size_t) nt, act.data());
                Out o(nt, 1), e(1, 1);
                for (int order = 0; order < 2; ++order) {
                    cpu::iq256_gemm_rows(type, order != 0, w.data(), 2 * bs, n, ap.data(), nt, o.p.data(), 0, 1);
                    cpu::iq256_rows_v(0, type, w.data(), 2 * bs, n, ap.data(), 1, e.p.data(), 0, 1);
                    for (int t = 0; t < nt; ++t) {
                        const double err = std::fabs(o.p[(size_t) t][0] - want) / std::fabs(want);
                        // -128 against a negative weight: the sign step of the rows replaced wraps, and IQ4_XS keeps their bits
                        const bool ok = (type == 23 && mag == 128) ? o.p[(size_t) t][0] == e.p[0][0] : err < 1e-6;
                        if (!ok) {
                            std::printf("  %-7s extremes: |q| %d, %d tokens, token %d: %.9g, expected %.9g\n", type_name(type), mag, nt, t,
                                        (double) o.p[(size_t) t][0], want);
                            ++failures;
                        }
                    }
                }
            }
        }
    std::printf("  %-7s largest products (|w| to %.0f x the block scale): %d wrong\n", type_name(type), (double) biggest, failures);
    return failures ? 1 : 0;
}

// The engine's dispatch: the same bits as without the switch, at every width of a job.
int check_engine(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, n_embd, n_ff, f, err)) { std::printf("  %s\n", err.c_str()); return 1; }
    std::vector<uint8_t> blob(f.bytes);
    uint64_t seed = 0xe6000000ull + (uint64_t) gu_type;
    fill_blocks(blob.data(), f.down_off, gu_type, seed);
    fill_blocks(blob.data() + f.down_off, f.bytes - f.down_off, d_type, seed);
    constexpr int T = cpu::MAXT;
    const Acts a((int) n_embd, T, 21u), h((int) n_ff, T, 22u, 0.05f);
    size_t bad_gu = 0, bad_inv = 0, bad_dn = 0;
    const auto dot = [](int type, int n, const uint8_t* w, const void* y) {
        float s = 0.f;
        traits_cpu(type)->vec_dot(n, &s, 0, w, 0, y, 0, 1);
        return s;
    };
    Out dgu(T, (int) n_ff), ddn(T, (int) n_embd);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_ff; ++r) {
            const float g = dot(gu_type, (int) n_embd, blob.data() + (size_t) r * f.gu_row, a.p[(size_t) t]);
            const float u = dot(gu_type, (int) n_embd, blob.data() + f.up_off + (size_t) r * f.gu_row, a.p[(size_t) t]);
            dgu.p[(size_t) t][r] = (g / (1.f + std::exp(-g))) * u;
        }
        for (int r = 0; r < n_embd; ++r)
            ddn.p[(size_t) t][r] = dot(d_type, (int) n_ff, blob.data() + f.down_off + (size_t) r * f.d_row, h.p[(size_t) t]);
    }
    const int mt = cpu::native_gu_mt_min(gu_type);
    for (int nt = 1; nt <= T; ++nt) {
        Out o(nt, (int) n_ff), oi(nt, (int) n_ff), d(nt, (int) n_embd), di(nt, (int) n_embd), want(nt, (int) n_ff);
        cpu::native_gu_rows(f, blob.data(), a.p.data(), nt, o.p.data(), 0, (int) n_ff);
        cpu::native_gu_rows_invariant(f, blob.data(), a.p.data(), nt, oi.p.data(), 0, (int) n_ff);
        cpu::native_down_rows(f, blob.data(), h.p.data(), nt, d.p.data(), 0, (int) n_embd);
        cpu::native_down_rows_invariant(f, blob.data(), h.p.data(), nt, di.p.data(), 0, (int) n_embd);
        if (nt >= mt) cpu::iq256_gu_rows(gu_type, blob.data(), f.gu_row, f.up_off, (int) n_embd, a.p.data(), nt, want.p.data(), 0, (int) n_ff);
        for (int t = 0; t < nt; ++t) {
            bad_gu += differ(o.p[(size_t) t], nt >= mt ? want.p[(size_t) t] : dgu.p[(size_t) t], (size_t) n_ff);
            bad_inv += differ(oi.p[(size_t) t], mt > 1 ? dgu.p[(size_t) t] : want.p[(size_t) t], (size_t) n_ff);
            bad_dn += differ(d.p[(size_t) t], ddn.p[(size_t) t], (size_t) n_embd) + differ(di.p[(size_t) t], ddn.p[(size_t) t], (size_t) n_embd);
        }
    }
    std::printf("  %s/%s %lld x %lld, the engine's calls at 1..%d tokens (GEMM from %d): gate/up %zu, window-invariant %zu, down %zu values differ\n",
                type_name(gu_type), type_name(d_type), (long long) n_embd, (long long) n_ff, T, cpu::iq256_gemm_min(), bad_gu, bad_inv, bad_dn);
#if defined(STRATA_TEST_GGML_WITHOUT_AVX2)
    return 0;
#else
    return bad_gu + bad_inv + bad_dn == 0 ? 0 : 1;
#endif
}

// ---- bench
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    for (size_t from = 0;;) {
        const size_t c = s.find(',', from);
        v.push_back(s.substr(from, c == std::string::npos ? std::string::npos : c - from));
        if (c == std::string::npos) return v;
        from = c + 1;
    }
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    for (const auto& x : split(s)) v.push_back(std::atoi(x.c_str()));
    return v;
}
int type_of(const std::string& name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n != nullptr && name == n) return t;
    }
    return -1;
}

void pin_to(int c) {
#if defined(__linux__)
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(c, &s);
    (void) sched_setaffinity(0, sizeof s, &s);
#else
    (void) c;
#endif
}

struct Method {
    const char* name;
    bool down;   // has down rows of its own
    std::function<void(const uint8_t*, int, float* const*)> gu, dn;
};

int bench(const std::vector<std::string>& pairs, const std::vector<int>& nts, const std::vector<int>& threads, int mb, int hot, int reps) {
    for (const std::string& pair : pairs) {
        const size_t slash = pair.find('/');
        const int gt = slash == std::string::npos ? -1 : type_of(pair.substr(0, slash));
        const int dt = slash == std::string::npos ? -1 : type_of(pair.substr(slash + 1));
        // the shapes of the packs that have these formats: 2048 x 512 (IQ4_XS with a Q4_K down), 2560 x 640 (IQ2_XS with a Q2_0 one)
        const int H = gt == 23 ? 2048 : 2560, FF = gt == 23 ? 512 : 640;
        cpu::NativeFmt f;
        std::string err;
        if (gt < 0 || dt < 0 || !cpu::iq256_gemm_supported(gt) || !cpu::native_fmt(gt, dt, H, FF, f, err)) {
            std::printf("%s: not an IQ4_XS or IQ2_XS expert %s\n", pair.c_str(), err.c_str());
            return 2;
        }
        // (a down format with other activations than Q8_K, like Q2_0: gate/up only)
        const bool down = dt < GGML_TYPE_COUNT && traits_cpu(dt)->vec_dot_type == GGML_TYPE_Q8_K;
        const bool gemm_down = cpu::iq256_gemm_supported(dt);
        const int max_t = *std::max_element(nts.begin(), nts.end());
        const Acts a(H, max_t, 5u), h(down ? FF : 256, max_t, 6u, 0.05f);
        std::vector<Method> ms;
        ms.push_back({"engine", down,
                      [&](const uint8_t* b, int nt, float* const* o) {
                          for (int t = 0; t < nt; t += cpu::MAXT) cpu::native_gu_rows(f, b, &a.p[(size_t) t], std::min((int) cpu::MAXT, nt - t), o + t, 0, FF);
                      },
                      [&](const uint8_t* b, int nt, float* const* o) {
                          for (int t = 0; t < nt; t += cpu::MAXT) cpu::native_down_rows(f, b, &h.p[(size_t) t], std::min((int) cpu::MAXT, nt - t), o + t, 0, H);
                      }});
        ms.push_back({"gemm", down,
                      [&](const uint8_t* b, int nt, float* const* o) {   // one token alone rounds as ggml's dot in the engine
                          cpu::iq256_gemm_gu_rows(gt, nt < cpu::native_gu_mt_min(gt), b, f.gu_row, f.up_off, H, a.p.data(), nt, o, 0, FF);
                      },
                      [&](const uint8_t* b, int nt, float* const* o) {
                          if (gemm_down) cpu::iq256_gemm_rows(dt, true, b + f.down_off, f.d_row, FF, h.p.data(), nt, o, 0, H);
                          else ms[0].dn(b, nt, o);
                      }});
        if (cpu::iq256x_supported(gt))
            ms.push_back({"wide", false, [&](const uint8_t* b, int nt, float* const* o) {
                              static thread_local std::vector<float> gv, uv;
                              gv.resize((size_t) nt * FF);
                              uv.resize((size_t) nt * FF);
                              std::vector<float*> gp((size_t) nt), up((size_t) nt);
                              for (int t = 0; t < nt; ++t) { gp[(size_t) t] = &gv[(size_t) t * FF]; up[(size_t) t] = &uv[(size_t) t * FF]; }
                              cpu::iq256x_rows(gt, b, f.gu_row, H, a.p.data(), nt, gp.data(), 0, FF);
                              cpu::iq256x_rows(gt, b + f.up_off, f.gu_row, H, a.p.data(), nt, up.data(), 0, FF);
                              for (int t = 0; t < nt; ++t)
                                  for (int r = 0; r < FF; ++r) o[t][r] = (gp[(size_t) t][r] / (1.f + std::exp(-gp[(size_t) t][r]))) * up[(size_t) t][r];
                          }, nullptr});
        for (const int T : threads) {
            const int per = hot > 0 ? hot : (int) std::max<size_t>(2, ((size_t) mb << 20) / f.bytes / (size_t) T);   // experts a thread
            const int loops = hot > 0 ? std::max(1, 48 / hot) : 1;
            std::vector<std::vector<uint8_t>> mem((size_t) T);
            std::vector<std::vector<std::vector<std::pair<double, double>>>> ms_of(   // [method][nt][pass] = ms an expert: gate/up, down
                ms.size(), std::vector<std::vector<std::pair<double, double>>>(nts.size()));
            std::vector<std::vector<Out>> keep((size_t) T);
            std::atomic<size_t> wrong{0};
            // every (pass, width, method) starts together on all threads; the time is the slowest thread's
            std::atomic<int> at_gate{0}, gate{0};
            const auto barrier = [&] {
                const int g = gate.load();
                if (at_gate.fetch_add(1) + 1 == T) { at_gate.store(0); gate.store(g + 1); }
                else while (gate.load() == g) std::this_thread::yield();
            };
            std::vector<std::pair<double, double>> took((size_t) T);
            std::vector<std::thread> th;
            for (int id = 0; id < T; ++id)
                th.emplace_back([&, id] {
                    pin_to(id);
                    auto& m = mem[(size_t) id];
                    m.resize((size_t) per * f.bytes);
                    uint64_t seed = 0xbe9c0000ull + (uint64_t) id;
                    for (int e = 0; e < per; ++e) {
                        fill_blocks(&m[(size_t) e * f.bytes], f.down_off, gt, seed);
                        fill_blocks(&m[(size_t) e * f.bytes + f.down_off], f.bytes - f.down_off, dt, seed);
                    }
                    std::vector<Out> gu, dn;
                    for (size_t k = 0; k < ms.size(); ++k) { gu.emplace_back(max_t, FF); dn.emplace_back(max_t, H); }
                    for (int pass = 0; pass <= reps; ++pass)
                        for (size_t w = 0; w < nts.size(); ++w) {
                            for (size_t k0 = 0; k0 < ms.size(); ++k0) {
                                const size_t k = (k0 + (size_t) pass) % ms.size();   // the order turns from pass to pass
                                double sg = 0, sd = 0;
                                barrier();
                                for (int l = 0; l < loops; ++l)
                                    for (int e = 0; e < per; ++e) {
                                        const uint8_t* b = &m[(size_t) e * f.bytes];
                                        const auto t0 = Clock::now();
                                        ms[k].gu(b, nts[w], gu[k].p.data());
                                        const auto t1 = Clock::now();
                                        if (ms[k].down) ms[k].dn(b, nts[w], dn[k].p.data());
                                        const auto t2 = Clock::now();
                                        sg += std::chrono::duration<double, std::milli>(t1 - t0).count();
                                        sd += std::chrono::duration<double, std::milli>(t2 - t1).count();
                                    }
                                took[(size_t) id] = {sg / (per * loops), sd / (per * loops)};
                                barrier();
                                if (id == 0 && pass > 0) {
                                    std::pair<double, double> s{0, 0};
                                    for (const auto& x : took) { s.first = std::max(s.first, x.first); s.second = std::max(s.second, x.second); }
                                    ms_of[k][w].push_back(s);
                                }
                                barrier();
                            }
                            size_t d = 0;   // the last expert's outputs, bit for bit
                            for (int t = 0; t < nts[w]; ++t) {
                                d += differ(gu[0].p[(size_t) t], gu[1].p[(size_t) t], (size_t) FF);
                                if (down) d += differ(dn[0].p[(size_t) t], dn[1].p[(size_t) t], (size_t) H);
                            }
                            wrong += d;
                        }
                });
            for (auto& t : th) t.join();
            std::printf("\n%s %d x %d, %.2f MB an expert, %d thread%s, %s: ms per expert and thread, %d passes\n", pair.c_str(), H, FF,
                        f.bytes / 1048576.0, T, T == 1 ? "" : "s",
                        hot > 0 ? (std::to_string(hot) + " expert(s) a thread, from the caches").c_str()
                                : (std::to_string(per) + " experts a thread, from RAM").c_str(), reps);
            const auto mean = [](const std::vector<std::pair<double, double>>& v, int part) {
                double s = 0;
                for (const auto& x : v) s += part == 0 ? x.first : part == 1 ? x.second : x.first + x.second;
                return s / (double) v.size();
            };
            for (size_t w = 0; w < nts.size(); ++w)
                for (size_t k = 0; k < ms.size(); ++k) {
                    std::printf("  nt %2d  %-6s gate/up", nts[w], ms[k].name);
                    for (const auto& x : ms_of[k][w]) std::printf(" %8.4f", x.first);
                    std::printf("  x%.2f", mean(ms_of[0][w], 0) / mean(ms_of[k][w], 0));
                    if (ms[k].down) {
                        std::printf(" | down");
                        for (const auto& x : ms_of[k][w]) std::printf(" %8.4f", x.second);
                        std::printf("  x%.2f | expert x%.2f", mean(ms_of[0][w], 1) / mean(ms_of[k][w], 1), mean(ms_of[0][w], 2) / mean(ms_of[k][w], 2));
                    }
                    // weight bytes read, all threads
                    std::printf("  (%.1f GB/s)\n", (double) (ms[k].down ? f.bytes : f.down_off) * T / (mean(ms_of[k][w], ms[k].down ? 2 : 0) * 1e6));
                }
            std::printf("  gemm against engine: %zu values differ\n", wrong.load());
            if (wrong.load() != 0) return 1;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_bench = false;
    int mb = 512, hot = 0, reps = 2;
    std::vector<int> nts = {1, 4, 8, 32}, threads = {1};
    std::vector<std::string> pairs = {"iq4_xs/q4_K", "iq2_xs/q2_0"};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--bench") do_bench = true;
        else if (a == "--nt" && more) nts = ints(argv[++i]);
        else if (a == "--threads" && more) threads = ints(argv[++i]);
        else if (a == "--mb" && more) mb = std::atoi(argv[++i]);
        else if (a == "--hot" && more) hot = std::max(0, std::atoi(argv[++i]));
        else if (a == "--reps" && more) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--pairs" && more) pairs = split(argv[++i]);
        else {
            std::fprintf(stderr, "usage: iq_avx2_gemm_parity | --bench [--nt 1,4,8,32] [--threads 1,16] [--mb 512] [--hot K] [--reps 2] "
                                 "[--pairs iq4_xs/q4_K,iq2_xs/q2_0]\n");
            return 2;
        }
    }
    for (const int v : nts) if (v < 1) return 2;
    for (const int v : threads) if (v < 1) return 2;
    ggml_cpu_init();
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq_avx2_gemm_parity: no AVX2 here, nothing to check\n");
        return 0;
    }
    std::printf("iq_avx2_gemm_parity: %s, the engine takes the GEMM from %d tokens (0: never)\n", cpu::cpu_name().c_str(), cpu::iq256_gemm_min());
    if (do_bench) return bench(pairs, nts, threads, mb, hot, reps);
    int failures = 0;
    for (const int type : {23, 17}) {
        for (const int n : {256, 512, 2048, 2560}) failures += check_rows(type, n);
        failures += check_extremes(type);
    }
    failures += check_engine(23, 23, 2048, 512);
    failures += check_engine(17, 17, 2560, 512);
    failures += check_engine(17, 23, 2048, 512);
    std::printf("iq_avx2_gemm_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
