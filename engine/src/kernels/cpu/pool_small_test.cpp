// The pool's two opt-in switches for short layer calls give the default pool's bits (CPU only, synthetic experts):
//   STRATA_POOL_DEP_Q2=1    a layer with Q2_0 down rows as one batch
//   STRATA_POOL_SMALL_N=<n> a call of at most n experts on the host's L3 only
// `--who` (its own process: STRATA_DIAG_POOL is read once) checks which workers computed the small calls.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_small.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

static void put_env(const char* k, const char* v) {   // nullptr: unset
#if defined(_WIN32)
    _putenv_s(k, v != nullptr ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

static int failures = 0;
static void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

static void plan_checks() {
    expect(cpu::pool_small_parse(nullptr, 96) == 0 && cpu::pool_small_parse("", 96) == 0 && cpu::pool_small_parse("0", 96) == 0, "parse off");
    expect(cpu::pool_small_parse("2", 96) == 2 && cpu::pool_small_parse("96", 96) == 96, "parse a count");
    expect(cpu::pool_small_parse("97", 96) == -1 && cpu::pool_small_parse("-1", 96) == -1 && cpu::pool_small_parse("2x", 96) == -1, "parse refusals");
    const std::vector<int> two = {0, 0, 0, 8, 8, 8, 8};   // the host and three workers on one CCD, four workers on the other
    {
        const auto p = cpu::plan_small_calls(two, 0, true, 0);
        expect(p.in == std::vector<char>({1, 1, 1, 0, 0, 0, 0}) && p.threads == 4 && p.sharing == 3, "the host's CCD");
        const auto q = cpu::plan_small_calls(two, 8, false, 0);
        expect(q.in == std::vector<char>({0, 0, 0, 1, 1, 1, 1}) && q.threads == 4, "the other CCD, the host does not compute");
    }
    {   // a thread count: the near workers first, then the others; one thread is the host alone, or one worker without it
        const auto p = cpu::plan_small_calls(two, 8, true, 6);
        expect(p.in == std::vector<char>({1, 0, 0, 1, 1, 1, 1}) && p.threads == 6, "six threads, near first");
        const auto h = cpu::plan_small_calls(two, 0, true, 1);
        expect(h.in == std::vector<char>(7, 0) && h.threads == 1, "the host alone");
        const auto w = cpu::plan_small_calls(two, 0, false, 1);
        expect(w.in == std::vector<char>({1, 0, 0, 0, 0, 0, 0}) && w.threads == 1, "one worker");
    }
    const std::vector<int> one(5, 0), none(5, -1);
    expect(cpu::plan_small_calls(one, 0, true, 0).in.empty(), "one L3: nothing to choose");
    expect(cpu::plan_small_calls(one, 0, true, 3).threads == 3, "one L3 with a thread count");
    expect(cpu::plan_small_calls(none, -1, true, 0).in.empty(), "L3 not known");
    expect(cpu::plan_small_calls(none, -1, true, 3).in == std::vector<char>({1, 1, 0, 0, 0}), "L3 not known, a thread count");
    expect(cpu::plan_small_calls(two, 16, true, 0).in.empty(), "no worker near the host");
    expect(cpu::plan_small_calls(two, 0, true, 8).in.empty() && !cpu::plan_small_calls(two, 0, true, 8).why.empty(), "as many threads as the pool");
}

struct Bench {
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<uint8_t>> act;
    std::vector<cpu::ActQ> qact;
    std::vector<float> out;
    std::vector<cpu::ExpertJobMulti> jobs;

    bool init(int d_type) {
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_Q4_0, d_type, cpu::H, cpu::FF, f, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
        std::mt19937 rng(45);
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (int b = 0; b < 3; ++b) {
            for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * (0.17f + 0.01f * (float) b));
            std::vector<uint8_t> blob(f.bytes);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
            if (d_type == GGML_TYPE_Q4_0) {
                ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::H, cpu::FF, nullptr);
            } else {   // Q2_0 blocks: an fp16 scale of about 0.004 to 0.016, then 64 two-bit codes (as q2_bitplane_parity)
                for (size_t at = f.down_off; at + 18 <= f.down_off + (size_t) cpu::H * f.d_row; at += 18) {
                    const uint16_t d = (uint16_t) (0x1C00 + rng() % 0x0800);
                    std::memcpy(blob.data() + at, &d, 2);
                    for (int i = 0; i < 16; ++i) blob[at + 2 + (size_t) i] = (uint8_t) rng();
                }
            }
            blobs.push_back(std::move(blob));
        }
        act.assign(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
        qact.resize(cpu::MAXT);
        std::vector<float> x(cpu::H);
        for (int t = 0; t < cpu::MAXT; ++t) {
            for (int i = 0; i < cpu::H; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t) * 0.031f);
            cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            cpu::act_quant_any(x.data(), cpu::H, qact[(size_t) t]);
        }
        return true;
    }
    void set(int n) {
        out.assign((size_t) n * cpu::MAXT * cpu::H, 0.0f);
        jobs.assign((size_t) n, {});
        for (int e = 0; e < n; ++e) {
            auto& j = jobs[(size_t) e];
            j.blob = blobs[(size_t) e % blobs.size()].data();
            j.nt = e % 3 == 0 ? 1 : e % 3 == 1 ? 4 : cpu::MAXT;
            for (int t = 0; t < j.nt; ++t) {
                j.nact[t] = act[(size_t) t].data();
                j.act[t] = &qact[(size_t) t];
                j.out[t] = out.data() + ((size_t) e * cpu::MAXT + (size_t) t) * cpu::H;
            }
        }
    }
    void run(cpu::ExpertPool& pool) {
        for (const auto& j : jobs)
            for (int t = 0; t < j.nt; ++t) std::fill(j.out[t], j.out[t] + cpu::H, std::numeric_limits<float>::quiet_NaN());
        pool.run_split_multi_native(f, jobs.data(), (int) jobs.size());
    }
};

static const std::vector<int> kCalls = {1, 5, 2, 1, 7, 3};   // the small and the other calls take turns on one pool

static int parity() {
    int checks = 0;
    for (int d_type : {(int) GGML_TYPE_Q4_0, 42}) {
        const bool q2 = cpu::q2_native_kernels(d_type);
        Bench b;
        if (!b.init(d_type)) return -1;
        std::vector<std::vector<float>> ref;
        {
            cpu::ExpertPool pool(3, false);
            for (int n : kCalls) {
                b.set(n);
                b.run(pool);
                for (float v : b.out) if (!std::isfinite(v)) { std::fprintf(stderr, "reference not finite\n"); return -1; }
                ref.push_back(b.out);
            }
        }
        // sleep: a spin of 0 makes every worker sleep between the batches, so a small publish meets sleepers of both kinds
        for (const char* dep_q2 : {"0", "1"}) for (const char* small_n : {"0", "1", "2", "5"}) for (const char* threads : {"1", "2", "3"})
            for (const char* ccd : {"0", "1"}) for (const char* spin : {(const char*) nullptr, "0"}) for (bool host : {false, true})
                for (int workers : {2, 5}) {
                    if (small_n[0] == '0' && threads[0] != '1') continue;
                    put_env("STRATA_POOL_DEP_Q2", dep_q2);
                    put_env("STRATA_POOL_SMALL_N", small_n);
                    put_env("STRATA_POOL_SMALL_THREADS", threads);
                    put_env("STRATA_POOL_CCD_LOCAL", ccd);
                    put_env("STRATA_POOL_SPIN_US", spin);
                    cpu::ExpertPool pool(workers, false, host);
                    const int all = workers + (host ? 1 : 0), want = std::atoi(threads);
                    const bool on = small_n[0] != '0' && want < all;
                    if (pool.small_call_threads() != (on ? want : 0)) {
                        std::fprintf(stderr, "small calls on %d threads, expected %d\n", pool.small_call_threads(), on ? want : 0);
                        return -1;
                    }
                    for (int repeat = 0; repeat < 3; ++repeat)
                        for (size_t c = 0; c < kCalls.size(); ++c) {
                            b.set(kCalls[c]);
                            b.run(pool);
                            if (std::memcmp(b.out.data(), ref[c].data(), b.out.size() * sizeof(float)) != 0) {
                                std::fprintf(stderr, "mismatch down=%d n=%d dep_q2=%s small_n=%s threads=%s ccd=%s spin=%s host=%d workers=%d\n",
                                             d_type, kCalls[c], dep_q2, small_n, threads, ccd, spin != nullptr ? spin : "-", host, workers);
                                return -1;
                            }
                            ++checks;
                        }
                    // the one batch has no down phase of its own: that says which way a layer went
                    const bool one_batch = !q2 || dep_q2[0] == '1';
                    if ((pool.ms_multi_down == 0.0) != one_batch) {
                        std::fprintf(stderr, "down=%d dep_q2=%s took the wrong path\n", d_type, dep_q2);
                        return -1;
                    }
                }
    }
    for (const char* k : {"STRATA_POOL_DEP_Q2", "STRATA_POOL_SMALL_N", "STRATA_POOL_SMALL_THREADS", "STRATA_POOL_CCD_LOCAL", "STRATA_POOL_SPIN_US"})
        put_env(k, nullptr);
    return checks;
}

// Which workers computed: STRATA_DIAG_POOL=1 counts the tasks of every worker.
static int who() {
    put_env("STRATA_DIAG_POOL", "1");
    put_env("STRATA_POOL_SMALL_N", "2");
    put_env("STRATA_POOL_SMALL_THREADS", "3");
    Bench b;
    if (!b.init(GGML_TYPE_Q4_0)) return 1;
    for (const char* spin : {(const char*) nullptr, "0"}) {
        put_env("STRATA_POOL_SPIN_US", spin);
        cpu::ExpertPool pool(6, false, true);   // not pinned: the L3 is not known, the pool's order decides (workers 0 and 1, and the host)
        expect(pool.small_call_threads() == 3, "three threads for a small call");
        for (int i = 0; i < 40; ++i) { b.set(1 + i % 2); b.run(pool); }
        for (int w = 2; w < 6; ++w) expect(pool.diag_worker_tasks(w) == 0, "worker " + std::to_string(w) + " computed a small call");
        int64_t far = 0;
        for (int i = 0; i < 400 && far == 0; ++i) {   // and they are back for a call above the limit
            b.set(7);
            b.run(pool);
            for (int w = 2; w < 6; ++w) far += pool.diag_worker_tasks(w);
        }
        expect(far > 0, "the other workers never computed a full call");
    }
    std::printf("pool small calls, who computes: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (!cpu::cpu_avx1_ok()) { std::printf("pool_small_test: no AVX on this CPU, skipped\n"); return 0; }
    if (argc == 2 && std::strcmp(argv[1], "--who") == 0) return who();
    if (argc != 1) return 2;
    plan_checks();
    const int checks = parity();
    if (checks < 0 || failures != 0) return 1;
    std::printf("pool small calls: the plan and %d bitwise comparisons passed\n", checks);
    return 0;
}
