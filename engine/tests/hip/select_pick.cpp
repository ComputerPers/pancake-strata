// tests/hip/select_pick.cpp - a long prompt's block selection on gfx1100 (qsa_block_pick, src/kernels/cuda/select_pf_gfx1100.cuh) against its
// definition, qsa_block_scores and qsa_block_topk with the FP32 scorer: the same cells in the same order for every query.  Synthetic data, no model.
//
// The program scores only the blocks its FP16 estimates leave open, so most cases are made to leave many open: equal and nearly equal keys, few
// different values, zeros, one key far longer than the others.  Contexts from the first token on (queries that select every cell, tail blocks of
// 0 to 3 cells) to 262,144 cells, 64 to 4,100 queries, more than one batch.
//
//   hip_select_pick [--time]     exit 0: the same cells everywhere; 1: a difference; 77: not a gfx1100 card
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_select_pick: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
struct Buffer {
    void* p = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) { ck(cudaMalloc(&p, n + 64), "malloc"); ck(cudaMemset(p, 0xd3, n + 64), "memset"); }
    template <class T> explicit Buffer(const std::vector<T>& h) : Buffer(h.size() * sizeof(T)) { ck(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice), "upload"); }
    ~Buffer() { cudaFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
    bool guarded() const {      // the 64 bytes behind it are as they were
        unsigned char v[64];
        ck(cudaMemcpy(v, static_cast<char*>(p) + bytes, 64, cudaMemcpyDeviceToHost), "guard");
        return std::all_of(v, v + 64, [](unsigned char c) { return c == 0xd3; });
    }
};
enum Kind { Normal, WideRange, FewValues, Zeros, Equal, NearlyEqual, OneLong, Copies, Kinds };
const char* const kNames[Kinds] = {"normal", "wide range", "few values", "zeros", "equal", "nearly equal", "one long key", "copies"};

std::vector<float> keys(Kind kind, int64_t n, int64_t dim, std::mt19937& rng) {
    std::normal_distribution<float> nd(0, 1);
    std::uniform_int_distribution<int> expo(-20, 20), small(-3, 3);
    std::vector<float> v((size_t) (n * dim)), base((size_t) (64 * dim));
    for (auto& x : base) x = nd(rng);
    for (int64_t b = 0; b < n; ++b)
        for (int64_t i = 0; i < dim; ++i) {
            float& x = v[(size_t) (b * dim + i)];
            switch (kind) {
            case WideRange: x = std::ldexp(nd(rng), expo(rng)); break;
            case FewValues: x = (float) small(rng); break;
            case Zeros: x = (b + i) % 2 ? 0.0f : -0.0f; break;
            case Equal: x = base[(size_t) i]; break;
            case NearlyEqual: x = base[(size_t) i] * (1.0f + 1e-5f * nd(rng)); break;
            case Copies: x = base[(size_t) ((b * 7 % 64) * dim + i)]; break;
            case OneLong: x = nd(rng) * (b == n / 3 ? 3000.0f : 1.0f); break;
            default: x = nd(rng);
            }
        }
    return v;
}
int taken = 0;       // cases the program ran in: a build where it never runs must not pass
int run(Kind kind, int64_t context, int64_t nq, bool time) {
    const auto s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), whole = context / s.idx_block, max_blocks = whole + 2;
    std::mt19937 rng(911u + (unsigned) kind * 101u + (unsigned) context * 7u + (unsigned) nq);
    std::vector<float> key = keys(kind, max_blocks, s.idx_dim, rng);
    std::vector<float> q = keys(kind == Zeros || kind == FewValues ? kind : Normal, nq * s.idx_n_head, s.idx_dim, rng), dead = keys(Normal, 1, s.idx_dim, rng);
    for (size_t i = (size_t) (whole * s.idx_dim); i < key.size(); ++i) key[i] = NAN;     // the block that is being filled has no key yet
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {      // consecutive positions, the last one at the end of the context
        int32_t* const st = steps.data() + i * k::kStepCount;
        const int64_t n = context - nq + i + 1;
        st[k::kStepPos] = (int32_t) (n - 1); st[k::kStepNKv] = (int32_t) n; st[k::kStepNBid] = (int32_t) (n / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n, s);
    }
    Buffer dk(key), dq(q), dd(dead), ds(steps), scratch((size_t) 300 << 20), ids((size_t) (nq * cap) * 4), ref((size_t) (nq * cap) * 4);
    const int64_t batch = k::qsa_block_pick_batch(nq, whole, s, cap, (int64_t) scratch.bytes);
    if (batch <= 0) { std::printf("  %-13s %7lld cells %5lld queries: not taken\n", kNames[kind], (long long) context, (long long) nq); return 0; }
    ++taken;
    auto pick = [&] {
        for (int64_t t = 0; t < nq; t += batch) {
            const int64_t n = std::min(batch, nq - t);
            k::qsa_block_pick(dk.as<float>(), dq.as<float>() + t * s.idx_n_head * s.idx_dim, ds.as<int32_t>() + t * k::kStepCount, n, batch, whole,
                              std::max(steps[(size_t) ((t + n - 1) * k::kStepCount + k::kStepNBid)], 1), cap, ids.as<int32_t>() + t * cap, scratch.p, t > 0, nullptr);
        }
    };
    const int64_t some = std::min<int64_t>(nq, 128);        // the definition takes this many queries at a time
    Buffer scores((size_t) (some * max_blocks) * 4);
    auto define = [&] {
        for (int64_t t = 0; t < nq; t += some) {
            const int64_t n = std::min(some, nq - t);
            const int32_t* const st = ds.as<int32_t>() + t * k::kStepCount;
            k::qsa_block_scores(dk.as<float>(), dd.as<float>(), dq.as<float>() + t * s.idx_n_head * s.idx_dim, st, n, max_blocks, s, scores.as<float>(), nullptr);
            k::qsa_block_topk(scores.as<float>(), st, n, max_blocks, cap, s, ref.as<int32_t>() + t * cap, nullptr);
        }
    };
    auto ms = [&](auto&& f) {
        ck(cudaDeviceSynchronize(), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) f();
        ck(cudaDeviceSynchronize(), "sync");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
    };
    define(); pick();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<int32_t> a((size_t) (nq * cap)), b((size_t) (nq * cap));
    ck(cudaMemcpy(a.data(), ref.p, ref.bytes, cudaMemcpyDeviceToHost), "read");
    ck(cudaMemcpy(b.data(), ids.p, ids.bytes, cudaMemcpyDeviceToHost), "read");
    int64_t bad = 0, first = -1;
    for (int64_t i = 0; i < nq; ++i)
        if (std::memcmp(&a[(size_t) (i * cap)], &b[(size_t) (i * cap)], (size_t) steps[(size_t) (i * k::kStepCount + k::kStepWidth)] * 4) != 0) { ++bad; if (first < 0) first = i; }
    const bool ok = bad == 0 && ids.guarded() && scratch.guarded();
    std::printf("  %-13s %7lld cells %5lld queries: %s", kNames[kind], (long long) context, (long long) nq, ok ? "PASS" : "FAIL");
    if (bad) std::printf(" (%lld queries differ, the first is %lld)", (long long) bad, (long long) first);
    if (time) { const double old = ms(define), own = ms(pick); std::printf("   definition %.2f ms, pick %.2f ms", old, own); }
    std::printf("\n");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    setenv("STRATA_SELECT_WMMA", "0", 1);      // the definition is the FP32 scorer
    setenv("STRATA_SELECT_PICK", "1", 1);      // opt-in
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !k::gfx_arch_is(prop.gcnArchName, "gfx1100")) {
        std::printf("hip_select_pick: skipped, not a gfx1100 card\n");
        return 77;
    }
    const bool time = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    int bad = 0;
    for (int kind = 0; kind < Kinds; ++kind) {
        bad += run((Kind) kind, 2060, 2060, false);         // a prompt's first tokens: every cell of the first 2,051
        bad += run((Kind) kind, 6003, 333, false);
        bad += run((Kind) kind, 16385, 1025, false);
        bad += run((Kind) kind, 70002, 64, false);
        if (kind == Normal || kind == NearlyEqual) bad += run((Kind) kind, 262144, 4100, false);
    }
    if (time) for (int64_t c : {4096, 16384, 65536, 229376}) bad += run(Normal, c, 1024, true);
    if (taken == 0) ++bad;
    std::printf("hip_select_pick: %s (%d cases)\n", taken == 0 ? "NOT RUN" : bad ? "FAILURES" : "all the same", taken);
    return bad ? 1 : 0;
}
