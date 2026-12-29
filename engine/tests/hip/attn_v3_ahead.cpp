// STRATA_ATTN_V3_AHEAD=4 and =8 (attn_chunk_q8_v3_kernel with that many cells' K/V loads in flight) against the same kernel
// without it, bit for bit: every partial the chunk pass writes (weighted values, maxima, sums).  Synthetic INT8 pools, no model.
//
//   hip_attn_v3_ahead          the comparison.  Exit 0: equal, 1: a difference, 2: a HIP error, 77: no device or no such kernel
//   hip_attn_v3_ahead --time   and microseconds per chunk pass
//
// Pages that are not resident (-1), scattered and 64 in a row (whole chunks without a cell), widths around the 64-cell chunk and
// the 4 / 8 cell steps, 1 to 4 queries.  The scratch starts as NaN, so a partial one kernel writes and the other does not shows too.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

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

constexpr int64_t kCells = 16384;
constexpr int64_t kHole = 4096, kHoleCells = 256;   // cells without a resident page, in a row
constexpr int kMaxQ = 4;
constexpr int64_t kMaxCap = 2112;
constexpr int kGeneric = 0, kV3 = 3, kAhead4 = 4, kAhead8 = 5;   // qsa_decode_attn_chunks_only's kernels

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_attn_v3_ahead: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc((void**) &d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

struct Bench {
    k::QsaShapes s = k::qsa_real_shapes();
    k::QsaAttnPools pools;
    float *q = nullptr, *scratch = nullptr;
    int32_t *ids = nullptr, *steps = nullptr;

    explicit Bench(std::mt19937& rng) {
        const int64_t pages = kCells / s.page_size, rows = kCells * s.n_head_kv;
        std::vector<int32_t> table((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
        std::shuffle(table.begin(), table.end(), rng);
        for (int64_t i = 0; i < pages; ++i)
            if (rng() % 32u == 0 || (i * s.page_size >= kHole && i * s.page_size < kHole + kHoleCells)) table[(size_t) i] = -1;
        pools.page_table = upload(table);
        std::vector<int8_t> codes((size_t) (rows * s.head_dim));
        std::vector<uint16_t> scales((size_t) (rows * (s.head_dim / k::KV_Q8_GROUP)));
        for (int side = 0; side < 2; ++side) {
            for (auto& c : codes) c = (int8_t) ((int) (rng() % 255u) - 127);
            for (auto& c : scales) c = (uint16_t) (((7u + rng() % 4u) << 10) | (rng() & 0x3FFu));   // fp16 2^-8 .. 2^-4
            (side == 0 ? pools.k_q : pools.v_q) = upload(codes);
            (side == 0 ? pools.k_scale : pools.v_scale) = upload(scales);
        }
        std::vector<float> hq((size_t) (kMaxQ * s.n_head * s.head_dim));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : hq) x = nd(rng);
        q = upload(hq);
        ck(cudaMalloc((void**) &ids, (size_t) (kMaxQ * kMaxCap) * 4), "malloc");
        ck(cudaMalloc((void**) &steps, (size_t) (kMaxQ * k::kStepCount) * 4), "malloc");
        ck(cudaMalloc((void**) &scratch, floats(kMaxCap, kMaxQ) * 4), "malloc");
    }
    size_t floats(int64_t cap, int n_q) const { return (size_t) k::qsa_decode_attn_scratch_floats(cap, s) * (size_t) n_q; }

    // query i reads width[i] cells; shape 0: consecutive cells from the hole on, 1: ascending with gaps, 2: any order, with repeats
    void select(int64_t cap, const std::vector<int>& width, int shape, std::mt19937& rng) {
        std::vector<int32_t> h(width.size() * (size_t) cap), st(width.size() * k::kStepCount, 0);
        for (size_t i = 0; i < width.size(); ++i) {
            int32_t* row = h.data() + i * (size_t) cap;
            const int64_t start = kHole - 64 * (int64_t) (rng() % 4u);
            for (int64_t j = 0; j < cap; ++j)
                row[j] = shape == 0 ? (int32_t) ((start + j) % kCells) : (int32_t) (rng() % (uint32_t) kCells);
            if (shape == 1) std::sort(row, row + std::min<int64_t>(cap, std::max(width[i], 0)));
            st[i * k::kStepCount + k::kStepWidth] = width[i];
        }
        ck(cudaMemcpy(ids, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "steps");
    }
    std::vector<uint32_t> run(int64_t cap, int n_q, int kernel) {
        const size_t n = floats(cap, n_q);
        ck(cudaMemset(scratch, 0xFF, n * 4), "NaN fill");
        k::qsa_decode_attn_chunks_only(q, pools, ids, steps, cap, s, scratch, n_q, kernel, nullptr);
        ck(cudaDeviceSynchronize(), "chunk pass");
        std::vector<uint32_t> o(n);
        ck(cudaMemcpy(o.data(), scratch, n * 4, cudaMemcpyDeviceToHost), "download");
        return o;
    }
    double time_us(int64_t cap, int n_q, int kernel) {
        constexpr int kRuns = 200;
        double us = 0;
        for (int pass = 0; pass < 2; ++pass) {   // the first one warms up
            ck(cudaDeviceSynchronize(), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kRuns; ++i)
                k::qsa_decode_attn_chunks_only(q, pools, ids, steps, cap, s, scratch, n_q, kernel, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRuns;
        }
        return us;
    }
};

size_t differ(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no device\n");
        return 77;
    }
    std::mt19937 rng(858);
    Bench b(rng);
    if (!k::qsa_decode_attn_v3_ahead_built(b.pools)) {
        std::printf("SKIP: this build has no STRATA_ATTN_V3_AHEAD kernels\n");
        return 77;
    }
    int cases = 0, bad = 0, generic_differs = 0;
    size_t finite = 0;
    for (const int64_t cap : {(int64_t) 512, (int64_t) 2051, kMaxCap})
        for (int n_q = 1; n_q <= kMaxQ; ++n_q)
            for (int shape = 0; shape < 3; ++shape)
                for (const int w : {0, 1, 3, 4, 5, 7, 8, 9, 63, 64, 65, 100, 127, 300, 511, 2051}) {
                    std::vector<int> width((size_t) n_q);
                    for (int i = 0; i < n_q; ++i)
                        width[(size_t) i] = (int) std::min<int64_t>(cap, i == 0 ? w : (int) (rng() % (uint32_t) (cap + 1)));
                    b.select(cap, width, shape, rng);
                    const auto ref = b.run(cap, n_q, kV3);
                    for (const uint32_t u : ref) finite += (u & 0x7F800000u) != 0x7F800000u;
                    generic_differs += differ(b.run(cap, n_q, kGeneric), ref) != 0;
                    for (const int kernel : {kAhead4, kAhead8}) {
                        ++cases;
                        const auto got = b.run(cap, n_q, kernel);
                        const size_t d = differ(ref, got);
                        if (d == 0) continue;
                        if (bad++ < 10) {
                            size_t f = 0;
                            while (ref[f] == got[f]) ++f;
                            std::printf("FAIL ahead %d, cap %lld, %d queries, width %d, shape %d: %zu of %zu differ, first %zu: 0x%08x / 0x%08x\n",
                                        kernel == kAhead4 ? 4 : 8, (long long) cap, n_q, w, shape, d, ref.size(), f, ref[f], got[f]);
                        }
                    }
                }
    std::printf("STRATA_ATTN_V3_AHEAD 4 and 8 against 0: %d cases, %d differ (%zu finite partials compared)\n", cases, bad, finite);
    std::printf("(for information: STRATA_ATTN_V3 differs from the generic chunk kernel in %d of %d inputs)\n", generic_differs, cases / 2);
    if (finite == 0) { std::printf("FAIL: nothing was computed\n"); ++bad; }
    if (timing) {
        std::printf("us per chunk pass    generic      v3  ahead 4  ahead 8\n");
        for (const int w : {300, 600, 1200, 2048})
            for (const int n_q : {1, 4}) {
                b.select(kMaxCap, std::vector<int>((size_t) n_q, w), 1, rng);
                std::printf("%4d cells, %d queries", w, n_q);
                for (const int kernel : {kGeneric, kV3, kAhead4, kAhead8}) std::printf(" %8.1f", b.time_us(kMaxCap, n_q, kernel));
                std::printf("\n");
            }
    }
    return bad ? 1 : 0;
}
