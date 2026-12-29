// tests/cuda/native_one_pass_parity.cpp - STRATA_MMVQ_ONE_PASS against the default kernels, bit for bit (GPU, synthetic, no model).
//
//     build/native_one_pass_parity           the checks (a ctest; 77 on a build without the kernels)
//     build/native_one_pass_parity --bench   the checks, then the time of one call: default, 1 and (expert down) 2
//
// Dense: every format of the switch at row lengths of one K pass (below and at the length where the default kernel goes from four
// rows a block to one), 1..8 columns, an odd row count among them, and one row length that needs two passes (the switch must leave
// it alone).  Experts: native_expert_grouped with Q4_K / Q5_K down rows of 512 inputs.
// A comparison counts only where the switch changed the kernel: "not taken" marks a call another kernel served, a case without
// any such call ends the test with 77 (not checked), never with "ok".  The RDNA kernels that come first are off here.
// The time is GPU events around each launch, launches queued back to back, the median after a warm-up; the weights rotate over
// copies larger than the last-level cache, as a decode reads each layer's weights cold.
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
int g_unchecked = 0;

// one-pass launches so far, from the engine's own dispatch counts
long one_pass_launches() {
    const std::string j = strata::dispatch::Stats::get().json();
    long n = 0;
    for (const char* key : {"\"key\": \"mmvq one pass\", \"n\": ", "\"key\": \"expert down one pass\", \"n\": "})
        for (size_t p = j.find(key); p != std::string::npos; p = j.find(key, p + 1)) n += std::atol(j.c_str() + p + std::strlen(key));
    return n;
}

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "GPU error in %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

// random codes; the fp16 scale(s) at the start of every block are set to small finite values
std::vector<uint8_t> random_rows(int type, int64_t rows, int64_t n, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) rows * k::iq_row_bytes(type, n));
    for (auto& b : w) b = (uint8_t) rng();
    const size_t block = k::iq_row_bytes(type, type == 20 ? 32 : 256);
    const int scales = type == 12 || type == 13 ? 2 : 1;
    for (size_t o = 0; o < w.size(); o += block)
        for (int i = 0; i < scales; ++i) {
            const uint16_t h = (uint16_t) (((rng() & 1u) << 15) | ((1u + rng() % 4u) << 10) | (rng() & 0x3ffu));
            std::memcpy(&w[o + 2 * (size_t) i], &h, 2);
        }
    return w;
}
void* random_q8_1(int64_t cols, int64_t n, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) (cols * n));
    for (auto& v : x) v = nd(rng);
    float* dx = upload(x);
    void* xq = nullptr;
    ck(cudaMalloc(&xq, k::native_q8_1_bytes((int) n, 1) * (size_t) cols), "malloc xq");
    k::quantize_q8_1_rows(dx, cols, n, xq, s);
    ck(cudaStreamSynchronize(s), "quantize");
    cudaFree(dx);
    return xq;
}

double median_us(cudaStream_t s, const std::function<void(int)>& launch) {
    constexpr int kReps = 400;
    static std::vector<cudaEvent_t> ev = [] {
        std::vector<cudaEvent_t> v(2 * kReps);
        for (auto& e : v) ck(cudaEventCreate(&e), "event");
        return v;
    }();
    for (int r = 0; r < 50; ++r) launch(r);
    for (int r = 0; r < kReps; ++r) {
        cudaEventRecord(ev[2 * (size_t) r], s);
        launch(r);
        cudaEventRecord(ev[2 * (size_t) r + 1], s);
    }
    ck(cudaStreamSynchronize(s), "bench");
    std::vector<float> t(kReps);
    for (int r = 0; r < kReps; ++r) ck(cudaEventElapsedTime(&t[(size_t) r], ev[2 * (size_t) r], ev[2 * (size_t) r + 1]), "elapsed");
    std::nth_element(t.begin(), t.begin() + kReps / 2, t.end());
    return 1000.0 * t[kReps / 2];
}

// `modes` values of the switch: each output against the default's, then (bench) each time.  Returns the modes that took the kernel
int compare(const char* name, int cols, int modes, float* y, size_t n, cudaStream_t s, bool bench,
            const std::function<void(int)>& launch) {
    std::vector<uint32_t> ref(n), got(n);
    int taken = 0;
    std::printf("%-34s %2d ", name, cols);
    for (int mode = 0; mode <= modes; ++mode) {
        k::native_mmvq_set_one_pass(mode);
        ck(cudaMemset(y, 0xFF, n * 4), "memset");
        const long before = one_pass_launches();
        launch(0);
        const bool took = one_pass_launches() > before;
        ck(cudaStreamSynchronize(s), "run");
        auto& out = mode == 0 ? ref : got;
        ck(cudaMemcpy(out.data(), y, n * 4, cudaMemcpyDeviceToHost), "download");
        if (mode == 0) {
            size_t bad = 0;
            for (uint32_t u : ref) { float f; std::memcpy(&f, &u, 4); bad += !std::isfinite(f); }
            if (bad) { ++g_fail; std::printf(" %zu outputs not finite FAIL", bad); }
            if (took) { ++g_fail; std::printf(" switch off, one-pass kernel launched FAIL"); }
        } else {
            const bool same = std::memcmp(ref.data(), got.data(), n * 4) == 0;
            g_fail += !same;
            taken += took;
            size_t diff = 0;
            for (size_t i = 0; i < n; ++i) diff += ref[i] != got[i];
            if (same) std::printf(" mode %d: same bits%s", mode, took ? "" : " (not taken)");
            else std::printf(" mode %d: %zu of %zu DIFFERENT FAIL%s", mode, diff, n, took ? "" : " (not taken)");
        }
    }
    if (bench)
        for (int mode = 0; mode <= modes; ++mode) {
            k::native_mmvq_set_one_pass(mode);
            std::printf(" %s%.2f us", mode == 0 ? " default " : mode == 1 ? "| 1: " : "| 2: ", median_us(s, launch));
        }
    std::printf("\n");
    k::native_mmvq_set_one_pass(0);
    return taken;
}
void expect(const char* name, bool want, int taken) {
    if (want && taken == 0) { ++g_unchecked; std::printf("%s: never took a one-pass kernel: NOT CHECKED\n", name); }
    if (!want && taken != 0) { ++g_fail; std::printf("%s: took a one-pass kernel FAIL\n", name); }
}

int copies_for(size_t bytes) { return (int) std::min<size_t>(24, (size_t) (160u << 20) / bytes + 1); }

void dense(const char* name, int type, int n_in, int n_out, cudaStream_t s, bool bench, bool one_pass = true) {
    std::mt19937 rng(1000u * (unsigned) type + (unsigned) (n_in + n_out));
    const auto host = random_rows(type, n_out, n_in, rng);
    std::vector<uint8_t*> w((size_t) (bench ? copies_for(host.size()) : 1));
    for (auto& p : w) p = upload(host);
    void* xq = random_q8_1(8, n_in, rng, s);
    float* y = upload(std::vector<float>((size_t) 8 * n_out));
    // one column and several columns are different kernels: each must have been taken
    int single = 0, multi = 0;
    for (int cols = 1; cols <= 8; ++cols)
        (cols == 1 ? single : multi) += compare(name, cols, 1, y, (size_t) cols * n_out, s, bench, [&](int r) {
            k::native_mmvq(type, w[(size_t) r % w.size()], xq, y, n_in, n_out, cols, s);
        });
    expect(name, one_pass, single);
    expect(name, one_pass, multi);
    for (auto* p : w) cudaFree(p);
    cudaFree(xq);
    cudaFree(y);
}

// a window of `tokens` rows with 8 experts each: groups of 1..tokens entries, every output row written once
void experts(int gu, int down, int tokens, cudaStream_t s, bool bench) {
    constexpr int64_t H = 2048, FF = 512;
    std::mt19937 rng(77u * (unsigned) down + (unsigned) tokens);
    const k::NativeExpertLayout L = k::native_expert_layout(gu, down, H, FF);
    const int cap = tokens * 8;
    auto blob = random_rows(gu, 2 * FF, H, rng);
    const auto dn = random_rows(down, H, FF, rng);
    blob.insert(blob.end(), dn.begin(), dn.end());
    if (blob.size() != (size_t) L.bytes) { std::fprintf(stderr, "blob size\n"); std::exit(2); }
    std::vector<int32_t> start(1, 0), dst((size_t) cap), tok((size_t) cap);
    while (start.back() < cap) start.push_back(std::min<int32_t>(cap, start.back() + 1 + (int32_t) (rng() % (unsigned) tokens)));
    const int32_t groups = (int32_t) start.size() - 1;
    for (int e = 0; e < cap; ++e) { dst[(size_t) e] = e; tok[(size_t) e] = (int32_t) (rng() % (unsigned) tokens); }
    std::shuffle(dst.begin(), dst.end(), rng);
    start.resize((size_t) cap + 1, cap);
    const size_t slot = (blob.size() + 255) & ~(size_t) 255;
    const int sets = bench ? copies_for(slot * (size_t) groups) : 1;
    uint8_t* arena = nullptr;
    ck(cudaMalloc(&arena, slot * (size_t) groups * (size_t) sets), "malloc arena");
    std::vector<unsigned long long*> ptr;
    for (int c = 0; c < sets; ++c) {
        std::vector<unsigned long long> p((size_t) cap, 0);
        for (int g = 0; g < groups; ++g) {
            uint8_t* d = arena + slot * (size_t) (c * groups + g);
            ck(cudaMemcpy(d, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
            p[(size_t) g] = (unsigned long long) d;
        }
        ptr.push_back(upload(p));
    }
    int32_t *d_start = upload(start), *d_n = upload(std::vector<int32_t>{groups}), *d_dst = upload(dst), *d_tok = upload(tok);
    void* xq = random_q8_1(tokens, H, rng, s);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::native_expert_scratch_bytes(cap, FF)), "malloc scratch");
    float* y = upload(std::vector<float>((size_t) cap * H));
    char name[64];
    std::snprintf(name, sizeof name, "experts down %s 512->2048, %d groups", down == 12 ? "Q4_K" : "Q5_K", (int) groups);
    k::native_expert_set_mode(8, 0);
    const int taken = compare(name, tokens, 2, y, (size_t) cap * H, s, bench, [&](int r) {
        k::native_expert_grouped(L, ptr[(size_t) r % ptr.size()], d_start, d_n, d_dst, d_tok, cap, cap, xq, scratch, y, s, 0);
    });
    if (taken != 2) { ++g_unchecked; std::printf("%s: %d of 2 modes took a one-pass kernel: NOT CHECKED\n", name, taken); }
    k::native_expert_set_mode(-1, 0);
    for (auto* p : ptr) cudaFree(p);
    cudaFree(arena); cudaFree(d_start); cudaFree(d_n); cudaFree(d_dst); cudaFree(d_tok); cudaFree(xq); cudaFree(scratch); cudaFree(y);
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) argc; (void) argv;
    std::printf("native_one_pass_parity: the kernels are in the RDNA builds only\n");
    return 77;
#else
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    // before the first kernel call reads them: the kernels under test, and the counts one_pass_launches() reads
    for (const char* v : {"STRATA_RDNA_Q6K=0", "STRATA_DISPATCH_STATS=1"}) putenv(const_cast<char*>(v));
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) { std::printf("no GPU\n"); return 77; }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    dense("Q5_K 2048->8192 (attn_qkv)", 13, 2048, 8192, s, bench);
    dense("Q5_K 2048->4096 (attn_gate)", 13, 2048, 4096, s, bench);
    dense("Q4_K 2048->4096", 12, 2048, 4096, s, bench);
    dense("IQ4_XS 2560->10240 (attn_qkv)", 23, 2560, 10240, s, bench);
    dense("IQ4_XS 2560->640 (shared gate)", 23, 2560, 640, s, bench);
    dense("IQ4_NL 640->2560 (shared down)", 20, 640, 2560, s, bench);
    if (!bench) {
        dense("Q5_K 2048->517 (odd rows)", 13, 2048, 517, s, false);
        dense("IQ4_XS 2560->517 (odd rows)", 23, 2560, 517, s, false);
        dense("Q4_K 1024->2048 (below)", 12, 1024, 2048, s, false);
        dense("Q5_K 1024->2048 (below)", 13, 1024, 2048, s, false);
        dense("IQ4_XS 4096->1024 (at)", 23, 4096, 1024, s, false);
        dense("IQ4_NL 2048->640 (at)", 20, 2048, 640, s, false);
        dense("Q5_K 4096->512 (two passes)", 13, 4096, 512, s, false, false);
    }
    for (int tokens : {1, 2, 3, 5, 8}) {
        experts(23, 12, tokens, s, bench);
        if (!bench) experts(23, 13, tokens, s, false);
    }
    cudaStreamDestroy(s);
    std::printf("native_one_pass_parity: %s\n", g_fail ? "FAILED" : g_unchecked ? "NOT CHECKED (see above)" : "ok");
    return g_fail ? 1 : g_unchecked ? 77 : 0;
#endif
}
