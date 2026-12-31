// tests/hip/prefill_small_t_bench.cpp - STRATA_WMMA_SMALL_T: hipBLASLt (Gemm::f16 / Gemm::bf16) against Strata's WMMA
// kernel on the narrow prompt projections (T = 1 .. 16 tokens).  A measurement tool, run by hand on an idle card with the
// server's STRATA_HIPBLASLT_TUNING; not a test.  Both sides are timed on zeroed inputs; prefill_wmma_gemm_parity checks
// the WMMA results.
#include <hip/hip_runtime.h>

#include "strata/prefill/gemm.hpp"
#include "wmma_gemm.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(call) do { const hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(2); } } while (0)

namespace {

template <class F>
double median_us(hipStream_t stream, F&& launch) {
    constexpr int kRuns = 15, kReps = 20;
    double t[kRuns];
    for (int r = 0; r < kRuns; ++r) {
        CHECK(hipStreamSynchronize(stream));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReps; ++i) launch();
        CHECK(hipStreamSynchronize(stream));
        t[r] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
    }
    for (int i = 1; i < kRuns; ++i)
        for (int j = i; j > 0 && t[j] < t[j - 1]; --j) { const double v = t[j]; t[j] = t[j - 1]; t[j - 1] = v; }
    return t[kRuns / 2];
}

}  // namespace

int main() {
    for (const char* name : {"STRATA_WMMA_SMALL_T", "STRATA_WMMA_GEMM"}) {
        const char* v = std::getenv(name);
        if (v != nullptr && v[0] != 0 && v[0] != '0') {
            std::fprintf(stderr, "unset %s: the Gemm side must be hipBLASLt\n", name);
            return 2;
        }
    }
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(stream, 1 << 20, err)) { std::fprintf(stderr, "Gemm::init: %s\n", err.c_str()); return 2; }

    constexpr int64_t kMaxT = 16, kMaxN = 12288, kMaxK = 6144;
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    CHECK(hipMalloc(&x, kMaxT * kMaxK * sizeof(uint16_t)));
    CHECK(hipMalloc(&w, kMaxN * kMaxK * sizeof(uint16_t)));
    CHECK(hipMalloc(&y, kMaxT * kMaxN * sizeof(float)));
    CHECK(hipMemset(x, 0, kMaxT * kMaxK * sizeof(uint16_t)));
    CHECK(hipMemset(w, 0, kMaxN * kMaxK * sizeof(uint16_t)));

    const struct { int64_t n, k; } shapes[] = {{256, 2048}, {2048, 2048}, {4096, 2048}, {12288, 2048}, {2048, 6144}};
    std::printf("%5s %6s %5s %3s %12s %12s %8s\n", "type", "N", "K", "T", "hipBLASLt us", "WMMA us", "ratio");
    for (const bool bf16 : {false, true}) {
        for (const auto& s : shapes) {
            for (const int64_t T : {1, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
                const double lt = median_us(stream, [&] {
                    if (bf16) gemm.bf16(x, w, y, T, s.n, s.k, s.n, 0.0f);
                    else gemm.f16(x, w, y, T, s.n, s.k, s.n, 0.0f);
                });
                bool ran = true;
                const double wm = median_us(stream, [&] {
                    ran = (bf16 ? strata_wmma_gemm_bf16(x, w, y, T, s.n, s.k, s.n, 0.0f, stream)
                                : strata_wmma_gemm_f16(x, w, y, T, s.n, s.k, s.n, 0.0f, stream)) && ran;
                });
                if (!ran) { std::printf("%5s %6lld %5lld %3lld  the WMMA kernel declined\n", bf16 ? "bf16" : "f16", (long long) s.n, (long long) s.k, (long long) T); continue; }
                std::printf("%5s %6lld %5lld %3lld %12.1f %12.1f %8.2f\n", bf16 ? "bf16" : "f16", (long long) s.n,
                            (long long) s.k, (long long) T, lt, wm, lt / wm);
            }
        }
    }
    CHECK(hipFree(x));
    CHECK(hipFree(w));
    CHECK(hipFree(y));
    CHECK(hipStreamDestroy(stream));
    return 0;
}
