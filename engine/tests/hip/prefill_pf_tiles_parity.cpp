// tests/hip/prefill_pf_tiles_parity.cpp - the prompt GEMM's small tiles (STRATA_PF_BK64_SMALL_TILES=1) on the gfx11 matrix cores.
//
// 1. Inputs that are exact in FP16 and in the FP32 sum (k / 16, |k| <= 8, K <= 2048): the product must equal the CPU's, bit for bit,
//    for every tile the switch chooses, with row strides, beta 0 and 1, T and N that do not fill the last tile, and guards behind Y.
// 2. Random inputs: the first N rows of a product of 4096 rows (kernel_bk64, the default kernel) against the same rows as a product
//    of N rows (the small tiles): the same bits, because every kernel adds k in the same order.
// 3. The product that reads packed Q8_0 (STRATA_PF_DIRECT_Q) against the same weights as FP16: the same bits.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "strata/kernels/gfx_arch.hpp"
#include "wmma_gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { HIP_CHECK(hipMalloc(&p, bytes)); }
    ~Buffer() { (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <typename T> void put(const std::vector<T>& v) { HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
    template <typename T> void get(std::vector<T>& v) const { HIP_CHECK(hipMemcpy(v.data(), p, v.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};

uint16_t half_bits(float v) { const __half h = __float2half_rn(v); return static_cast<__half_raw>(h).x; }

constexpr float kGuard = -999.5f;

int exact_case(int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldw, int64_t ldy, float beta, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(-8, 8);
    std::vector<int> xi((size_t) (T * K)), wi((size_t) (N * K));
    std::vector<uint16_t> x((size_t) (T * ldx), half_bits(777.0f)), w((size_t) (N * ldw), half_bits(777.0f));
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) { const int v = d(rng); xi[(size_t) (t * K + k)] = v; x[(size_t) (t * ldx + k)] = half_bits(v / 16.0f); }
    for (int64_t n = 0; n < N; ++n) for (int64_t k = 0; k < K; ++k) { const int v = d(rng); wi[(size_t) (n * K + k)] = v; w[(size_t) (n * ldw + k)] = half_bits(v / 16.0f); }
    std::vector<float> y((size_t) (T * ldy + 64), kGuard), y0;
    for (int64_t t = 0; t < T; ++t) for (int64_t n = 0; n < N; ++n) y[(size_t) (t * ldy + n)] = beta == 0.0f ? -888.25f : (float) ((t * 5 + n * 3) % 17 - 8) / 16.0f;
    y0 = y;
    Buffer dx(x.size() * 2), dw(w.size() * 2), dy(y.size() * 4);
    dx.put(x); dw.put(w); dy.put(y);
    if (!strata_pf_gemm_f16_ld((const uint16_t*) dx.p, ldx, (const uint16_t*) dw.p, ldw, (float*) dy.p, T, N, K, ldy, beta, nullptr)) {
        std::fprintf(stderr, "FAIL: T=%ld N=%ld K=%ld was declined\n", (long) T, (long) N, (long) K);
        return 1;
    }
    HIP_CHECK(hipDeviceSynchronize());
    dy.get(y);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < ldy; ++n) {
            const size_t i = (size_t) (t * ldy + n);
            float ref = kGuard;
            if (n < N) {
                int64_t sum = 0;
                for (int64_t k = 0; k < K; ++k) sum += (int64_t) xi[(size_t) (t * K + k)] * wi[(size_t) (n * K + k)];
                ref = (float) sum / 256.0f + (beta == 0.0f ? 0.0f : y0[i]);
            }
            if (y[i] != ref) {
                std::fprintf(stderr, "FAIL: T=%ld N=%ld K=%ld ldy=%ld beta=%.0f at (%ld, %ld): got %.9g, expected %.9g\n",
                             (long) T, (long) N, (long) K, (long) ldy, beta, (long) t, (long) n, y[i], ref);
                return 1;
            }
        }
    for (size_t i = (size_t) (T * ldy); i < y.size(); ++i)
        if (y[i] != kGuard) { std::fprintf(stderr, "FAIL: T=%ld N=%ld K=%ld wrote behind Y\n", (long) T, (long) N, (long) K); return 1; }
    return 0;
}

int same_bits_case(int64_t T, int64_t K) {
    constexpr int64_t kWide = 4096;
    std::mt19937 rng(7u);
    std::normal_distribution<float> d(0.0f, 0.4f);
    std::vector<uint16_t> x((size_t) (T * K)), w((size_t) (kWide * K));
    for (auto& v : x) v = half_bits(d(rng));
    for (auto& v : w) v = half_bits(d(rng));
    Buffer dx(x.size() * 2), dw(w.size() * 2), da((size_t) (T * kWide) * 4), db((size_t) (T * kWide) * 4);
    dx.put(x); dw.put(w);
    std::vector<float> a((size_t) (T * kWide)), b((size_t) (T * kWide));
    if (!strata_pf_gemm_f16((const uint16_t*) dx.p, (const uint16_t*) dw.p, (float*) da.p, T, kWide, K, kWide, 0.0f, nullptr)) return 1;
    HIP_CHECK(hipDeviceSynchronize());
    da.get(a);
    int bad = 0;
    for (const int64_t N : {128, 320, 512, 1000, 1024, 2048, 3072}) {
        if (!strata_pf_gemm_f16((const uint16_t*) dx.p, (const uint16_t*) dw.p, (float*) db.p, T, N, K, kWide, 0.0f, nullptr)) return 1;
        HIP_CHECK(hipDeviceSynchronize());
        db.get(b);
        int64_t differ = 0;
        for (int64_t t = 0; t < T; ++t) for (int64_t n = 0; n < N; ++n) differ += std::memcmp(&a[(size_t) (t * kWide + n)], &b[(size_t) (t * kWide + n)], 4) != 0;
        std::printf("  T=%ld N=%ld K=%ld: %ld of %ld values differ from the 256-row tile\n", (long) T, (long) N, (long) K, (long) differ, (long) (T * N));
        bad += differ != 0;
    }
    return bad;
}

int packed_q8_case(int64_t T, int64_t N, int64_t K, int64_t ldx, float beta, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dx(0.0f, 0.4f);
    std::uniform_int_distribution<int> dq(-128, 127);
    std::uniform_real_distribution<float> dd(-0.02f, 0.02f);
    const int64_t nb = K / 32, ldy = N + 3;
    std::vector<uint16_t> x((size_t) (T * ldx), half_bits(777.0f)), d((size_t) (N * nb)), w((size_t) (N * K));
    std::vector<int8_t> q((size_t) (N * K));
    for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) x[(size_t) (t * ldx + k)] = half_bits(dx(rng));
    for (auto& v : d) v = half_bits(dd(rng));
    for (auto& v : q) v = (int8_t) dq(rng);
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k) {
            const __half_raw raw{d[(size_t) (n * nb + k / 32)]};
            w[(size_t) (n * K + k)] = half_bits((float) q[(size_t) (n * K + k)] * __half2float(__half(raw)));
        }
    std::vector<float> a((size_t) (T * ldy), 0.25f), b(a);
    Buffer bx(x.size() * 2), bq(q.size()), bd(d.size() * 2), bw(w.size() * 2), ya(a.size() * 4), yb(b.size() * 4);
    bx.put(x); bq.put(q); bd.put(d); bw.put(w); ya.put(a); yb.put(b);
    if (!strata_pf_gemm_f16_ld((const uint16_t*) bx.p, ldx, (const uint16_t*) bw.p, K, (float*) ya.p, T, N, K, ldy, beta, nullptr) ||
        !strata_pf_gemm_f16_q8p((const uint16_t*) bx.p, ldx, (const int8_t*) bq.p, (const uint16_t*) bd.p, (float*) yb.p, T, N, K, ldy, beta, nullptr)) {
        std::fprintf(stderr, "FAIL: packed Q8_0 T=%ld N=%ld K=%ld was declined\n", (long) T, (long) N, (long) K);
        return 1;
    }
    HIP_CHECK(hipDeviceSynchronize());
    ya.get(a); yb.get(b);
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i) differ += std::memcmp(&a[i], &b[i], 4) != 0;
    if (differ) std::fprintf(stderr, "FAIL: packed Q8_0 T=%ld N=%ld K=%ld: %zu of %zu values differ from the FP16 weight\n", (long) T, (long) N, (long) K, differ, a.size());
    return differ != 0;
}

}  // namespace

int main() {
    setenv("STRATA_PF_BK64_SMALL_TILES", "1", 1);
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::printf("small prompt GEMM tiles SKIPPED: %s has no gfx11 matrix cores\n", prop.gcnArchName);
        return 77;
    }
    int bad = 0, n_cases = 0;
    uint32_t seed = 1;
    for (const int64_t T : {64, 100, 513})
        for (const int64_t N : {128, 191, 512, 640, 1000, 1024, 1153, 2048, 4095, 4096})
            for (const int64_t K : {64, 192, 2048}) {
                const bool pad = (n_cases & 1) != 0;
                bad += exact_case(T, N, K, pad ? K + 64 : K, pad ? K + 64 : K, pad ? N + 5 : N, (n_cases & 2) ? 1.0f : 0.0f, ++seed);
                ++n_cases;
            }
    bad += same_bits_case(300, 2048);
    for (const int64_t T : {64, 300})
        for (const int64_t N : {128, 640, 1024, 2048, 4096})
            for (const int64_t K : {64, 640, 2048}) {
                bad += packed_q8_case(T, N, K, (n_cases & 1) ? K + 64 : K, (n_cases & 2) ? 1.0f : 0.0f, ++seed);
                ++n_cases;
            }
    std::printf("small prompt GEMM tiles: %d cases, %d failures\n", n_cases, bad);
    return bad == 0 ? 0 : 1;
}
