// tests/hip/prefill_q8_direct_parity.cpp - the prompt GEMM that reads packed Q8_0 weights (STRATA_PF_DIRECT_Q=1) on the gfx11 matrix cores,
// against the same weights as FP16: the same bits.  Random inputs, activation row strides, beta 0 and 1.  Synthetic, no model.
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
    setenv("STRATA_PF_GEMM_MIN_N", "32", 1);   // the FP16 product must take the narrow cases too
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::printf("packed Q8_0 prompt GEMM SKIPPED: %s has no gfx11 matrix cores\n", prop.gcnArchName);
        return 77;
    }
    int bad = 0, n_cases = 0;
    uint32_t seed = 1;
    for (const int64_t T : {64, 300})
        for (const int64_t N : {128, 640, 1024, 2048, 4096})
            for (const int64_t K : {64, 640, 2048}) {
                bad += packed_q8_case(T, N, K, (n_cases & 1) ? K + 64 : K, (n_cases & 2) ? 1.0f : 0.0f, ++seed);
                ++n_cases;
            }
    std::printf("packed Q8_0 prompt GEMM: %d cases, %d failures\n", n_cases, bad);
    return bad == 0 ? 0 : 1;
}
