// tests/hip/router_fused_parity.cpp - STRATA_ROUTER_FUSED=1 on HIP for 1 .. 8 rows (rows 2 .. 4: fork Alon-W/Strata
// e08436b44): the fused BF16 router GEMV + gate + top-8 (+ all-resident plan) against the separate calls the engine makes
// with the switch off - bf16_gemv_fp32_mmvf_multi, native_router_topk_logits and resident_plan.  Synthetic, no model.
// Logits and gate within 1e-5 of their scale (bit differences are printed), ids and the plan equal, weights within 1e-6.
#include <hip/hip_runtime.h>

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { const hipError_t e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(2); } } while (0)

namespace k = strata::kernels;

namespace {

constexpr int N = 2048, NE = 256, K = 8, kMaxT = 8;
constexpr long long kCapx = kMaxT * K;
constexpr size_t kPlanInts = 16 * kCapx + 64;

uint16_t bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) ((u + 0x8000u) >> 16); }

template <class T> T* device(size_t n) {
    T* d = nullptr;
    CHECK(hipMalloc(&d, n * sizeof(T)));
    CHECK(hipMemset(d, 0, n * sizeof(T)));
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}
template <class T> void up(T* d, const std::vector<T>& h) { CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice)); }

// the largest |a - b| over the largest |b|, and the number of elements whose bits differ
double rel_diff(const std::vector<float>& a, const std::vector<float>& b, int& bits) {
    double d = 0, s = 1e-30;
    bits = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
        s = std::max(s, (double) std::fabs(b[i]));
        bits += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    return d / s;
}

}  // namespace

int main() {
    setenv("STRATA_RDNA23", "1", 1);
    setenv("STRATA_ROUTER_FUSED", "1", 1);
    if (!k::router_gemv_and_plan_256x8_enabled()) {
        std::printf("SKIP: the fused router is off on this card / build\n");
        return 77;
    }
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) kMaxT * N);
    std::vector<uint16_t> hw((size_t) NE * N), haux((size_t) N);
    for (float& v : hx) v = nd(rng);
    for (uint16_t& v : hw) v = bf16(nd(rng) * 0.05f);
    for (uint16_t& v : haux) v = bf16(nd(rng) * 0.05f);

    float* x = device<float>(hx.size());
    uint16_t* w = device<uint16_t>(hw.size());
    uint16_t* waux = device<uint16_t>(haux.size());
    up(x, hx); up(w, hw); up(waux, haux);
    float *y_ref = device<float>(kMaxT * NE), *y_new = device<float>(kMaxT * NE);
    float *a_ref = device<float>(kMaxT), *a_new = device<float>(kMaxT);
    int32_t *id_ref = device<int32_t>(kMaxT * K), *id_new = device<int32_t>(kMaxT * K);
    float *wt_ref = device<float>(kMaxT * K), *wt_new = device<float>(kMaxT * K);
    int32_t *pl_ref = device<int32_t>(kPlanInts), *pl_new = device<int32_t>(kPlanInts);
    uint32_t *ctr = device<uint32_t>(1), *perr = device<uint32_t>(1);
    int32_t* res = device<int32_t>(NE);
    unsigned long long* slot_off = device<unsigned long long>(NE * 8);
    uint8_t* cache = device<uint8_t>(64);
    std::vector<int32_t> hres(NE);
    std::vector<unsigned long long> hoff(NE * 8);
    for (int e = 0; e < NE; ++e) hres[e] = NE - 1 - e;
    for (size_t i = 0; i < hoff.size(); ++i) hoff[i] = 4096ull * i;
    up(res, hres); up(slot_off, hoff);

    int fails = 0;
    for (int n = 1; n <= kMaxT; ++n) {
        for (const bool plan : {false, true}) {
            for (int32_t* p : {pl_ref, pl_new}) CHECK(hipMemset(p, 0, kPlanInts * 4));
            CHECK(hipDeviceSynchronize());
            k::bf16_gemv_fp32_mmvf_multi(x, N, w, y_ref, NE, N, NE, n, stream);
            k::bf16_gemv_fp32_mmvf_multi(x, N, waux, a_ref, 1, N, 1, n, stream);
            k::native_router_topk_logits(y_ref, id_ref, wt_ref, n, stream);
            if (plan) k::resident_plan(id_ref, n * K, K, res, NE, cache, slot_off, 4096, pl_ref, kCapx, nullptr, 0, stream, perr);
            const bool took = k::router_gemv_and_plan_256x8(x, N, w, y_new, NE, waux, a_new, 1, id_new, wt_new, n, plan,
                                                            res, cache, slot_off, 4096, pl_new, kCapx, perr, ctr, stream);
            if (!took) { std::printf("FAIL n %d plan %d: the fused kernel declined\n", n, (int) plan); ++fails; continue; }
            CHECK(hipStreamSynchronize(stream));
            int ybits = 0, abits = 0, wbits = 0;
            const double dy = rel_diff(down(y_new, (size_t) n * NE), down(y_ref, (size_t) n * NE), ybits);
            const double da = rel_diff(down(a_new, n), down(a_ref, n), abits);
            const double dw = rel_diff(down(wt_new, (size_t) n * K), down(wt_ref, (size_t) n * K), wbits);
            const bool ids_ok = down(id_new, (size_t) n * K) == down(id_ref, (size_t) n * K);
            const bool plan_ok = !plan || down(pl_new, kPlanInts) == down(pl_ref, kPlanInts);
            const bool ok = dy <= 1e-5 && da <= 1e-5 && dw <= 1e-6 && ids_ok && plan_ok && down(perr, 1)[0] == 0;
            std::printf("%s n %d plan %d: logits %.2g (%d bit diffs), gate %.2g (%d), weights %.2g (%d), ids %s, plan %s\n",
                        ok ? "PASS" : "FAIL", n, (int) plan, dy, ybits, da, abits, dw, wbits, ids_ok ? "equal" : "DIFFER",
                        plan ? (plan_ok ? "equal" : "DIFFER") : "-");
            fails += !ok;
        }
    }
    CHECK(hipStreamDestroy(stream));
    std::printf("FAILURES: %d\n", fails);
    return fails ? 1 : 0;
}
