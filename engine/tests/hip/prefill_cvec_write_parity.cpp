// STRATA_PF_CVEC_FUSE_TOK: the steered layer's write with the MoE combine and / or the next half's inject in it (gr_write_norm_rs_tok_kernel, FUSE_CVEC)
// against the separate kernels, on both backends.  GPU, synthetic, no model; 77 without a device.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;

uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf16_to_f32_host(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(1);
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    if (!h.empty() && !ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload")) std::exit(1);
}

int fails = 0;

// Reference: moe_combine + gr_write_cvec_norm_rs.
// The vector's dot product is summed in another order: within rounding, not bitwise.  mode 0 project, 1 add; on 0: the request runs unsteered.
void check_cvec_write(int64_t T, int64_t ldx, int mode, int on, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t rows = T * KU;
    auto rnd = [&](size_t n, float s, float o = 0.0f) { std::vector<float> v(n); for (auto& x : v) x = o + s * nd(g); return v; };
    const auto Dm = rnd((size_t) rows * N, 0.5f), mw = rnd((size_t) rows, 0.2f), shared = rnd((size_t) T * N, 0.5f), sg = rnd((size_t) T, 2.0f);
    const auto R0 = rnd((size_t) T * D, 1.0f), inj = rnd((size_t) T * HC, 2.0f), wn = rnd((size_t) D, 0.25f, 0.5f);
    auto v = rnd((size_t) N, 1.0f);
    double nn = 0.0;
    for (float x : v) nn += (double) x * x;
    for (auto& x : v) x = (float) (x / std::sqrt(nn));
    std::vector<int32_t> slot((size_t) rows);
    for (int64_t i = 0; i < rows; ++i) slot[(size_t) i] = (int32_t) i;
    std::shuffle(slot.begin(), slot.end(), g);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : wi) x = f32_to_bf16_host(nd(g) * 0.2f);
    const std::vector<float> s_l = {0.8f};
    const std::vector<int> on_l = {on};
    const float eps = 1e-6f;

    float *d_Dm = dalloc<float>(Dm.size()), *d_mw = dalloc<float>(mw.size()), *d_sh = dalloc<float>(shared.size()), *d_sg = dalloc<float>(sg.size());
    float *d_bo = dalloc<float>(shared.size()), *d_R = dalloc<float>(R0.size()), *d_inj = dalloc<float>(inj.size()), *d_wn = dalloc<float>(wn.size());
    float *d_v = dalloc<float>(v.size()), *d_s = dalloc<float>(1), *d_rs = dalloc<float>((size_t) T * HC), *d_io = dalloc<float>((size_t) T * HC);
    int32_t* d_slot = dalloc<int32_t>(slot.size());
    int* d_on = dalloc<int>(1);
    uint16_t *d_wi = dalloc<uint16_t>(wi.size()), *d_x = dalloc<uint16_t>((size_t) T * ldx);
    up(d_Dm, Dm); up(d_mw, mw); up(d_sh, shared); up(d_sg, sg); up(d_inj, inj); up(d_wn, wn); up(d_v, v); up(d_s, s_l);
    up(d_slot, slot); up(d_on, on_l); up(d_wi, wi);
    strata::prefill::moe_combine(d_Dm, d_slot, d_mw, d_sh, d_sg, d_bo, T, nullptr);

    struct Out { std::vector<float> R, rs, io; std::vector<uint16_t> x; };
    auto run = [&](auto fn) {
        up(d_R, R0);
        ck(cudaMemset(d_x, 0, (size_t) T * ldx * 2), "memset");
        const bool ran = fn();
        ck(cudaDeviceSynchronize(), "cvec_write");
        Out o{std::vector<float>(R0.size()), std::vector<float>((size_t) T * HC), std::vector<float>((size_t) T * HC), std::vector<uint16_t>((size_t) T * ldx)};
        ck(cudaMemcpy(o.R.data(), d_R, o.R.size() * 4, cudaMemcpyDeviceToHost), "dl");
        ck(cudaMemcpy(o.rs.data(), d_rs, o.rs.size() * 4, cudaMemcpyDeviceToHost), "dl");
        ck(cudaMemcpy(o.io.data(), d_io, o.io.size() * 4, cudaMemcpyDeviceToHost), "dl");
        ck(cudaMemcpy(o.x.data(), d_x, o.x.size() * 2, cudaMemcpyDeviceToHost), "dl");
        if (!ran) o.R.assign(o.R.size(), NAN);
        return o;
    };
    const Out ref = run([&] {
        strata::prefill::gr_write_cvec_norm_rs(d_R, d_bo, d_inj, HC, d_v, d_s, d_on, mode, d_wn, eps, d_rs, d_x, T, nullptr, nullptr, ldx, false);
        return true;
    });
    auto err = [](const std::vector<float>& a, const std::vector<float>& b) {
        double e = 0.0, m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) { e = std::max(e, std::isfinite(a[i]) ? std::fabs((double) a[i] - b[i]) : 1e30); m = std::max(m, std::fabs((double) b[i])); }
        return e / std::max(m, 1e-30);
    };
    auto verdict = [&](const char* name, const Out& o, bool with_inj) {
        double xe = 0.0, xm = 0.0, ie = 0.0, im = 0.0;
        for (size_t i = 0; i < o.x.size(); ++i) {
            const double b = bf16_to_f32_host(ref.x[i]);
            xe = std::max(xe, std::fabs(bf16_to_f32_host(o.x[i]) - b)); xm = std::max(xm, std::fabs(b));
        }
        for (int64_t t = 0; with_inj && t < T; ++t)
            for (int j = 0; j < HC; ++j) {
                double acc = 0.0;
                for (int k = 0; k < D; ++k) acc += (double) bf16_to_f32_host(o.x[(size_t) t * ldx + k]) * (double) bf16_to_f32_host(wi[(size_t) j * D + k]);
                ie = std::max(ie, std::fabs((double) o.io[(size_t) t * HC + j] - acc)); im = std::max(im, std::fabs(acc));
            }
        const double eR = err(o.R, ref.R), ers = err(o.rs, ref.rs), ex = xe / std::max(xm, 1e-30), ei = ie / std::max(im, 1e-30);
        const bool ok = eR < 1e-5 && ers < 1e-5 && ex <= 1.0 / 128 && ei < 1e-5;   // x: BF16, one step where a value sits on a rounding edge
        std::printf("cvec write %-14s T=%-5lld mode %d on %d: R %.2e rs %.2e x %.2e inj %.2e %s\n", name, (long long) T, mode, on, eR, ers, ex, ei, ok ? "ok" : "FAIL");
        fails += ok ? 0 : 1;
    };
    verdict("inject", run([&] {
        return strata::prefill::gr_write_cvec_norm_rs_inject(d_R, d_bo, d_inj, HC, d_v, d_s, d_on, mode, d_wn, d_wi, eps, d_rs, d_x, d_io, T, nullptr, nullptr, ldx, false);
    }), true);
    verdict("combine", run([&] {
        return strata::prefill::gr_combine_f32_write_cvec_norm_rs(d_R, d_Dm, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_v, d_s, d_on, mode, d_wn, eps, d_rs, d_x, T, nullptr,
                                                                  nullptr, ldx, false);
    }), false);
    verdict("combine+inject", run([&] {
        return strata::prefill::gr_combine_f32_write_cvec_norm_rs_inject(d_R, d_Dm, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_v, d_s, d_on, mode, d_wn, d_wi, eps, d_rs, d_x,
                                                                         d_io, T, nullptr, nullptr, ldx, false);
    }), true);
    for (void* q : {(void*) d_Dm, (void*) d_mw, (void*) d_sh, (void*) d_sg, (void*) d_bo, (void*) d_R, (void*) d_inj, (void*) d_wn, (void*) d_v, (void*) d_s, (void*) d_rs,
                    (void*) d_io, (void*) d_slot, (void*) d_on, (void*) d_wi, (void*) d_x})
        ck(cudaFree(q), "free");
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if constexpr ((N & 3) != 0) {
        std::printf("SKIP: the kernel takes a row width that is a multiple of 4\n");
        return 77;
    }
    uint32_t seed = 31;
    for (const int64_t T : {64, 513, 2048})
        for (const int mode : {0, 1})
            for (const int on : {1, 0}) check_cvec_write(T, T == 64 ? D : D + 64, mode, on, seed++);
    std::printf(fails == 0 ? "PASS\n" : "FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
