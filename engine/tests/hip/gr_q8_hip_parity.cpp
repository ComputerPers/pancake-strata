// tests/hip/gr_q8_hip_parity.cpp - STRATA_GR_DOWN_HIP / STRATA_GR_UP_HIP (kernels/cuda/fused_gr.cu, AlligatorDan's Q8_0 hyper-connection kernels)
// against the default Q8_0 read.  The kernel choice is read once a process, so the program starts itself once per arm and compares the outputs.
// Every output of every token: R (in place), rs, inject_out, mixed and the q8_1 image of mixed; 1 to 8 tokens, with and without the previous
// layer's residual, inject rows absent, BF16 or Q8_0.  Synthetic data, no model.
//
//   hip_gr_q8_hip_parity        exit 0: every value within 2e-5 of the largest one of its output (it prints how many differ in any bit);
//                               1: a larger difference; 77: not a gfx11 card (or Windows: no arms there)
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr, TM = 8;
constexpr float kTol = 2e-5f;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_gr_q8_hip_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <class T> T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return (T*) p;
}
// random Q8_0 blocks: a small FP16 scale (0x1000..0x17ff: 2^-11 .. 2^-10) and any int8
std::vector<uint8_t> q8_blocks(size_t values, std::mt19937& rng) {
    std::vector<uint8_t> o(values / 32 * 34);
    for (size_t b = 0; b < values / 32; ++b) {
        const uint16_t h = (uint16_t) (0x1000u | (rng() & 0x7ffu));
        std::memcpy(&o[b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) o[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255u) - 127);
    }
    return o;
}

struct Piece { int T, apply, inject, what; uint32_t n; };   // what: 0 R, 1 rs, 2 inject_out, 3 mixed, 4 the q8_1 image (n = bytes / 4 for all)

int dump(const char* path) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return 2;
    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn((size_t) D);
    for (float& v : R) v = nd(rng);
    for (float& v : bo) v = 0.5f * nd(rng);
    for (float& v : inj) v = nd(rng);
    for (float& v : wn) v = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (uint16_t& v : wi) { const float x = 0.02f * nd(rng); uint32_t u; std::memcpy(&u, &x, 4); v = (uint16_t) (u >> 16); }
    float *dR = up(R), *dbo = up(bo), *dinj = up(inj), *dwn = up(wn);
    uint16_t* dwi = up(wi);
    uint8_t *qd = up(q8_blocks((size_t) LR * D, rng)), *qu = up(q8_blocks((size_t) D * LR, rng)), *qi = up(q8_blocks((size_t) HC * D, rng));
    float* dxn = up(std::vector<float>((size_t) TM * D)), *dlo = up(std::vector<float>((size_t) TM * LR)), *drs = up(std::vector<float>((size_t) TM * HC));
    float* dio = up(std::vector<float>((size_t) TM * HC)), *dmix = up(std::vector<float>((size_t) TM * N));
    uint8_t* dq = up(std::vector<uint8_t>((size_t) TM * (N / 32) * 36));
    unsigned* dcnt = up(std::vector<unsigned>((size_t) (N / 32)));
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    for (int T = 1; T <= TM; ++T)
        for (int apply = 0; apply < 2; ++apply)
            for (int inject = 0; inject < 3; ++inject) {
                K::FusedGrArgs a[TM];
                for (int t = 0; t < T; ++t) {
                    a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply != 0;
                    a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                    a[t].w_norm = dwn; a[t].q8_down = qd; a[t].q8_up = qu;
                    a[t].w_inject = inject == 1 ? dwi : nullptr; a[t].q8_inject = inject == 2 ? qi : nullptr;
                    a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
                    a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
                    a[t].q8_mixed = dq + (size_t) t * (N / 32) * 36; a[t].q8_cnt = dcnt;
                }
                ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
                ck(cudaMemset(drs, 0, (size_t) TM * HC * 4), "rs"); ck(cudaMemset(dio, 0, (size_t) TM * HC * 4), "inject");
                ck(cudaMemset(dmix, 0, (size_t) TM * N * 4), "mixed"); ck(cudaMemset(dq, 0, (size_t) TM * (N / 32) * 36), "q8_1");
                K::fused_gr_read_multi(a, T, dxn, s);
                ck(cudaStreamSynchronize(s), "read");
                const void* src[5] = {dR, drs, dio, dmix, dq};
                const size_t words[5] = {(size_t) T * D, (size_t) T * HC, (size_t) T * HC, (size_t) T * N, (size_t) T * (N / 32) * 9};
                for (int w = 0; w < 5; ++w) {
                    std::vector<uint32_t> h(words[w]);
                    ck(cudaMemcpy(h.data(), src[w], h.size() * 4, cudaMemcpyDeviceToHost), "download");
                    const Piece p{T, apply, inject, w, (uint32_t) h.size()};
                    if (std::fwrite(&p, sizeof p, 1, f) != 1 || std::fwrite(h.data(), 4, h.size(), f) != h.size()) return 2;
                }
            }
    return std::fclose(f) == 0 ? 0 : 2;
}

float half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e != 0 ? std::ldexp(1.0f + (float) m / 1024.0f, e - 15) : std::ldexp((float) m / 1024.0f, -14);
    return (h & 0x8000u) != 0 ? -v : v;
}
// the values an output stands for: the float itself, or a q8_1 group's 32 dequantized values
std::vector<float> values(const Piece& p, const std::vector<uint32_t>& w) {
    std::vector<float> v;
    if (p.what != 4) { v.resize(w.size()); std::memcpy(v.data(), w.data(), w.size() * 4); return v; }
    const uint8_t* b = (const uint8_t*) w.data();
    for (size_t g = 0; g < w.size() / 9; ++g) {
        uint16_t h;
        std::memcpy(&h, b + g * 36, 2);
        for (int i = 0; i < 32; ++i) v.push_back(half(h) * (float) (int8_t) b[g * 36 + 4 + i]);
    }
    return v;
}

int compare(const char* name, const std::string& ref, const std::string& arm) {
    std::FILE *a = std::fopen(ref.c_str(), "rb"), *b = std::fopen(arm.c_str(), "rb");
    if (!a || !b) { std::printf("%s: no output\n", name); if (a) std::fclose(a); if (b) std::fclose(b); return 1; }
    size_t bits = 0, total = 0;
    int bad = 0;
    float worst = 0.0f;
    Piece p{}, q{};
    while (std::fread(&p, sizeof p, 1, a) == 1) {
        if (std::fread(&q, sizeof q, 1, b) != 1 || std::memcmp(&p, &q, sizeof p) != 0) { ++bad; break; }
        std::vector<uint32_t> x(p.n), y(p.n);
        if (std::fread(x.data(), 4, p.n, a) != p.n || std::fread(y.data(), 4, p.n, b) != p.n) { ++bad; break; }
        for (uint32_t i = 0; i < p.n; ++i) bits += x[i] != y[i];
        total += p.n;
        const std::vector<float> vx = values(p, x), vy = values(p, y);
        float mx = 0.0f, d = 0.0f;
        bool finite = true;
        for (size_t i = 0; i < vx.size(); ++i) {
            finite = finite && std::isfinite(vx[i]) && std::isfinite(vy[i]);
            mx = std::max(mx, std::fabs(vx[i])); d = std::max(d, std::fabs(vx[i] - vy[i]));
        }
        // one step of the q8_1 image is 1/127 of the group's largest value: a value at a rounding edge may move by it
        const float tol = p.what == 4 ? 1.0f / 100.0f : kTol, rel = mx > 0.0f ? d / mx : d;
        if (p.what != 4) worst = std::max(worst, rel);
        if (!finite || !(rel <= tol)) {
            if (bad++ < 5) std::printf("%s: T %d apply %d inject %d output %d: largest difference %.3g of the largest value\n", name, p.T, p.apply, p.inject, p.what, (double) rel);
        }
    }
    std::fclose(a);
    std::fclose(b);
    if (total == 0) ++bad;
    std::printf("%-24s %zu of %zu words differ in a bit, largest relative difference %.3g: %s\n", name, bits, total, (double) worst, bad ? "FAILED" : (bits ? "ok" : "ok, bitwise"));
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    (void) argc; (void) argv; (void) &dump; (void) &compare;
    return 77;
#else
    if (argc == 3 && std::string(argv[1]) == "--dump") return dump(argv[2]);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !K::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) { std::printf("hip_gr_q8_hip_parity: skipped, needs a gfx11 card\n"); return 77; }
    struct Arm { const char *name, *env; };
    const Arm arms[] = {{"default", ""}, {"GR_DOWN_HIP=1", "STRATA_GR_DOWN_HIP=1"}, {"GR_DOWN_HIP=2", "STRATA_GR_DOWN_HIP=2"},
                        {"GR_DOWN_HIP=1 RPW=4", "STRATA_GR_DOWN_HIP=1 STRATA_GR_DOWN_RPW=4"}, {"GR_UP_HIP=1", "STRATA_GR_UP_HIP=1"}, {"GR_UP_HIP=2", "STRATA_GR_UP_HIP=2"},
                        {"GR_UP_HIP=3", "STRATA_GR_UP_HIP=3"}, {"GR_DOWN_HIP=2 UP_HIP=3", "STRATA_GR_DOWN_HIP=2 STRATA_GR_UP_HIP=3"}};
    const std::string base = std::string(argv[0]) + ".out.";
    int bad = 0, i = 0;
    for (const Arm& arm : arms) {
        const std::string out = base + std::to_string(i);
        const std::string cmd = std::string("env -u STRATA_GR_DOWN_HIP -u STRATA_GR_UP_HIP -u STRATA_GR_DOWN_RPW STRATA_GR_RDNA=0 STRATA_QFUSE_HC_LOCAL=1 ") + arm.env + " '" + argv[0] + "' --dump '" + out + "'";
        if (std::system(cmd.c_str()) != 0) { std::printf("%s: the run failed\n", arm.name); ++bad; }
        else if (i > 0) bad += compare(arm.name, base + "0", out);
        if (i > 0) std::remove(out.c_str());
        ++i;
    }
    std::remove((base + "0").c_str());
    return bad ? 1 : 0;
#endif
}
