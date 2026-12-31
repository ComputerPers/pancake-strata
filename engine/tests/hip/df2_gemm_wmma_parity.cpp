// tests/hip/df2_gemm_wmma_parity.cpp - STRATA_DF2_GEMM_WMMA=1 (kernels/cuda/dflash2.cu, AlligatorDan's FP16 matrix-core GEMM of the DFlash2 drafter)
// against the integer kernels of the same launch, for Q8_0 and Q4_0 matrices.  The matrix cores take the activations rounded to FP16 (11 bits), so the
// results are close, not bitwise: the test asks for 1e-3 of the largest output and prints the largest and the RMS difference.  One column, and a
// launch of fewer than 256 rows, must stay on the integer kernels bit for bit.  Synthetic data, no model.
//
//   hip_df2_gemm_wmma_parity [--time]     exit 0: within the bound; 1: not; 77: not a gfx11 card
#include "strata/kernels/dflash2.hpp"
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

namespace k = strata::kernels;
namespace {

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_df2_gemm_wmma_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 4096), "malloc");
    return (T*) p;
}
// ggml blocks with an FP16 scale of 2^-9 .. 2^-8 (Q8_0: 34 bytes, Q4_0: 18 bytes) and random codes, all of them used
std::vector<uint8_t> blocks(size_t count, bool q4, std::mt19937& rng) {
    const size_t bytes = q4 ? 18 : 34;
    std::vector<uint8_t> o(count * bytes);
    for (size_t b = 0; b < count; ++b) {
        const uint16_t h = (uint16_t) (0x1800u | (rng() & 0x3ffu) | ((rng() & 1u) << 15));
        std::memcpy(&o[b * bytes], &h, 2);
        for (size_t i = 2; i < bytes; ++i) o[b * bytes + i] = q4 ? (uint8_t) rng() : (uint8_t) (int8_t) ((int) (rng() % 255u) - 127);
    }
    return o;
}

struct Case { int n_in; std::vector<int> n_out; };

}  // namespace

int main(int argc, char** argv) {
    const bool timed = argc > 1 && std::string(argv[1]) == "--time";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !k::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::printf("hip_df2_gemm_wmma_parity: skipped, needs a gfx11 card\n");
        return 77;
    }
#if defined(_WIN32)
    _putenv_s("STRATA_DF2_GEMM_WMMA", "1");
#else
    setenv("STRATA_DF2_GEMM_WMMA", "1", 1);
#endif
    std::mt19937 rng(20261207);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const Case cases[] = {{2560, {256}}, {2560, {4096, 1024, 1024}}, {2560, {7680, 7680}}, {4096, {2560}}, {7680, {2560}}, {12800, {2560}}, {2048, {4096, 512}}, {2560, {64, 32}}};
    constexpr int C = 17;
    int bad = 0;
    for (const bool q4 : {false, true})
        for (const Case& cs : cases) {
            const int n_in = cs.n_in, nb = n_in / 32, nm = (int) cs.n_out.size();
            int rows = 0;
            std::vector<void*> w((size_t) nm);
            std::vector<float*> y((size_t) nm);
            for (int m = 0; m < nm; ++m) {
                const int n_out = cs.n_out[(size_t) m];
                rows += n_out;
                const std::vector<uint8_t> b = blocks((size_t) n_out * nb, q4, rng);
                uint8_t* tmp = dev<uint8_t>(b.size());
                ck(cudaMemcpy(tmp, b.data(), b.size(), cudaMemcpyHostToDevice), "blocks");
                int8_t* t = dev<int8_t>(b.size());
                const size_t codes = (size_t) n_out * n_in / (q4 ? 2 : 1);
                if (q4) k::df2_q4_tile(tmp, t, t + codes, n_in, (int64_t) n_out * nb, nullptr);
                else k::df2_q8_tile(tmp, t, t + codes, n_in, (int64_t) n_out * nb, nullptr);
                ck(cudaDeviceSynchronize(), "tile");
                ck(cudaFree(tmp), "free");
                w[(size_t) m] = t;
                y[(size_t) m] = dev<float>((size_t) C * n_out);
            }
            std::vector<float> x((size_t) C * n_in);
            for (float& v : x) v = nd(rng);
            float* dx = dev<float>(x.size());
            int8_t* xq = dev<int8_t>(x.size());
            float* xd = dev<float>((size_t) C * nb);
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
            k::df2_quant_rows(dx, n_in, C, xq, xd, nullptr);
            for (const int ncols : {1, 2, 3, 5, 7, 8, 16, C}) {
                std::vector<float> out[2];
                double us[2] = {0, 0};
                k::Df2Mat mats[3];
                for (int m = 0; m < nm; ++m) mats[m] = k::Df2Mat{w[(size_t) m], y[(size_t) m], cs.n_out[(size_t) m], q4};
                for (int arm = 0; arm < 2; ++arm) {   // 0: an integer kernel by number, 1: the one the switch picks
                    k::df2_gemm_variant(arm == 0 ? 2 : 0);
                    for (int m = 0; m < nm; ++m) ck(cudaMemset(y[(size_t) m], 0xff, (size_t) C * cs.n_out[(size_t) m] * 4), "clear");
                    k::df2_gemm(mats, nm, xq, xd, n_in, ncols, nullptr);
                    ck(cudaDeviceSynchronize(), "gemm");
                    for (int m = 0; m < nm; ++m) {
                        std::vector<float> h((size_t) ncols * cs.n_out[(size_t) m]);
                        ck(cudaMemcpy(h.data(), y[(size_t) m], h.size() * 4, cudaMemcpyDeviceToHost), "download");
                        out[arm].insert(out[arm].end(), h.begin(), h.end());
                    }
                    if (timed) {
                        cudaEvent_t a, b;
                        ck(cudaEventCreate(&a), "event"); ck(cudaEventCreate(&b), "event");
                        ck(cudaEventRecord(a), "event");
                        for (int i = 0; i < 200; ++i) k::df2_gemm(mats, nm, xq, xd, n_in, ncols, nullptr);
                        ck(cudaEventRecord(b), "event"); ck(cudaEventSynchronize(b), "event");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, a, b), "event");
                        us[arm] = 1e3 * ms / 200;
                        ck(cudaEventDestroy(a), "event"); ck(cudaEventDestroy(b), "event");
                    }
                }
                double big = 0, worst = 0, sq = 0, ref = 0;
                bool finite = true;
                for (size_t i = 0; i < out[0].size(); ++i) {
                    finite = finite && std::isfinite(out[0][i]) && std::isfinite(out[1][i]);
                    const double d = (double) out[1][i] - (double) out[0][i];
                    big = std::max(big, std::fabs((double) out[0][i])); worst = std::max(worst, std::fabs(d));
                    sq += d * d; ref += (double) out[0][i] * (double) out[0][i];
                }
                const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
                const bool integer = ncols == 1 || rows < 256;   // the switch leaves these alone
                const bool ok = finite && (integer ? same : worst <= 1e-3 * big);
                if (!ok) ++bad;
                std::printf("%s n_in %5d rows %5d cols %2d: largest %.2e, rms %.2e of the output%s", q4 ? "Q4_0" : "Q8_0", n_in, rows, ncols, worst / std::max(big, 1e-30),
                            std::sqrt(sq / std::max(ref, 1e-30)), same ? ", bitwise" : "");
                if (timed) std::printf(" | %.1f -> %.1f us", us[0], us[1]);
                std::printf("  %s\n", ok ? "ok" : "FAILED");
            }
            k::df2_gemm_variant(0);
            for (void* p : w) ck(cudaFree(p), "free");
            for (float* p : y) ck(cudaFree(p), "free");
            ck(cudaFree(dx), "free"); ck(cudaFree(xq), "free"); ck(cudaFree(xd), "free");
        }
    std::printf("hip_df2_gemm_wmma_parity: %d failed\n", bad);
    return bad ? 1 : 0;
}
