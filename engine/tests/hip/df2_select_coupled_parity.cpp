// tests/hip/df2_select_coupled_parity.cpp - STRATA_DF2_COUPLED's selector walk (kernels/cuda/dflash2.cu select_walk_coupled_kernel, AlligatorDan's
// coupled draft sampling).  Synthetic codebooks and candidates, no model:
//   1. with the sampling values switched off (meta[6] = 0, a greedy request) its tokens and probabilities are df2_select's, bit for bit;
//   2. switched on, every row's token is the one df2_coupled_pick gives on the host from the same pair scores, seed and position, and the
//      probability agrees to 1e-5 (device and host exp / log differ in the last bits).
//
//   hip_df2_select_coupled_parity     exit 0: both hold; 1: not
#include "strata/core/coupled_draft.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

constexpr int R = 256, V = 4096, ROWS = 7, K = 16;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "hip_df2_select_coupled_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
template <class T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
template <class T> void down(std::vector<T>& h, const T* d) { ck(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "download"); }

}  // namespace

int main() {
    std::mt19937_64 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> cb((size_t) V * R);
    for (auto& c : cb) { const float f = nd(rng) * 0.12f; uint32_t u; std::memcpy(&u, &f, 4); c = (uint16_t) (u >> 16); }
    uint16_t* d_cb = dev<uint16_t>(cb.size());
    up(d_cb, cb);
    float *d_hp = dev<float>((size_t) ROWS * R), *d_un = dev<float>(ROWS * K), *d_pair = dev<float>((1 + (ROWS - 1) * K) * K), *d_p0 = dev<float>(ROWS), *d_p1 = dev<float>(ROWS);
    int32_t *d_tok = dev<int32_t>(ROWS * K), *d_in = dev<int32_t>(2), *d_meta = dev<int32_t>(strata::core::kDf2CoupledMeta), *d_t0 = dev<int32_t>(ROWS), *d_t1 = dev<int32_t>(ROWS);
    int bad = 0, drawn_other = 0, rows_on = 0;
    for (int it = 0; it < 400; ++it) {
        const int rows = 1 + it % ROWS;
        std::vector<float> hp((size_t) ROWS * R), un(ROWS * K), pair((1 + (ROWS - 1) * K) * K), p0(ROWS), p1(ROWS);
        std::vector<int32_t> tok(ROWS * K), in(2), meta(strata::core::kDf2CoupledMeta), t0(ROWS), t1(ROWS);
        for (auto& x : hp) x = nd(rng);
        for (auto& x : un) x = nd(rng) * 1.5f;
        for (int i = 0; i < ROWS; ++i) for (int j = 0; j < K; ++j) tok[(size_t) (i * K + j)] = (int32_t) ((rng() % (V / K)) * K + (uint64_t) j);
        in[0] = (int32_t) (rng() % V);
        in[1] = (int32_t) (rng() % 200000);
        const uint64_t seed = rng();
        meta[0] = (int32_t) (uint32_t) seed;
        meta[1] = (int32_t) (uint32_t) (seed >> 32);
        meta[2] = strata::core::df2_coupled_bits(0.4f + 0.1f * (float) (it % 9));
        meta[3] = strata::core::df2_coupled_bits(it % 3 ? 0.95f : 1.0f);
        meta[4] = strata::core::df2_coupled_bits(it % 4 ? 0.0f : 0.05f);
        meta[5] = it % 5 ? 0 : 8;
        up(d_hp, hp); up(d_un, un); up(d_tok, tok); up(d_in, in);
        for (const int on : {0, 1}) {
            meta[6] = on;
            up(d_meta, meta);
            k::df2_select(d_hp, d_un, d_tok, d_cb, d_cb, R, rows, d_in, d_t0, d_p0, nullptr, false, d_pair);
            k::df2_select_coupled(d_hp, d_un, d_tok, d_cb, d_cb, R, rows, d_in, d_in + 1, d_meta, d_t1, d_p1, nullptr, false, d_pair);
            ck(cudaDeviceSynchronize(), "run");
            down(t0, d_t0); down(p0, d_p0); down(t1, d_t1); down(p1, d_p1); down(pair, d_pair);
            if (!on) {
                // one row alone: df2_select takes its serial kernel, whose sums the pair kernel repeats bit for bit
                if (std::memcmp(t0.data(), t1.data(), (size_t) rows * 4) != 0 || std::memcmp(p0.data(), p1.data(), (size_t) rows * 4) != 0) {
                    if (++bad <= 10) std::printf("  FAIL off: case %d (%d rows) is not df2_select's\n", it, rows);
                }
                continue;
            }
            int b = 0;
            for (int i = 0; i < rows; ++i) {
                int ord[K];
                double w[K];
                float p = 0.0f;
                const int j = strata::core::df2_coupled_pick(&pair[(size_t) (b * K)], &tok[(size_t) (i * K)], meta.data(), (uint64_t) in[1] + (uint64_t) i, ord, w, &p);
                ++rows_on;
                if (j < 0 || t1[(size_t) i] != tok[(size_t) (i * K + j)] || std::fabs(p1[(size_t) i] - p) > 1e-5f) {
                    if (++bad <= 10) std::printf("  FAIL on: case %d row %d: token %d p %.6f, host %d p %.6f\n", it, i, t1[(size_t) i], p1[(size_t) i], j < 0 ? -1 : tok[(size_t) (i * K + j)], p);
                    break;
                }
                drawn_other += t1[(size_t) i] != t0[(size_t) i];
                b = 1 + i * K + j;
            }
        }
    }
    std::printf("hip_df2_select_coupled_parity: %d drawn rows, %d of them not the argmax walk's token, %d failed: %s\n", rows_on, drawn_other, bad, bad == 0 && drawn_other > 0 ? "PASS" : "FAIL");
    return bad == 0 && drawn_other > 0 ? 0 : 1;
}
