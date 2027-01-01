// src/core/dflash2_small_bench.cpp - time of each of the drafter's small kernels, back to back (graph-free), on dummy data.
//
//     dflash2_small_bench [iters]
//
// It also compares, byte for byte, the inputs and outputs that the opt-in variants share with the default path (exit code 1 on a difference).
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace strata::kernels;

static float* dev(size_t n, float v = 0.5f) {
    float* p;
    cudaMalloc((void**) &p, n * 4);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = v * (float) ((i * 2654435761u >> 12) % 1000) / 1000.0f + 0.01f;
    cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice);
    return p;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int N = 2560, B = 8, I = 7680;
    float *h = dev(B * N), *xn = dev(B * N), *o = dev(B * N), *dyn = dev(B * 640), *base = dev(4 * N), *gamma = dev(I), *gate = dev(B * I), *up = dev(B * I);
    float *q = dev(B * 4096), *k = dev(B * 1024), *qn = dev(B * 4096), *kb = dev(B * 1024), *tab = dev(B * 128), *xd = dev(5 * N / 32 * 8);
    float *kr = dev((size_t) 2064 * 1024), *vr = dev((size_t) 2064 * 1024), *lg = dev((size_t) 7 * 106299), *tv = dev(7 * 16), *scr = dev(7 * 64 * 32), *hp = dev(7 * 256);
    uint8_t* xq;
    cudaMalloc((void**) &xq, 5 * N * 8 + 4096);
    cudaMemset(xq, 1, 5 * N * 8);
    int32_t *pos, *tok, *outt;
    float* outp;
    cudaMalloc((void**) &pos, 64);
    cudaMalloc((void**) &tok, 7 * 16 * 4);
    cudaMalloc((void**) &outt, 64);
    cudaMalloc((void**) &outp, 64);
    int32_t hpos[16] = {100, 101, 102, 103, 104, 105, 106, 107};
    cudaMemcpy(pos, hpos, 64, cudaMemcpyHostToDevice);
    cudaMemset(tok, 0, 7 * 16 * 4);
    uint16_t* cb;
    cudaMalloc((void**) &cb, (size_t) 1000 * 256 * 2);
    cudaMemset(cb, 0, (size_t) 1000 * 256 * 2);
    float* part;
    cudaMalloc((void**) &part, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    cudaMemset(part, 0, (size_t) kDf2MaxChunks * 8 * 32 * 130 * 4);
    uint8_t* w;
    cudaMalloc((void**) &w, (size_t) 640 * N * 34 / 32);
    cudaMemset(w, 1, (size_t) 640 * N * 34 / 32);
    float* y = dev(8 * 640);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto time = [&](const char* name, const std::function<void()>& f) {
        f();
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("%-28s %7.2f us\n", name, 1000.0 * ms / iters);
    };
    time("rms_quant (8 x 2560)", [&] { df2_rms_quant(h, gamma, xn, B, N, 1e-6f, xq, xd, nullptr); });
    time("conv_quant", [&] { df2_conv_quant(xn, dyn, 640, base, B, N, 16, xq, xd, nullptr); });
    time("conv_rms_quant", [&] { df2_conv_rms_quant(o, dyn, 640, base, h, gamma, xn, B, N, 16, 1e-6f, xq, xd, nullptr); });
    time("swiglu_quant (8 x 7680)", [&] { df2_swiglu_quant(gate, up, B, I, xq, xd, nullptr); });
    time("quant_rows (8 x 4096)", [&] { df2_quant_rows(q, 4096, B, xq, xd, nullptr); });
    time("norm_rope_qk", [&] { df2_norm_rope_qk(q, k, gamma, gamma, tab, qn, kb, B, 32, 8, 1e-6f, nullptr); });
    time("kv_ring (3 rows)", [&] { df2_kv_ring(k, k, gamma, pos, tab, kr, vr, 2064, 3, 8, 1e-6f, nullptr); });
    time("rope_table (8)", [&] { df2_rope_table(pos, 8, 10000.0f, tab, nullptr); });
    int bad = 0;
    auto host = [](const void* p, size_t bytes) {
        std::vector<uint8_t> h(bytes);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
        return h;
    };
    auto same = [&](const char* what, bool ok) {
        std::printf("%-28s %s\n", what, ok ? "the same bytes" : "DIFFERENT");
        bad += ok ? 0 : 1;
    };
    {   // STRATA_DF2_SELQ_REUSE: rows 1..7 as the fused kernel quantizes them (all 8 rows of the block) against df2_quant_rows on the rows it stored
        float* fn = dev(B * N);
        uint8_t* xq2;
        cudaMalloc((void**) &xq2, 5 * N * 8 + 4096);
        float* xd2 = dev(5 * N / 32 * 8);
        df2_conv_rms_quant(o, dyn, 640, base, h, gamma, fn, B, N, 16, 1e-6f, xq, xd, nullptr);
        df2_quant_rows(fn + N, N, B - 1, xq2, xd2, nullptr);
        same("selector rows reused: values", host(xq + N, (size_t) (B - 1) * N) == host(xq2, (size_t) (B - 1) * N));
        same("selector rows reused: scales", host(xd + N / 32, (size_t) (B - 1) * (N / 32) * 4) == host(xd2, (size_t) (B - 1) * (N / 32) * 4));
    }
    time("topk (7 x 106299)", [&] { df2_topk(lg, 106299, nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv, tok, nullptr); });
    {   // STRATA_DF2_TOPK_REG: the register kernels against the shared-memory ones: plain, with an index map and ties, and a short vocabulary with -inf rows
        constexpr int V = 106299, R = 7;
        std::vector<float> lh((size_t) R * V);
        std::vector<int32_t> map((size_t) V);
        for (size_t i = 0; i < lh.size(); ++i) { uint32_t x = (uint32_t) i * 2654435761u; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; lh[i] = (float) (x & 0xffffff) / 1048576.0f - 8.0f; }
        for (int i = 0; i < V; ++i) map[(size_t) i] = 3 * i + 1;
        float *cl = dev((size_t) R * V), *tv1 = dev(R * 16), *tv2 = dev(R * 16);
        int32_t *dmap = reinterpret_cast<int32_t*>(dev((size_t) V)), *tk1 = reinterpret_cast<int32_t*>(dev(R * 16)), *tk2 = reinterpret_cast<int32_t*>(dev(R * 16));
        cudaMemcpy(dmap, map.data(), map.size() * 4, cudaMemcpyHostToDevice);
        const char* names[3] = {"topk in registers", "  index map, ties", "  1000 tokens, -inf"};
        for (int mode = 0; mode < 3; ++mode) {
            const int n = mode == 2 ? 1000 : V;
            if (mode == 1) for (size_t i = 0; i < lh.size(); i += 7) lh[i] = 9.5f;
            if (mode == 2) for (size_t i = 0; i < lh.size(); ++i) if (i % 1000 >= 9) lh[i] = -INFINITY;
            cudaMemcpy(cl, lh.data(), lh.size() * 4, cudaMemcpyHostToDevice);
            df2_topk_variant(0);
            df2_topk(cl, n, mode == 1 ? dmap : nullptr, R, reinterpret_cast<uint32_t*>(scr), tv1, tk1, nullptr);
            df2_topk_variant(1);
            df2_topk(cl, n, mode == 1 ? dmap : nullptr, R, reinterpret_cast<uint32_t*>(scr), tv2, tk2, nullptr);
            same(names[mode], host(tv1, R * 16 * 4) == host(tv2, R * 16 * 4) && host(tk1, R * 16 * 4) == host(tk2, R * 16 * 4));
        }
        for (int v = 0; v < 2; ++v) {
            df2_topk_variant(v);
            time(v ? "topk, registers" : "topk, shared memory", [&] { df2_topk(lg, V, nullptr, R, reinterpret_cast<uint32_t*>(scr), tv1, tk1, nullptr); });
        }
        df2_topk_variant(-1);
    }
    cudaMemset(tok, 0, 7 * 16 * 4);   // df2_topk left ids up to 106298 here, the codebook below has 1000 rows
    time("select (7 rows)", [&] { df2_select(hp, tv, tok, cb, cb, 256, 7, tok, outt, outp, nullptr); });
    time("conv (resid)", [&] { df2_conv(o, dyn, 640, base, h, h, B, N, 16, nullptr); });
    time("attention merge+quant only", [&] { df2_attention(q, kr, vr, kr, vr, pos, 2064, 2048, part, xq, xd, nullptr); });
    Df2Mat m{w, y, 640};
    time("gemm 640 x 2560 (tiny)", [&] { df2_gemm(&m, 1, xq, xd, N, 8, nullptr); });
    std::printf("dflash2_small_bench: %s\n", bad ? "FAILED, a variant differs" : "ok");
    return bad ? 1 : 0;
}
