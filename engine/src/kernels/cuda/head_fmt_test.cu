// src/kernels/cuda/head_fmt_test.cu - the output head kernels of head_fmt.hpp (Q5_K, IQ4_XS, Q6_K, Q4_K) against native_mmvq:
//   1. the head product of 1 to 8 columns, bit for bit against native_mmvq run column by column, and its time next to native_mmvq's own
//      pass over the columns and native_mmvq_il's;
//   2. the two-stage pick from the 2-bit copy against the exact argmax on peaked heads (an activation = a row plus noise): 99 % at least.
// NVIDIA builds only; synthetic, no model:  head_fmt_test [HEAD_ROWS] [DRAFT_ROWS]
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/head_fmt.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T>
T* dev(size_t n, const char* what) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), what);
    return static_cast<T*>(p);
}
// the time of what `run` records on the stream
template <class R>
float timed(cudaStream_t s, R&& run) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    ck(cudaEventRecord(a, s), "event");
    run();
    ck(cudaEventRecord(b, s), "event");
    ck(cudaStreamSynchronize(s), "run");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms;
}
struct Fmt {
    int type, block_bytes, d_at, m_at;   // the block's half scale, and its half min (-1: none)
    const char* name;
};
}  // namespace

int main(int argc, char** argv) {
    using namespace strata::kernels;
    const int n_in = 2560, n_head = argc > 1 ? std::atoi(argv[1]) : 20000, n_draft = argc > 2 ? std::atoi(argv[2]) : 10007;
    const Fmt fmts[] = {{13, 176, 0, 2, "Q5_K"}, {23, 136, 0, -1, "IQ4_XS"}, {14, 210, 208, -1, "Q6_K"}, {12, 144, 0, 2, "Q4_K"}};
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    int bad = 0;
    if (head_fmt(8) != nullptr) { std::printf("head_fmt(8): kernels for a format without them\n"); ++bad; }
    for (const Fmt& f : fmts) {
        const HeadFmt* h = head_fmt(f.type);
        if (h == nullptr || h->type != f.type) { std::printf("%s: no kernels\n", f.name); ++bad; continue; }
        const int rows = std::max(n_head, n_draft);
        const size_t bytes = (size_t) (n_in / 256) * f.block_bytes * rows;
        std::vector<uint8_t> w(bytes);
        for (auto& b : w) b = (uint8_t) rng();
        for (size_t b = 0; b < bytes / f.block_bytes; ++b) {   // finite scales of a plausible size
            const __half d = __float2half(0.004f * (1.0f + 0.3f * std::fabs(nd(rng)))), m = __float2half(0.002f * std::fabs(nd(rng)));
            std::memcpy(&w[b * f.block_bytes + f.d_at], &d, 2);
            if (f.m_at >= 0) std::memcpy(&w[b * f.block_bytes + f.m_at], &m, 2);
        }
        uint8_t* dw = dev<uint8_t>(bytes + 256, "weights");
        ck(cudaMemcpy(dw, w.data(), bytes, cudaMemcpyHostToDevice), "upload");

        for (int nc = 1; nc <= 8; ++nc) {
            std::vector<float> x((size_t) n_in * nc);
            for (auto& v : x) v = nd(rng);
            float* dx = dev<float>(x.size(), "x");
            uint8_t* xq = dev<uint8_t>(native_q8_1_bytes(n_in, nc), "xq");
            uint8_t* xil = dev<uint8_t>(native_q8_1_il_bytes(n_in, nc), "xil");
            const size_t ny = (size_t) n_head * nc, col = (size_t) (n_in / 32) * 36;
            float *ref = dev<float>(ny, "y"), *old = dev<float>(ny, "y"), *y = dev<float>(ny, "y");
            ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
            native_quantize_q8_1(dx, xq, n_in, nc, s);
            for (int j = 0; j < nc; ++j) native_mmvq(f.type, dw, xq + j * col, ref + (size_t) j * n_head, n_in, n_head, 1, s);
            const bool il = nc >= 2 && native_mmvq_il_supported(f.type, nc, n_head);
            if (il) native_q8_1_interleave(xq, xil, n_in, nc, s);
            float t_old = 1e30f, t_il = 1e30f, t_new = 1e30f;
            bool ran = true;
            for (int rep = 0; rep < 5; ++rep) {
                t_old = std::min(t_old, timed(s, [&] { native_mmvq(f.type, dw, xq, old, n_in, n_head, nc, s); }));
                if (il) t_il = std::min(t_il, timed(s, [&] { native_mmvq_il(f.type, dw, xq, xil, old, n_in, n_head, nc, s); }));
                t_new = std::min(t_new, timed(s, [&] { ran = ran && h->gemv(dw, xq, y, n_in, n_head, nc, s); }));
            }
            std::vector<float> a(ny), b(ny);
            ck(cudaMemcpy(a.data(), ref, ny * sizeof(float), cudaMemcpyDeviceToHost), "read");
            ck(cudaMemcpy(b.data(), y, ny * sizeof(float), cudaMemcpyDeviceToHost), "read");
            const bool same = ran && std::memcmp(a.data(), b.data(), ny * sizeof(float)) == 0;
            std::printf("%-6s %d column(s): native_mmvq %.3f ms, il %.3f ms, new %.3f ms - %s\n", f.name, nc, t_old, il ? t_il : 0.0f, t_new,
                        same ? "the one-column kernel's bits" : ran ? "DIFFERENT" : "REFUSED");
            bad += !same;
            for (void* p : {(void*) dx, (void*) xq, (void*) xil, (void*) ref, (void*) old, (void*) y}) cudaFree(p);
        }

        // the pick: the copy's capacity is above its rows, and every 97th row holds no token
        const int64_t cap = n_draft + 100;
        uint8_t* copy = dev<uint8_t>(h->proxy_bytes(cap), "copy");
        uint8_t* scratch = dev<uint8_t>(h->proxy_scratch_bytes(cap), "scratch");
        ck(cudaMemset(scratch, 0, h->proxy_scratch_bytes(cap)), "scratch");
        float *dx = dev<float>(n_in, "x"), *y = dev<float>(n_draft, "y"), *prob = dev<float>(1, "prob");
        uint8_t* xq = dev<uint8_t>(native_q8_1_bytes(n_in, 1), "xq");
        int32_t *map = dev<int32_t>(n_draft, "map"), *id = dev<int32_t>(1, "id");
        std::vector<int32_t> ids(n_draft);
        for (int r = 0; r < n_draft; ++r) ids[r] = r % 97 == 96 ? -1 : r + 5;
        ck(cudaMemcpy(map, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "map");
        h->proxy_pack(dw, 0, n_draft, copy, cap, s);
        const int trials = 200;
        int agree = 0;
        float t_old = 0.0f, t_new = 0.0f, worst = 0.0f;
        std::vector<float> x(n_in), hy(n_draft);
        for (int k = 0; k < trials; ++k) {
            int target = (int) (rng() % (unsigned) n_draft);
            if (ids[target] < 0) --target;
            dequant_f32(f.type, dw, target, 1, n_in, dx, s);
            ck(cudaStreamSynchronize(s), "row");
            ck(cudaMemcpy(x.data(), dx, n_in * sizeof(float), cudaMemcpyDeviceToHost), "row");
            const float norm = std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0f) / n_in) + 1e-9f;
            for (auto& v : x) v = v / norm + 1.5f * nd(rng);
            ck(cudaMemcpy(dx, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice), "x");
            native_quantize_q8_1(dx, xq, n_in, 1, s);
            const float a = timed(s, [&] { native_mmvq(f.type, dw, xq, y, n_in, n_draft, 1, s); });
            bool ran = false;
            const float b = timed(s, [&] { ran = h->proxy_top1(copy, dw, xq, n_draft, cap, map, id, prob, scratch, s); });
            if (k > 0) { t_old += a; t_new += b; }
            ck(cudaMemcpy(hy.data(), y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost), "y");
            int best = -1, got = -1;
            for (int r = 0; r < n_draft; ++r) if (ids[r] >= 0 && (best < 0 || hy[r] > hy[best])) best = r;
            double sum = 0.0;
            for (int r = 0; r < n_draft; ++r) if (ids[r] >= 0) sum += std::exp((double) hy[r] - hy[best]);
            float p = 0.0f;
            ck(cudaMemcpy(&got, id, sizeof got, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(&p, prob, sizeof p, cudaMemcpyDeviceToHost), "prob");
            if (ran && got == ids[best]) { ++agree; worst = std::max(worst, std::fabs(p - (float) (1.0 / sum))); }
        }
        std::printf("%-6s pick of %d rows: the exact argmax %d/%d times, probability off by %.4f at most; %.3f ms next to %.3f ms for the product alone\n",
                    f.name, n_draft, agree, trials, worst, t_new / (trials - 1), t_old / (trials - 1));
        bad += agree < trials * 99 / 100;
        for (void* p : {(void*) copy, (void*) scratch, (void*) dx, (void*) y, (void*) prob, (void*) xq, (void*) map, (void*) id, (void*) dw}) cudaFree(p);
    }
    std::printf("head_fmt_test: %d failures\n", bad);
    cudaStreamDestroy(s);
    return bad ? 1 : 0;
}
