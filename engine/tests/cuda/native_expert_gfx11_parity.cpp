// tests/cuda/native_expert_gfx11_parity.cpp - STRATA_EXPERT_GFX11=2 (the IQ3_S down experts of native_expert_grouped on the
// HALO_SUB512 form of native_down_lds_kernel, contributed by Patrick (AlligatorDan)) against the default launch.  Synthetic blobs, no model.
// Exit 0 pass, 1 fail, 77 no device or a card whose IQ3_S down rows take another kernel first (STRATA_R9700_Q4).
//
// Every down row length IQ3_S can have at 8 .. 64 items (expert FF 256 .. 2048): 16 (Qwen4-35B-A3B, FF 512) takes the 8-lane
// sub-warp form, 32 and 64 the 16-lane one, the others keep their rows.  Both launches run in one process
// (native_expert_set_gfx11) in kernel layout 8, and native_expert_gfx11_launches says which one ran.  Checked, per call:
//   - the same output words are written (the rest keeps the NaN pattern);
//   - every written value is finite, and within kRow of the row's largest default value;
//   - the RMS of the difference is within kRms of the default output's.
// The bits may differ (other lanes share a row, so other fused multiply-adds and, at 64 items, another order of
// additions), so the number of differing words is printed, not judged.
//
// --bench: instead of the checks, times the down step alone (Qwen4-35B-A3B's shape, 48 calls with their own experts in
// turn), default and switch as A B B A after one discarded pass of each, in microseconds per call.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/r9700_q4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

constexpr int kIq3s = 21;              // the ggml type of gate, up and down here
constexpr uint32_t kUnwritten = 0xFFFFFFFFu;
constexpr double kRow = 1e-4;          // largest |switch - default| of a row, over the row's largest |default|
constexpr double kRms = 1e-5;          // RMS(switch - default) / RMS(default)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

// `rows` IQ3_S rows of `n` values: random bytes (every grid index is in range), then a small finite fp16 scale at the
// start of every 256-value block (2^-13 .. 2^-6)
std::vector<uint8_t> random_rows(int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(kIq3s, n), bs = k::iq_row_bytes(kIq3s, 256);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}

void check(int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    const int T = 6, cap = T * 4, n_blobs = 9;
    const k::NativeExpertLayout L = k::native_expert_layout(kIq3s, kIq3s, H, FF);
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    uint8_t* blobs = dalloc<uint8_t>(slot * n_blobs);
    for (int b = 0; b < n_blobs; ++b) {
        // gate rows | up rows (H values each) | down rows (FF values each)
        auto blob = random_rows(2 * FF, H, rng);
        const auto down = random_rows(H, FF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
        ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    float* d_x = dalloc<float>(x.size());
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
    k::quantize_q8_1_rows(d_x, T, H, xq, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const size_t scr_bytes = k::native_expert_scratch_bytes(cap, FF);
    uint8_t* scr = dalloc<uint8_t>(scr_bytes);
    const size_t out_floats = (size_t) cap * H;
    float* out = dalloc<float>(out_floats);
    unsigned long long* ptr = dalloc<unsigned long long>(cap);
    int32_t *start = dalloc<int32_t>(cap + 1), *n = dalloc<int32_t>(1), *dst = dalloc<int32_t>(cap), *tok = dalloc<int32_t>(cap);

    // the calls: no group, one group of each size 1 .. T (the chunks of the down kernel), and several groups together
    std::vector<std::vector<int>> plans = {{}};
    for (int m = 1; m <= T; ++m) plans.push_back({m});
    plans.push_back({1, 2, 3, 4, 5, 6});
    plans.push_back({4, 4, 4, 4, 4, 4});
    plans.push_back({1, 1, 1, 1, 1, 1, 1, 1, 1});

    int calls = 0, bad = 0;
    size_t written = 0, differing = 0;
    double worst_row = 0, se = 0, sr = 0;
    for (const auto& sizes : plans) {
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, 0), ds(cap), tk(cap);
        std::uniform_int_distribution<int> pick(0, T - 1);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (p.size() % n_blobs)));
            st.push_back(st.back() + m);
        }
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);   // scattered rows of `out`
        for (auto& t : tk) t = pick(rng);
        const int ng = (int) p.size();
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "tok");

        auto run = [&](int on) {
            ck(cudaMemset(out, 0xFF, out_floats * 4), "memset");
            ck(cudaMemset(scr, 0, scr_bytes), "memset");
            k::native_expert_set_gfx11(on);
            const long long before = k::native_expert_gfx11_launches();
            k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, 0);
            const long long took = k::native_expert_gfx11_launches() - before;
            ck(cudaStreamSynchronize(s), "native_expert_grouped");
            if (took != (on ? 1 : 0)) {
                std::printf("  FF %lld, switch %d: %lld down launches took the switch form, expected %d  FAIL\n", (long long) FF, on, took, on);
                ++bad;
            }
            std::vector<uint32_t> o(out_floats);
            ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
            return o;
        };
        const auto ref = run(0);
        const auto got = run(1);
        ++calls;

        for (size_t r = 0; r < (size_t) cap; ++r) {
            double row_err = 0, row_ref = 0;
            for (size_t c = 0; c < (size_t) H; ++c) {
                const size_t i = r * (size_t) H + c;
                differing += ref[i] != got[i];
                if ((ref[i] == kUnwritten) != (got[i] == kUnwritten)) {
                    std::printf("  FF %lld: word %zu written by one launch only  FAIL\n", (long long) FF, i);
                    ++bad;
                    r = cap - 1;
                    break;
                }
                if (ref[i] == kUnwritten) continue;
                float a, b;
                std::memcpy(&a, &ref[i], 4);
                std::memcpy(&b, &got[i], 4);
                ++written;
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    std::printf("  FF %lld: word %zu is not finite (default %g, switch %g)  FAIL\n", (long long) FF, i, a, b);
                    ++bad;
                    r = cap - 1;
                    break;
                }
                row_err = std::max(row_err, (double) std::fabs(a - b));
                row_ref = std::max(row_ref, (double) std::fabs(a));
                se += ((double) a - b) * ((double) a - b);
                sr += (double) a * a;
            }
            if (row_err > 0) worst_row = std::max(worst_row, row_ref > 0 ? row_err / row_ref : 1.0);
        }
    }
    const double rms = sr > 0 ? std::sqrt(se / sr) : 1.0;
    if (written == 0) { std::printf("  FF %lld: nothing was written: the check checked nothing  FAIL\n", (long long) FF); ++bad; }
    if (worst_row > kRow || rms > kRms) ++bad;
    std::printf("IQ3_S down %lld x %4lld (%2lld items)  %d calls, %zu floats: %zu words differ, rms %.3e, worst row %.3e%s\n",
                (long long) H, (long long) FF, (long long) (FF / 32), calls, written, differing, rms, worst_row, bad ? "  FAIL" : "");
    g_fail += bad;

    cudaFree(blobs); cudaFree(d_x); cudaFree(xq); cudaFree(scr); cudaFree(out);
    cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
}

// ------------------------------------------------------------------------------------------------ --bench
void bench(int groups, int per_group, cudaStream_t s, std::mt19937& rng) {
    const int64_t H = 2048, FF = 512;
    const int n_blobs = 9, n_experts = 256, layers = 48, reps = 40;
    const int cap = groups * per_group;
    const k::NativeExpertLayout L = k::native_expert_layout(kIq3s, kIq3s, H, FF);
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    // 256 experts of VRAM, so the down weights of a call mostly come from memory and not from a cache
    uint8_t* arena = dalloc<uint8_t>(slot * n_experts);
    for (int b = 0; b < n_blobs; ++b) {
        auto blob = random_rows(2 * FF, H, rng);
        const auto down = random_rows(H, FF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        ck(cudaMemcpy(arena + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
    }
    for (int e = n_blobs; e < n_experts; ++e)
        ck(cudaMemcpy(arena + slot * (size_t) e, arena + slot * (size_t) (e % n_blobs), L.bytes, cudaMemcpyDeviceToDevice), "blob copy");
    std::vector<unsigned long long*> ptr;
    for (int l = 0; l < layers; ++l) {
        std::vector<unsigned long long> p;
        for (int g = 0; g < groups; ++g) p.push_back((unsigned long long) (arena + slot * (size_t) ((l * groups + g) % n_experts)));
        ptr.push_back(dalloc<unsigned long long>(p.size()));
        ck(cudaMemcpy(ptr.back(), p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
    }
    std::vector<int32_t> st(1, 0), ds(cap), tk(cap);
    for (int g = 0; g < groups; ++g) st.push_back(st.back() + per_group);
    std::iota(ds.begin(), ds.end(), 0);
    for (int e = 0; e < cap; ++e) tk[e] = e % per_group;
    int32_t *start = dalloc<int32_t>(cap + 1), *n = dalloc<int32_t>(1), *dst = dalloc<int32_t>(cap), *tok = dalloc<int32_t>(cap);
    ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(n, &groups, 4, cudaMemcpyHostToDevice), "n");
    ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
    ck(cudaMemcpy(tok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "tok");
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) per_group * H);
    for (auto& v : x) v = nd(rng);
    float* d_x = dalloc<float>(x.size());
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* xq = dalloc<uint8_t>((size_t) per_group * (H / 32) * 36);
    k::quantize_q8_1_rows(d_x, per_group, H, xq, s);
    uint8_t* scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap, FF));
    float* out = dalloc<float>((size_t) cap * H);
    // one whole call fills the q8_1 H in the scratch; the timed calls run the down step alone on it
    k::native_expert_set_mode(8, 0);
    k::native_expert_grouped(L, ptr[0], start, n, dst, tok, cap, cap, xq, scr, out, s, 0);
    k::native_expert_set_mode(8, 2);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto pass = [&](int on) {
        k::native_expert_set_gfx11(on);
        const long long before = k::native_expert_gfx11_launches();
        ck(cudaEventRecord(e0, s), "record");
        for (int r = 0; r < reps; ++r)
            for (int l = 0; l < layers; ++l) k::native_expert_grouped(L, ptr[l], start, n, dst, tok, cap, cap, xq, scr, out, s, 0);
        ck(cudaEventRecord(e1, s), "record");
        ck(cudaEventSynchronize(e1), "bench");
        const long long took = k::native_expert_gfx11_launches() - before;
        if (took != (on ? (long long) reps * layers : 0)) { std::printf("  switch %d: %lld launches took the switch form  FAIL\n", on, took); ++g_fail; }
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms * 1000.0 / (reps * layers);
    };
    pass(0);
    pass(1);   // warm-up, discarded
    const double a1 = pass(0), b1 = pass(1), b2 = pass(1), a2 = pass(0);
    const double a = 0.5 * (a1 + a2), b = 0.5 * (b1 + b2);
    std::printf("down, %2d groups x %d entries: default %.2f / %.2f us, switch %.2f / %.2f us per call; switch is %+.1f %% of the default's time\n",
                groups, per_group, a1, a2, b1, b2, 100.0 * (b - a) / a);
    k::native_expert_set_gfx11(-1);
    k::native_expert_set_mode(-1, 0);
    ck(cudaEventDestroy(e0), "event");
    ck(cudaEventDestroy(e1), "event");
    for (auto* p : ptr) cudaFree(p);
    cudaFree(arena); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok); cudaFree(d_x); cudaFree(xq); cudaFree(scr); cudaFree(out);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("native_expert_gfx11_parity: no device, skipped\n");
        return 77;
    }
    if (strata::core::r9700_q4_active()) {
        std::printf("native_expert_gfx11_parity: STRATA_R9700_Q4 gives IQ3_S down rows their own kernels, skipped\n");
        return 77;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(9581);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(8, 1, s, rng);     // one token
        bench(16, 2, s, rng);
        bench(24, 4, s, rng);    // a verify window
        cudaStreamDestroy(s);
        return g_fail ? 1 : 0;
    }
    k::native_expert_set_mode(8, 0);       // the layout the switch's kernel belongs to (the default on RDNA3 and Strix Halo)
    const int64_t H = 2048;                // Qwen4-35B-A3B's embedding width
    int shapes = 0;
    for (const int64_t FF : {256, 512, 768, 1024, 1280, 1536, 2048}) {
        if (!k::native_expert_supported(kIq3s, kIq3s, H, FF)) {
            std::printf("IQ3_S down %lld x %lld: not supported by this build, skipped\n", (long long) H, (long long) FF);
            continue;
        }
        check(H, FF, s, rng);
        ++shapes;
    }
    k::native_expert_set_gfx11(-1);
    k::native_expert_set_mode(-1, 0);
    if (shapes == 0) { std::printf("no shape was supported  FAIL\n"); ++g_fail; }
    std::printf("native_expert_gfx11_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
