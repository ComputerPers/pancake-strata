// tests/hip/q6_inplace_parity.cpp - STRATA_Q6_INPLACE=1: a Q6_K head packed inside its own allocation against the
// GGUF-layout kernels and the packed copy (STRATA_Q6_PACKED=1), bitwise, over 1-16 columns and a split 20-column call;
// the first n_out rows of it (the 2-tier draft vocabulary); and the GGUF rows rebuilt from its planes (the draft heads).
//   hip_q6_inplace_parity                 the parity checks (synthetic weights)
//   hip_q6_inplace_parity --bench N_IN    microseconds per call at the output head's size (248320 x N_IN), GGUF layout
//                                         against in place; STRATA_RDNA_Q6K=1 / 0 picks the GGUF-layout kernel
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
constexpr int kQ6K = 14, kBlock = 210, kMaxT = 20;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
// ql, qh and scales at random; d a small positive half
std::vector<uint8_t> blocks(int n_in, int n_out, uint64_t seed) {
    const size_t nb = (size_t) (n_in / 256) * (size_t) n_out;
    std::vector<uint8_t> b(nb * kBlock);
    std::mt19937_64 rng(seed);
    size_t i = 0;
    for (; i + 8 <= b.size(); i += 8) { const uint64_t v = rng(); std::memcpy(b.data() + i, &v, 8); }
    for (; i < b.size(); ++i) b[i] = (uint8_t) rng();
    for (size_t j = 0; j < nb; ++j) {
        const uint16_t d = (uint16_t) (0x1000u | (rng() & 0x3ffu));
        std::memcpy(b.data() + j * kBlock + 208, &d, 2);
    }
    return b;
}
void* upload(const std::vector<uint8_t>& h, size_t cap) {
    void* d = nullptr;
    ck(cudaMalloc(&d, cap), "malloc weights");
    ck(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice), "upload weights");
    return d;
}
struct Bench { cudaStream_t s; void* xq; float* y; };
std::vector<float> run(const Bench& b, const void* w, int n_in, int n_out, int t) {
    ck(cudaMemset(b.y, 0x5a, (size_t) t * (size_t) n_out * 4), "clear");
    k::native_mmvq(kQ6K, w, b.xq, b.y, n_in, n_out, t, b.s);
    ck(cudaStreamSynchronize(b.s), "sync");
    std::vector<float> h((size_t) t * (size_t) n_out);
    ck(cudaMemcpy(h.data(), b.y, h.size() * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}
bool same(const std::vector<float>& a, const std::vector<float>& b) { return std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    set_env("STRATA_Q6_PACKED", "1");
    set_env("STRATA_Q6_INPLACE", "1");
    if (!bench) set_env("STRATA_RDNA_Q6K", "0");   // the reference is the portable GGUF-layout kernel: rdna_q6k sums in another order
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) { std::printf("no GPU: skipped\n"); return 77; }
    if (!k::native_q6_k_inplace_enabled()) { std::printf("STRATA_Q6_INPLACE is not available here: skipped\n"); return 77; }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    int failures = 0;
    const int one = bench && argc > 2 ? std::atoi(argv[2]) : 0;
    for (const int n_in : {2048, 2560}) {
        if (bench && n_in != (one != 0 ? one : 2048)) continue;
        const int n_out = bench ? 248320 : 4099;   // 4099: the planes need padding between them
        const size_t raw = (size_t) (n_in / 256) * (size_t) n_out * kBlock, cap = k::native_q6_k_packed_bytes(n_in, n_out);
        const std::vector<uint8_t> h = blocks(n_in, n_out, 7u + (unsigned) n_in);
        std::vector<float> x((size_t) kMaxT * (size_t) n_in);
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : x) v = nd(rng);
        float* dx = nullptr;
        Bench b{s, nullptr, nullptr};
        ck(cudaMalloc(&dx, x.size() * 4), "malloc x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "upload x");
        ck(cudaMalloc(&b.xq, k::native_q8_1_bytes(n_in, 1) * kMaxT), "malloc xq");
        ck(cudaMalloc(&b.y, (size_t) kMaxT * (size_t) n_out * 4), "malloc y");
        for (int t = 0; t < kMaxT; ++t)
            k::native_quantize_q8_1(dx + (size_t) t * n_in, static_cast<uint8_t*>(b.xq) + k::native_q8_1_bytes(n_in, 1) * (size_t) t, n_in, 1, s);
        void* ref = upload(h, raw);
        void* inp = upload(h, cap);
        if (!k::native_q6_k_pack_in_place(inp, n_in, n_out, "test matrix") || !k::native_q6_k_is_inplace(inp) || k::native_q6_k_is_inplace(ref)) {
            std::printf("n_in %d: the matrix was not packed in place\n", n_in);
            return 1;
        }
        if (bench) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "event"); ck(cudaEventCreate(&e1), "event");
            for (const int t : {1, 2, 3, 4, 6, 8, 11, 16}) {
                std::vector<float> us[2];
                for (int r = 0; r < 12; ++r)   // the first round is the warm-up; the order alternates
                    for (int p = 0; p < 2; ++p) {
                        const int arm = (p + r) & 1;
                        ck(cudaEventRecord(e0, s), "record");
                        for (int i = 0; i < 10; ++i) k::native_mmvq(kQ6K, arm ? inp : ref, b.xq, b.y, n_in, n_out, t, s);
                        ck(cudaEventRecord(e1, s), "record");
                        ck(cudaEventSynchronize(e1), "event sync");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        if (r > 0) us[arm].push_back(ms * 100.0f);
                    }
                for (auto& u : us) std::sort(u.begin(), u.end());
                std::printf("n_in %d T %2d: GGUF layout %.1f us (%.1f-%.1f), in place %.1f us (%.1f-%.1f)\n", n_in, t, us[0][5], us[0].front(),
                            us[0].back(), us[1][5], us[1].front(), us[1].back());
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        } else {
            void* cop = upload(h, raw);
            if (!k::native_q6_k_pack(cop, n_in, n_out, "test copy") || k::native_q6_k_is_inplace(cop)) { std::printf("n_in %d: no packed copy\n", n_in); return 1; }
            const auto check = [&](const char* what, bool ok) { if (!ok) { ++failures; std::printf("n_in %d: %s DIFFERS\n", n_in, what); } };
            for (int t = 1; t <= kMaxT; t += t < 16 ? 1 : 4) {
                const auto r = run(b, ref, n_in, n_out, t);
                char name[64];
                std::snprintf(name, sizeof name, "in place, T %d", t);
                check(name, same(r, run(b, inp, n_in, n_out, t)));
                std::snprintf(name, sizeof name, "packed copy, T %d", t);
                check(name, same(r, run(b, cop, n_in, n_out, t)));
            }
            for (const int t : {1, 4, 11}) check("the first 2050 rows", same(run(b, ref, n_in, 2050, t), run(b, inp, n_in, 2050, t)));
            const std::vector<int32_t> ids = {0, 1, n_out - 1, 777, 2048, 777, 3};
            const size_t rb = (size_t) (n_in / 256) * kBlock;
            std::vector<uint8_t> rows(ids.size() * rb);
            bool ok = k::native_q6_k_inplace_rows(inp, ids.data(), (int64_t) ids.size(), rows.data());
            for (size_t i = 0; i < ids.size(); ++i) ok = ok && std::memcmp(rows.data() + i * rb, h.data() + (size_t) ids[i] * rb, rb) == 0;
            check("the rebuilt GGUF rows", ok);
            // all rows: what NativeHead::to_host writes when the head has to leave the card
            std::vector<int32_t> all((size_t) n_out);
            for (int r = 0; r < n_out; ++r) all[(size_t) r] = r;
            std::vector<uint8_t> back(raw);
            check("the whole matrix rebuilt", k::native_q6_k_inplace_rows(inp, all.data(), n_out, back.data()) && back == h);
            const int32_t past = n_out;
            check("a row past the end", !k::native_q6_k_inplace_rows(inp, &past, 1, rows.data()));
            k::native_q6_k_unpack(cop);
            cudaFree(cop);
        }
        k::native_q6_k_unpack(inp);
        if (k::native_q6_k_is_inplace(inp)) { ++failures; std::printf("n_in %d: still registered after unpack\n", n_in); }
        cudaFree(inp); cudaFree(ref); cudaFree(dx); cudaFree(b.xq); cudaFree(b.y);
    }
    cudaStreamDestroy(s);
    if (!bench) std::printf("%s\n", failures == 0 ? "PASS: bitwise equal" : "FAIL");
    return failures == 0 ? 0 : 1;
}
