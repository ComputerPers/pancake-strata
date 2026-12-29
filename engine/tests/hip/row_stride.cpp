// tests/hip/row_stride.cpp - STRATA_ROW_PAD (include/strata/core/row_stride.hpp): matrix rows with a gap after them.
//
//   hip_row_stride            parity: every reader of a padded matrix against the contiguous read, bit for bit
//   hip_row_stride --bench    how fast the same kernels read rows at three spacings: as they are, 128 B more, and 2,048 B more
//       [--runs=2] [--sets=N] [--tokens=1,3,5,8] [--mib=768]
//
// The third spacing is the control.  It takes the strided kernel, like the second, but its rows are again a multiple of 2 KiB
// apart: a gain of the second over the first that the third shares comes from the kernel or the layout, not from the spacing.
// The weights rotate over --mib of copies, because one matrix read again and again stays in the 80 MB Infinity Cache, which
// hides the effect (vLLM #55090).  Synthetic weights, no model.  Exit 0, 1 on a difference, 77 without a gfx11 card.
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/row_stride.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace C = strata::core;
namespace F = strata::prefill::fused;

namespace {

constexpr auto& G = C::kCompiledGeometry;
constexpr int64_t N = G.n_embd, HC = G.hc, D = N * HC, LR = G.hc_lr, NE = G.n_expert, NFF = G.n_ff, KU = G.n_expert_used;
constexpr int TM = K::kFusedGrWideT;

int g_fail = 0;
cudaStream_t g_s = nullptr;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "hip_row_stride: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
template <typename T> T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc((void**) &p, std::max<size_t>(n, 64) * sizeof(T)), "cudaMalloc"); return p; }
template <typename T> T* put(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <typename T> std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaStreamSynchronize(g_s), "sync");
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
template <typename T> void same(const std::vector<T>& a, const std::vector<T>& b, const std::string& what) {
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0 && diff++ == 0) first = i;
    if (a.size() != b.size() || diff != 0) {
        std::printf("FAIL %s: %zu of %zu values differ, the first at %zu\n", what.c_str(), diff, a.size(), first);
        ++g_fail;
    }
}
void check(bool ok, const std::string& what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++g_fail; } }

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
uint16_t fp16(float x) {   // normal range only: what the generators below draw
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 255) - 112;
    if (e <= 0) return (uint16_t) sign;
    return (uint16_t) (sign | ((uint32_t) e << 10) | ((u >> 13) & 1023));
}
std::vector<uint16_t> rnd_bf16(size_t n, float scale, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = bf16(nd(g));
    return v;
}
std::vector<float> rnd_f32(size_t n, float scale, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(g);
    return v;
}
// rows of `row` values at `ld`; the gaps hold NaNs, so that a reader that takes one is seen
std::vector<uint16_t> spread(const std::vector<uint16_t>& w, int64_t row, int64_t ld) {
    const int64_t rows = (int64_t) w.size() / row;
    std::vector<uint16_t> o((size_t) (rows * ld), 0x7fff);
    for (int64_t r = 0; r < rows; ++r) std::memcpy(&o[(size_t) (r * ld)], &w[(size_t) (r * row)], (size_t) row * 2);
    return o;
}

// ---- the hyper-connection read
struct Gr {
    float *R, *Rout, *bo, *ip, *wn, *xn, *lo, *rs, *inj, *mixed;
    uint8_t* q8;
    unsigned* cnt;
    uint16_t *up, *wi;
    std::vector<float> R0;
    Gr() {
        R0 = rnd_f32((size_t) TM * D, 1.0f, 1);
        R = put(R0);
        Rout = R;
        bo = put(rnd_f32((size_t) TM * N, 0.5f, 2));
        ip = put(rnd_f32((size_t) TM * HC, 2.0f, 3));
        std::vector<float> n = rnd_f32((size_t) D, 0.1f, 4);
        for (auto& x : n) x += 1.0f;
        wn = put(n);
        xn = dev<float>((size_t) TM * D);
        lo = dev<float>((size_t) TM * LR); rs = dev<float>((size_t) TM * HC);
        inj = dev<float>((size_t) TM * HC); mixed = dev<float>((size_t) TM * N);
        q8 = dev<uint8_t>((size_t) TM * (N / 32) * 36);
        cnt = dev<unsigned>((size_t) N / 32);
        ck(cudaMemset(cnt, 0, (size_t) N / 32 * 4), "memset");
        up = put(rnd_bf16((size_t) D * LR, 0.05f, 5));
        wi = put(rnd_bf16((size_t) HC * D, 0.02f, 6));
    }
    std::vector<K::FusedGrArgs> args(int T, bool apply, bool inject, bool q, const uint16_t* down) const {
        std::vector<K::FusedGrArgs> a((size_t) T);
        for (int t = 0; t < T; ++t) {
            K::FusedGrArgs& x = a[(size_t) t];
            x.R = R + (size_t) t * D; x.R_out = Rout + (size_t) t * D; x.apply = apply;
            x.bo_prev = bo + (size_t) t * N; x.inj_prev = ip + (size_t) t * HC;
            x.w_norm = wn; x.w_down = down; x.w_up = up; x.w_inject = inject ? wi : nullptr;
            x.lo = lo + (size_t) t * LR; x.rs = rs + (size_t) t * HC; x.inject_out = inj + (size_t) t * HC; x.mixed = mixed + (size_t) t * N;
            if (q) { x.q8_cnt = cnt; x.q8_mixed = q8 + (size_t) t * (N / 32) * 36; }
        }
        return a;
    }
    struct Out { std::vector<float> R, lo, rs, inj, mixed; std::vector<uint8_t> q8; bool wrote = false; };
    Out run(int T, bool apply, bool inject, bool q, const uint16_t* down, int64_t ld) {
        ck(cudaMemcpy(R, R0.data(), R0.size() * 4, cudaMemcpyHostToDevice), "R");
        for (auto [p, n] : {std::pair<float*, size_t>{lo, (size_t) TM * LR}, {rs, (size_t) TM * HC}, {inj, (size_t) TM * HC}, {mixed, (size_t) TM * N}})
            ck(cudaMemset(p, 0, n * 4), "memset");
        ck(cudaMemset(q8, 0, (size_t) TM * (N / 32) * 36), "memset");
        const auto a = args(T, apply, inject, q, down);
        Out o;
        o.wrote = ld == D ? K::fused_gr_read_multi(a.data(), T, xn, g_s) : K::fused_gr_read_multi_ld(a.data(), T, ld, xn, g_s);
        o.R = get(R, (size_t) TM * D); o.lo = get(lo, (size_t) TM * LR); o.rs = get(rs, (size_t) TM * HC);
        o.inj = get(inj, (size_t) TM * HC); o.mixed = get(mixed, (size_t) TM * N); o.q8 = get(q8, (size_t) TM * (N / 32) * 36);
        return o;
    }
};

void parity_hc() {
    if (!K::fused_gr_ld_supported()) { check(false, "the rdna hyper-connection read does not run here"); return; }
    const std::vector<uint16_t> w = rnd_bf16((size_t) LR * D, 0.02f, 7);
    Gr g;
    const uint16_t* plain = put(w);
    int cases = 0;
    for (int64_t ld : {D + 64, D + 1024, D + 8}) {
        const uint16_t* padded = put(spread(w, D, ld));
        uint16_t* back = dev<uint16_t>(w.size());
        K::bf16_unpad_rows(padded, ld, back, D, LR, g_s);
        same(get(back, w.size()), w, "bf16_unpad_rows, down rows " + std::to_string(ld) + " apart");
        for (int T = 1; T <= TM; T += T < 16 ? 1 : 16)
            for (int m = 0; m < 8; ++m) {
                const Gr::Out a = g.run(T, m & 1, m & 2, m & 4, plain, D), b = g.run(T, m & 1, m & 2, m & 4, padded, ld);
                const std::string at = "hc read, T " + std::to_string(T) + (m & 1 ? " apply" : "") + (m & 2 ? " inject" : "") + (m & 4 ? " q8_1" : "") +
                                       ", rows " + std::to_string(ld) + " apart: ";
                same(a.R, b.R, at + "R"); same(a.lo, b.lo, at + "lo"); same(a.rs, b.rs, at + "rs"); same(a.inj, b.inj, at + "inject");
                same(a.mixed, b.mixed, at + "mixed"); same(a.q8, b.q8, at + "the q8_1 image"); check(a.wrote == b.wrote, at + "the answer");
                ++cases;
            }
        cudaFree((void*) padded); cudaFree(back);
    }
    std::printf("hc read: %d cases compared\n", cases);
}

// ---- the router read
void parity_router() {
    const std::vector<uint16_t> w = rnd_bf16((size_t) NE * N, 0.02f, 8);
    const uint16_t* plain = put(w);
    const uint16_t* aux = put(rnd_bf16((size_t) N, 0.02f, 9));
    const float* x = put(rnd_f32((size_t) TM * N, 1.0f, 10));
    float *y = dev<float>((size_t) TM * NE), *ya = dev<float>((size_t) TM);
    int cases = 0, fused = 0;
    for (int64_t ld : {N + 64, N + 1024, N + 2}) {
        const uint16_t* padded = put(spread(w, N, ld));
        for (int T = 1; T <= TM; ++T) {
            const std::string at = "router, T " + std::to_string(T) + ", rows " + std::to_string(ld) + " apart: ";
            auto clear = [&] { ck(cudaMemset(y, 0, (size_t) TM * NE * 4), "memset"); ck(cudaMemset(ya, 0, (size_t) TM * 4), "memset"); };
            clear();
            K::bf16_gemv_fp32_mmvf_multi(x, N, plain, y, NE, N, NE, T, g_s);
            const auto a = get(y, (size_t) TM * NE);
            clear();
            K::bf16_gemv_fp32_mmvf_multi_ld(x, N, padded, ld, y, NE, N, NE, T, g_s);
            same(a, get(y, (size_t) TM * NE), at + "logits");
            clear();
            const bool ra = K::bf16_gemv_fp32_mmvf_multi_aux(x, N, plain, y, NE, N, NE, T, aux, ya, 1, g_s);
            const auto b = get(y, (size_t) TM * NE), ba = get(ya, (size_t) TM);
            clear();
            const bool rb = K::bf16_gemv_fp32_mmvf_multi_aux_ld(x, N, padded, ld, y, NE, N, NE, T, aux, ya, 1, g_s);
            if (rb) {
                same(a, get(y, (size_t) TM * NE), at + "logits with the gate row");
                if (ra) { same(b, get(y, (size_t) TM * NE), at + "logits, both fused"); same(ba, get(ya, (size_t) TM), at + "the gate row"); ++fused; }
            }
            ++cases;
        }
        cudaFree((void*) padded);
    }
    std::printf("router read: %d cases compared, %d with the shared expert's gate row\n", cases, fused);
}

// ---- the loader and the contiguous views
void parity_loader() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strata-row-stride-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct T { std::string name; int kind; int64_t ne0, ne1; };
    // kind 4: BF16 as it is; kind 1: BF16 promoted to FP32, more than one 8 MiB staging round; the output mixer is never padded
    const std::vector<T> ts = {{"blk.0.ffn_gate_inp.weight", 4, 2048, 64}, {"blk.0.hc_attn_norm.weight", 2, 256, 0},
                               {"blk.0.hc_attn_down.weight", 1, 10240, 320}, {"blk.0.hc_ffn_down.weight", 4, 8192, 33},
                               {"blk.1.ffn_gate_inp.weight", 4, 2560, 17}, {"output_hc_down.weight", 4, 8192, 8}, {"blk.1.hc_attn_down.weight", 1, 8192, 3}};
    std::string rows;
    std::vector<uint8_t> bin;
    std::vector<std::vector<uint16_t>> want;
    uint64_t dst = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        const T& t = ts[i];
        const uint64_t el = (uint64_t) t.ne0 * (uint64_t) (t.ne1 ? t.ne1 : 1), src_b = el * (t.kind == 4 ? 2 : 4), dst_b = el * (t.kind == 2 ? 4 : 2);
        want.push_back(rnd_bf16((size_t) el, 1.0f, 100 + (uint32_t) i));
        const uint64_t at = bin.size();
        bin.resize(at + src_b);
        for (uint64_t j = 0; j < el; ++j) {
            const uint32_t v = (uint32_t) want.back()[(size_t) j] << 16;
            if (t.kind == 4) std::memcpy(&bin[(size_t) (at + j * 2)], &want.back()[(size_t) j], 2);
            else std::memcpy(&bin[(size_t) (at + j * 4)], &v, 4);
        }
        rows += t.name + " 0 " + std::to_string(t.kind) + " " + std::to_string(at) + " " + std::to_string(src_b) + " " + std::to_string(dst) + " " +
                std::to_string(dst_b) + " " + std::to_string(t.ne0) + " " + std::to_string(t.ne1) + " 0 0 1 0 0 0 0 0 0 0\n";
        dst += (dst_b + 63) / 64 * 64;
    }
    std::ofstream(dir / "index.txt", std::ios::binary) << "# align 64 pool " << dst << " tensors " << ts.size() << "\n" << rows;
    std::ofstream(dir / "dense.bin", std::ios::binary).write((const char*) bin.data(), (std::streamsize) bin.size());

    std::set<std::string> pad;
    C::row_pad_names(C::kRowPadHc | C::kRowPadRouter, 2, pad);
    std::string err;
    uint64_t pool0 = 0, pool1 = 0;
    check(C::WeightTable::pool_bytes(dir.string(), pool0, err) && C::WeightTable::pool_bytes(dir.string(), pool1, err, nullptr, &pad), "pool_bytes: " + err);
    // the router's 64 rows, 320, 33 and 3 down rows; not the 5,120 B router and not the output mixer
    check(pool0 == dst && pool1 == dst + (64 + 320 + 33 + 3) * 128, "pool_bytes counts the gaps");
    uint8_t* arena = dev<uint8_t>((size_t) pool1);
    C::WeightTable wt;
    check(wt.load(dir.string(), arena, pool1, err, nullptr, &pad), "load: " + err);
    check(wt.report().row_padded == 4 && wt.report().row_pad_bytes == (64 + 320 + 33 + 3) * 128, "the loader's report");
    C::NativeDense nd;
    uint64_t view = 0;
    check(nd.prepare_rows_view(wt, view, err) && view == 2 * (10240 * 320 + 2048 * 64) * 2, "prepare_rows_view: " + err);
    for (size_t i = 0; i < ts.size(); ++i) {
        const C::WeightRef* w = wt.find(ts[i].name);
        const bool padded = pad.count(ts[i].name) != 0 && ts[i].ne0 != 2560;
        check(w != nullptr && (w->strided != nullptr) == padded && (w->data == nullptr) == padded, ts[i].name + ": padded or not");
        if (w == nullptr || ts[i].kind == 2) continue;
        std::vector<uint16_t> h(want[i].size());
        check(C::WeightTable::copy_rows_to_host(*w, h.data()), ts[i].name + ": copy_rows_to_host");
        same(h, want[i], ts[i].name + " on the host");
        if (!padded) continue;
        check(w->ld == ts[i].ne0 + 64, ts[i].name + ": the spacing");
        const auto raw = get((const uint16_t*) w->strided, (size_t) (w->ld * w->ne1));
        bool zero = true;
        for (int64_t r = 0; r < w->ne1; ++r) for (int64_t j = w->ne0; j < w->ld; ++j) zero = zero && raw[(size_t) (r * w->ld + j)] == 0;
        check(zero, ts[i].name + ": the gaps are zero");
        const bool router = ts[i].name.ends_with("ffn_gate_inp.weight");
        for (int cls = 0; cls < 2; ++cls) {
            const uint16_t* v = router ? C::NativeDense::router_view(*w, g_s, cls) : C::NativeDense::hc_bf16_view(*w, g_s, 0, cls);
            check(v != nullptr, ts[i].name + ": the view");
            if (v != nullptr) same(get(v, want[i].size()), want[i], ts[i].name + ", the view");
            if (cls == 0) C::NativeDense::rows_release(g_s, router);
        }
    }
    nd.release();
    cudaFree(arena);
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    std::printf("loader and views: done\n");
}

// ---- the prompt experts' FP16 inputs (native_h11p_kernel).  Random IQ4_XS gate/up and Q6_K down blocks with a sane scale
struct Experts {
    static constexpr int GU = 23, DN = 14;   // IQ4_XS: 136 B a 256-block, the scale first; Q6_K: 210 B, the scale at 208
    F::NativeGeom geo;
    size_t bytes = 0;
    int T;
    int64_t rows;
    std::vector<uint8_t*> blob;
    uint16_t *x = nullptr, *xp = nullptr;
    int32_t *ids = nullptr, *slot = nullptr, *src = nullptr;
    uint8_t *scratch = nullptr, *ha = nullptr, *xa = nullptr;
    float* dm = nullptr;
    size_t ha_b = 0;
    explicit Experts(int T_) : T(T_), rows((int64_t) T_ * KU) {
        geo.gu_type = GU; geo.d_type = DN;
        geo.gu_row = (size_t) N / 256 * 136; geo.d_row = (size_t) NFF / 256 * 210;
        geo.up_off = geo.gu_row * (size_t) NFF; geo.down_off = 2 * geo.up_off;
        bytes = geo.down_off + geo.d_row * (size_t) N;
        std::mt19937 g(11);
        std::vector<uint8_t> b(bytes);
        uint8_t* all = dev<uint8_t>((size_t) NE * ((bytes + 255) & ~(size_t) 255));
        std::uniform_real_distribution<float> sc(0.0001f, 0.0006f);
        for (int64_t e = 0; e < NE; ++e) {
            if (e < 8) {   // eight different experts, repeated: the addresses differ, which is what the reads see
                for (size_t i = 0; i < bytes; i += 4) { const uint32_t v = g(); std::memcpy(&b[i], &v, std::min<size_t>(4, bytes - i)); }
                for (size_t i = 0; i < geo.down_off; i += 136) { const uint16_t h = fp16(sc(g)); std::memcpy(&b[i], &h, 2); }
                for (size_t i = geo.down_off; i < bytes; i += 210) { const uint16_t h = fp16(sc(g)); std::memcpy(&b[i + 208], &h, 2); }
            }
            blob.push_back(all + (size_t) e * ((bytes + 255) & ~(size_t) 255));
            if (e < 8) ck(cudaMemcpy(blob.back(), b.data(), bytes, cudaMemcpyHostToDevice), "blob");
            else ck(cudaMemcpy(blob.back(), blob[(size_t) (e % 8)], bytes, cudaMemcpyDeviceToDevice), "blob");
        }
        const std::vector<float> xf = rnd_f32((size_t) T * N, 1.0f, 12);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = fp16(xf[i]);
        x = put(xh);
        xp = dev<uint16_t>((size_t) T * (size_t) (N + 1024));
        std::vector<int32_t> id((size_t) rows);
        for (int t = 0; t < T; ++t) {   // KU different experts a token
            std::set<int32_t> s;
            while ((int64_t) s.size() < KU) s.insert((int32_t) (g() % (uint32_t) NE));
            std::copy(s.begin(), s.end(), id.begin() + (ptrdiff_t) t * KU);
        }
        ids = put(id);
        slot = dev<int32_t>((size_t) rows); src = dev<int32_t>((size_t) rows);
        scratch = dev<uint8_t>(F::group_bytes(rows, (int) NE));
        ha_b = std::max<size_t>(F::act_bytes(rows, NFF), (size_t) rows * (size_t) NFF * 2);
        ha = dev<uint8_t>(ha_b);
        xa = dev<uint8_t>(F::act_bytes(T, N));
        ck(cudaMemset(xa, 0, F::act_bytes(T, N)), "memset");   // the int8 rows no FP16 kernel reads
        dm = dev<float>((size_t) rows * (size_t) N);
        F::group(ids, rows, (int) KU, (int) NE, scratch, slot, src, g_s);
        ck(cudaStreamSynchronize(g_s), "group");
    }
    void pad(int64_t ld) { strata::prefill::pad_rows16(x, xp, T, N, ld, g_s); }
    void run(int64_t ld) {   // ld == N: the rows as they are; else xp's
        F::p1a_input(x, ha_b);
        if (ld != N) F::h11p_input_ld(xp, ld);
        for (int e0 = 0; e0 < NE; e0 += F::kMaxBatch) {
            F::Batch b;
            b.e0 = e0;
            b.e1 = (int) std::min<int64_t>(NE, e0 + F::kMaxBatch);
            for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = blob[(size_t) e];
            F::experts_native(b, geo, (int) NE, rows, scratch, xa, src, ha, dm, g_s);
        }
        F::p1a_input(nullptr, 0);
    }
    static bool here() { return NFF % 256 == 0 && F::h11p_wanted() && F::h11p_takes_pair(GU, DN); }
};
void parity_experts() {
    if (!Experts::here()) { std::printf("prompt experts: native_h11p_kernel does not take IQ4_XS / Q6_K at this shape, not run\n"); return; }
    Experts x(512);
    x.run(N);
    const auto a = get(x.dm, (size_t) x.rows * N);
    bool finite = true, some = false;
    for (float v : a) { finite = finite && std::isfinite(v); some = some || v != 0.0f; }
    check(finite && some, "prompt experts: the plain run gives numbers");
    for (int64_t ld : {N + 64, N + 1024}) {
        x.pad(ld);
        ck(cudaMemset(x.dm, 0, (size_t) x.rows * N * 4), "memset");
        x.run(ld);
        same(a, get(x.dm, (size_t) x.rows * N), "prompt experts, inputs " + std::to_string(ld) + " apart");
    }
    x.run(N);   // the spacing does not outlive its call
    same(a, get(x.dm, (size_t) x.rows * N), "prompt experts, plain again");
    std::printf("prompt experts: %d tokens compared\n", x.T);
}

// ---- the microbenchmark
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }
struct Arm { const char* name; int64_t extra; };
const Arm kArms[3] = {{"as is", 0}, {"+128 B", 64}, {"+2048 B (control)", 1024}};
constexpr int kOrder[6] = {0, 1, 2, 2, 1, 0};

// `run(arm)` gives microseconds for one matrix.  The warm-up round is dropped; `runs` rounds stay, each A B C C B A.
template <typename Fn> void bench_arms(const std::string& what, double bytes, int runs, Fn run) {
    std::vector<double> us[3];
    for (int r = -1; r < runs; ++r)
        for (int a : kOrder) { const double v = run(a); if (r >= 0) us[a].push_back(v); }
    const double base = med(us[0]);
    for (int a = 0; a < 3; ++a) {
        const auto [lo, hi] = std::minmax_element(us[a].begin(), us[a].end());
        std::printf("RESULT %-34s %-18s %8.2f us (%.2f .. %.2f)", what.c_str(), kArms[a].name, med(us[a]), *lo, *hi);
        if (bytes > 0) std::printf("  %7.1f GB/s", bytes / med(us[a]) / 1e3);
        std::printf("  speed %+6.1f %%\n", (base / med(us[a]) - 1.0) * 100.0);
    }
}

// `sets` copies of one matrix in one allocation, rows `ld` apart, packed as the loader packs them
struct Pool {
    uint16_t* p = nullptr;
    int64_t one = 0;
    Pool(const std::vector<uint16_t>& w, int64_t row, int64_t ld, int sets) {
        const std::vector<uint16_t> s = spread(w, row, ld);
        one = (int64_t) s.size();
        p = dev<uint16_t>((size_t) one * (size_t) sets);
        for (int i = 0; i < sets; ++i) ck(cudaMemcpy(at(i), s.data(), s.size() * 2, cudaMemcpyHostToDevice), "pool");
    }
    uint16_t* at(int i) const { return p + (size_t) i * (size_t) one; }
};

void bench(int runs, int sets_arg, int mib, const std::vector<int>& tokens) {
    std::printf("rows: hyper-connection down %lld B, router %lld B, expert inputs %lld B; %d runs a cell, the warm-up round dropped, order A B C C B A\n",
                (long long) D * 2, (long long) N * 2, (long long) N * 2, runs);
    auto sets_of = [&](int64_t bytes) { return sets_arg > 0 ? sets_arg : (int) std::max<int64_t>(8, ((int64_t) mib << 20) / bytes); };
    if (K::fused_gr_ld_supported()) {
        const std::vector<uint16_t> w = rnd_bf16((size_t) LR * D, 0.02f, 7);
        const int sets = sets_of(LR * D * 2);
        std::printf("hyper-connection down: %d matrices of %.2f MiB in turn (the up and inject rows are one set: they stay cached)\n", sets, (double) (LR * D * 2) / 1048576.0);
        Pool* pool[3];
        for (int a = 0; a < 3; ++a) pool[a] = new Pool(w, D, D + kArms[a].extra, sets);
        Gr g;
        unsigned long long* st = dev<unsigned long long>((size_t) sets * 3);
        for (int T : tokens) {
            std::vector<double> up;
            bench_arms("hc down, " + std::to_string(T) + " tokens", (double) (LR * D * 2), runs, [&](int a) {
                std::vector<std::vector<K::FusedGrArgs>> as;
                for (int i = 0; i < sets; ++i) as.push_back(g.args(T, false, true, false, pool[a]->at(i)));   // no pending write: R stays the same
                for (int i = 0; i < sets; ++i) {
                    if (a == 0) K::fused_gr_read_multi(as[(size_t) i].data(), T, g.xn, g_s, st, i * 3);
                    else K::fused_gr_read_multi_ld(as[(size_t) i].data(), T, D + kArms[a].extra, g.xn, g_s, st, i * 3);
                    K::gpu_stamp(st, i * 3 + 2, g_s);
                }
                const auto h = get(st, (size_t) sets * 3);
                std::vector<double> d, u;
                for (int i = 1; i < sets; ++i) {
                    d.push_back((double) (h[(size_t) i * 3 + 1] - h[(size_t) i * 3]) / 1e3);
                    u.push_back((double) (h[(size_t) i * 3 + 2] - h[(size_t) i * 3 + 1]) / 1e3);
                }
                up.push_back(med(u));
                return med(d);
            });
            std::printf("       the up half, which no arm changes: %.2f us (each figure holds one stamp kernel, 1-2 us)\n", med(up));
        }
        for (int a = 0; a < 3; ++a) { cudaFree(pool[a]->p); delete pool[a]; }
    } else {
        std::printf("hyper-connection down: the rdna read does not run here, skipped\n");
    }
    {
        const std::vector<uint16_t> w = rnd_bf16((size_t) NE * N, 0.02f, 8);
        const int sets = sets_of(NE * N * 2);
        std::printf("router: %d matrices of %.2f MiB in turn\n", sets, (double) (NE * N * 2) / 1048576.0);
        Pool* pool[3];
        for (int a = 0; a < 3; ++a) pool[a] = new Pool(w, N, N + kArms[a].extra, sets);
        const float* x = put(rnd_f32((size_t) TM * N, 1.0f, 10));
        const uint16_t* aux = put(rnd_bf16((size_t) N, 0.02f, 9));
        float *y = dev<float>((size_t) TM * NE), *ya = dev<float>((size_t) TM);
        for (int T : tokens)
            bench_arms("router, " + std::to_string(T) + " tokens", (double) (NE * N * 2), runs, [&](int a) {
                unsigned long long* st = dev<unsigned long long>(2);
                K::gpu_stamp(st, 0, g_s);
                for (int i = 0; i < sets; ++i) {   // the launch the verify window makes: the gate row in it where the kernels take it
                    const int64_t ld = N + kArms[a].extra;
                    if (!K::bf16_gemv_fp32_mmvf_multi_aux_ld(x, N, pool[a]->at(i), ld, y, NE, N, NE, T, aux, ya, 1, g_s))
                        K::bf16_gemv_fp32_mmvf_multi_ld(x, N, pool[a]->at(i), ld, y, NE, N, NE, T, g_s);
                }
                K::gpu_stamp(st, 1, g_s);
                const auto h = get(st, 2);
                cudaFree(st);
                return (double) (h[1] - h[0]) / 1e3 / sets;
            });
        for (int a = 0; a < 3; ++a) { cudaFree(pool[a]->p); delete pool[a]; }
    }
    if (Experts::here()) {
        for (int T : {2048, 8192}) {
            Experts x(T);
            std::printf("prompt experts (native_h11p_kernel, random IQ4_XS gate/up and Q6_K down): %d tokens, %lld experts of %.2f MiB; the time is gate/up and down together\n",
                        T, (long long) NE, (double) x.bytes / 1048576.0);
            unsigned long long* st = dev<unsigned long long>(3);
            std::vector<double> copy;
            bench_arms("prompt experts, " + std::to_string(T) + " tokens", 0.0, runs, [&](int a) {
                const int64_t ld = N + kArms[a].extra;
                K::gpu_stamp(st, 0, g_s);
                if (a != 0) x.pad(ld);
                K::gpu_stamp(st, 1, g_s);
                x.run(ld);
                K::gpu_stamp(st, 2, g_s);
                const auto h = get(st, 3);
                if (a == 1) copy.push_back((double) (h[1] - h[0]) / 1e3);
                return (double) (h[2] - h[1]) / 1e3;
            });
            std::printf("       the padded copy itself, to add to the +128 B line: %.2f us\n", med(copy));
            cudaFree(st);
            for (void* p : {(void*) x.blob[0], (void*) x.x, (void*) x.xp, (void*) x.ids, (void*) x.slot, (void*) x.src, (void*) x.scratch, (void*) x.ha, (void*) x.xa, (void*) x.dm}) cudaFree(p);
        }
    } else {
        std::printf("prompt experts: native_h11p_kernel does not take IQ4_XS / Q6_K at this shape, skipped\n");
    }
}

void def(const char* k, const char* v) {   // the engine's own defaults on a discrete gfx11 card (gfx11_extra.hpp), unless set
#if defined(_WIN32)
    if (std::getenv(k) == nullptr) _putenv_s(k, v);
#else
    setenv(k, v, 0);
#endif
}

}  // namespace

int main(int argc, char** argv) {
    for (const char* k : {"STRATA_HIP_FAST_DEC", "STRATA_MMVF_ROWS", "STRATA_TSUM", "STRATA_LFUSE", "STRATA_PF_FUSED"}) def(k, "1");
    def("STRATA_SMALL_UNR", "3");
    def("STRATA_PF_F16", "2");
    bool b = false;
    int runs = 2, sets = 0, mib = 768;
    std::vector<int> tokens = {1, 3, 5, 8};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") b = true;
        else if (a.rfind("--runs=", 0) == 0) runs = std::max(1, std::atoi(a.c_str() + 7));
        else if (a.rfind("--sets=", 0) == 0) sets = std::max(2, std::atoi(a.c_str() + 7));
        else if (a.rfind("--mib=", 0) == 0) mib = std::max(64, std::atoi(a.c_str() + 6));
        else if (a.rfind("--tokens=", 0) == 0) {
            tokens.clear();
            for (const char* p = a.c_str() + 9; *p;) {
                const int t = std::atoi(p);
                if (t < 1 || t > 8) { std::fprintf(stderr, "--tokens takes 1 to 8\n"); return 2; }
                tokens.push_back(t);
                p = std::strchr(p, ',');
                if (p == nullptr) break;
                ++p;
            }
        } else { std::fprintf(stderr, "hip_row_stride: unknown argument %s\n", a.c_str()); return 2; }
    }
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("no device\n"); return 77; }
    if (!K::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) { std::printf("%s is no gfx11 card: skipped\n", prop.gcnArchName); return 77; }
    ck(cudaStreamCreate(&g_s), "stream");
    K::fused_gr_check();
    std::printf("%s (%s), n_embd %lld, hc_lr %lld\n", prop.name, prop.gcnArchName, (long long) N, (long long) LR);
    if (b) { bench(runs, sets, mib, tokens); return 0; }
    parity_loader();
    parity_hc();
    parity_router();
    parity_experts();
    std::printf("hip_row_stride: %d failed\n", g_fail);
    return g_fail != 0;
}
