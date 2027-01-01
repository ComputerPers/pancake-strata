// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
//
// Guards (opt-in, set once through route_prior_configure; none set: the kernel without them, bit for bit).  The router's
// first `protect` picks (STRATA_ROUTE_PRIOR_PROTECT; the same rule as mandoof1/Strata 3e0489e118's _KEEP) and every pick
// whose probability is at least `keep_p` of the top pick's (STRATA_ROUTE_PRIOR_KEEP_P, after zsariboga/Strata 8d7042ad97)
// are taken in the router's own order and never displaced; the bonus only reorders what is left.  A per-window `gate`
// (STRATA_ROUTE_PRIOR_SCOPE / _AUTO) turns the whole kernel off for a window.
#include "strata/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp per token; 512 experts = 16 values per lane (as the native router)
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights,
                                  const float* gate, int protect, float keep_p) {
    if (gate != nullptr) {   // this window's scale; 0: the router's own top-10 stands (the whole warp, before any shuffle)
        const float g = *(const volatile float*) gate;
        if (!(g > 0.0f)) return;
        lambda *= g;
    }
    const float* lg = logits + (size_t) blockIdx.x * 512;
    int32_t* id = ids + (size_t) blockIdx.x * 10;
    float* w = weights + (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float p[16], s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { p[i] = lg[lane + 32 * i]; mx = fmaxf(mx, p[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);      // the selection score
        p[i] = expf(p[i] - mx);                            // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    // guards: while `own` the router's own picks come first, by the unbiased logit; the first one that is neither within
    // the first `protect` ranks nor at least `keep_p` as probable as the top pick (p is exp(logit - max): the top one is 1)
    // ends that phase, and the rest are chosen by the biased score.  `own` is the same on every lane.
    bool own = protect > 0 || keep_p > 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
        if (own) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = lg[lane + 32 * i];
                if (s[i] > -FLT_MAX && v > best) { best = v; be = lane + 32 * i; bp = p[i]; }   // (a picked expert's s is -FLT_MAX)
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
                const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
                const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
                if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
            }
            if (rank < protect || (keep_p > 0.0f && bp >= keep_p)) {
                if (be < 512 && (be & 31) == lane) s[be >> 5] = -FLT_MAX;
                if (lane == rank) { sel_id = be; sel_p = bp; }
                sel_sum += bp;
                sel_n += (be < 512);
                continue;
            }
            own = false;
            best = -FLT_MAX; bp = 0.0f; be = 1 << 30;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        // a fully degenerate token row (every s NaN or -inf: garbage logits) leaves be at the sentinel on every
        // lane: be >> 5 would index far past s[16], and writing the sentinel into ids kills the request on the
        // host's range check.
        if (be < 512 && (be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
        sel_n += (be < 512);
    }
    // Commit ids and weights together, only when every rank found a real candidate and the picked mass is
    // finite-positive.  Otherwise - a fully degenerate row, or a partially degenerate one where the prior can
    // rank only k < 10 entries - the whole row keeps the router's own top-10 and its weights: a token the prior
    // cannot rank in full is unrouted by it, which is exactly what "prior not applied" means.  Committing a
    // partial selection per rank instead would mix prior ids and router ids in one row (possibly duplicating an
    // expert) while the weights were renormalised over the picked subset only - trailing native picks would keep
    // their ids but lose their weight to 0, and a single surviving score would take weight 1.0.
    if (lane < 10 && sel_n == 10 && isfinite(sel_sum) && sel_sum > 0.0f) {
        id[lane] = sel_id;
        w[lane] = sel_p / sel_sum;
    }
}

const float* g_gate = nullptr;   // set before any window graph is captured (route_prior_configure)
int g_protect = 0;
float g_keep_p = 0.0f;

}  // namespace

void route_prior_configure(const float* gate, int protect, float keep_p) {
    g_gate = gate;
    g_protect = protect < 0 ? 0 : protect > 10 ? 10 : protect;
    g_keep_p = keep_p > 0.0f ? keep_p : 0.0f;
}

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                             int n_tok, void* stream) {
    if (n_tok <= 0) return;
    route_prior_k<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, g_gate,
                                                                 g_protect, g_keep_p);
}

}  // namespace strata::kernels
