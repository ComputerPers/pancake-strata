// The register form of the expert kernels' lane sums (src/kernels/cuda/iq_dpp_sums.cuh, -DSTRATA_HIP_GFX11_DPP=ON) against the
// shuffle form (__shfl_xor_sync: ds_bpermute), bit for bit in every lane.  Both forms are in this binary, whatever the option says.
// Synthetic, no model.  Exit 0: equal, 1: a difference, 2: a HIP error, 77: no wave32 AMD card.
//
// Values: random signs and mantissas over the whole exponent range, sums that cancel, zeros of both signs, denormals, infinities.
// NaN is compared as NaN: when both operands are NaN the result's payload is that of the first operand, and a DPP instruction
// must take the exchanged value first.
// Also with whole sub-warps gone before the sum, as after the kernels' `if (r >= nrow) break`.
#include <cuda_runtime.h>

#include "../../src/kernels/cuda/iq_dpp_sums.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kForms = 4;   // sum of 32, max of 32, sum of 16, sum of 8
const char* const kName[kForms] = {"warp_sum", "warp_max", "subwarp_sum<16>", "subwarp_sum<8>"};

template<int W>
__device__ __forceinline__ float shuffle_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float shuffle_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// x: n values, n a multiple of 32.  out: kForms * n values.
template<bool DPP>
__global__ void full_kernel(const float* x, float* out, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;   // whole warps only
    const float v = x[i];
    if constexpr (DPP) {
        namespace d = strata::kernels::iq_dpp;
        out[i] = d::warp_sum(v);
        out[n + i] = d::warp_max(v);
        out[2 * n + i] = d::subwarp_sum<16>(v);
        out[3 * n + i] = d::subwarp_sum<8>(v);
    } else {
        out[i] = shuffle_sum<32>(v);
        out[n + i] = shuffle_max(v);
        out[2 * n + i] = shuffle_sum<16>(v);
        out[3 * n + i] = shuffle_sum<8>(v);
    }
}

// The sums of the sub-warps of W lanes below `live`; the lanes of the others have left the branch.
template<bool DPP, int W>
__global__ void partial_kernel(const float* x, float* out, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int live = 1 + (i / 32) % (32 / W);   // of this warp's 32 / W sub-warps
    if ((i % 32) / W < live) {
        const float v = x[i];
        if constexpr (DPP) out[i] = strata::kernels::iq_dpp::subwarp_sum<W>(v);
        else out[i] = shuffle_sum<W>(v);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "iq_dpp_sums: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

int compare(const char* what, const std::vector<float>& a, const std::vector<float>& b, size_t at, size_t n) {
    size_t bad = 0, first = 0, finite = 0;
    for (size_t i = at; i < at + n; ++i) {
        if (std::isfinite(a[i])) ++finite;
        if (bits(a[i]) == bits(b[i]) || (std::isnan(a[i]) && std::isnan(b[i]))) continue;
        if (bad++ == 0) first = i;
    }
    if (bad)
        std::printf("%-24s FAIL: %zu of %zu differ, first at warp %zu lane %zu: shuffle %.9g (0x%08x) DPP %.9g (0x%08x)\n", what, bad, n,
                    (first - at) / 32, (first - at) % 32, a[first], bits(a[first]), b[first], bits(b[first]));
    else
        std::printf("%-24s bitwise equal (%zu values, %zu finite)\n", what, n, finite);
    if (finite < n / 4) { std::printf("%-24s FAIL: too few finite values to mean anything\n", what); ++bad; }
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::printf("SKIP: no device\n");
        return 77;
    }
    if (std::strncmp(prop.gcnArchName, "gfx1", 4) != 0) {
        std::printf("SKIP: %s is not a wave32 card\n", prop.gcnArchName);
        return 77;
    }
    constexpr int kWarps = 4096, n = kWarps * 32;
    std::mt19937 rng(1106);
    std::vector<float> x(n);
    for (int w = 0; w < kWarps; ++w) {
        for (int l = 0; l < 32; ++l) {
            const uint32_t r = rng();
            float v;
            switch (w % 8) {
                case 0: case 1: v = std::ldexp((float) (int32_t) r, (int) (rng() % 40u) - 50); break;      // mixed sizes
                case 2: v = (float) (int32_t) (r % 2001u) - 1000.0f; break;                                // exact cancelling sums
                case 3: v = from_bits((r & 0x807fffffu) | ((90u + (rng() % 60u)) << 23)); break;
                case 4: v = from_bits(r & 0x807fffffu); break;                                             // denormals
                case 5: v = (r & 3u) ? from_bits(r & 0x80000000u) : (float) (int32_t) (r >> 8) * 1e-9f; break;   // zeros of both signs
                case 6: v = (r % 97u) == 0 ? INFINITY : std::ldexp((float) (r >> 4), -20); break;
                default: v = from_bits(r); break;                                                          // any bits: NaN and overflow too
            }
            x[(size_t) w * 32 + l] = v;
        }
    }
    float *dx = nullptr, *dout = nullptr;
    const size_t out_n = (size_t) kForms * n;
    ck(cudaMalloc((void**) &dx, x.size() * 4), "malloc");
    ck(cudaMalloc((void**) &dout, out_n * 4), "malloc");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "upload");
    auto run = [&](auto kernel) {
        ck(cudaMemset(dout, 0, out_n * 4), "memset");
        kernel<<<n / 256, 256>>>(dx, dout, n);
        ck(cudaGetLastError(), "launch");
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> o(out_n);
        ck(cudaMemcpy(o.data(), dout, out_n * 4, cudaMemcpyDeviceToHost), "download");
        return o;
    };
    int fail = 0;
    {
        const auto a = run(full_kernel<false>), b = run(full_kernel<true>);
        for (int f = 0; f < kForms; ++f) fail += compare(kName[f], a, b, (size_t) f * n, n);
    }
    {
        const auto a = run(partial_kernel<false, 16>), b = run(partial_kernel<true, 16>);
        fail += compare("16 lanes, warp in part", a, b, 0, n);
    }
    {
        const auto a = run(partial_kernel<false, 8>), b = run(partial_kernel<true, 8>);
        fail += compare("8 lanes, warp in part", a, b, 0, n);
    }
    cudaFree(dx);
    cudaFree(dout);
    std::printf("iq_dpp_sums on %s: %s\n", prop.gcnArchName, fail ? "FAIL" : "OK");
    return fail ? 1 : 0;
}
