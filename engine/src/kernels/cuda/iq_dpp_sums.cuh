// The lane sums and maxima of the expert kernels (iq_kernels.cu) with the lane exchanges in registers, for wave32 AMD cards:
// v_permlanex16 for lane ^ 16, DPP row_xmask for lane ^ 8, 4, 2, 1.  HIP's __shfl_xor is ds_bpermute_b32: every exchange goes
// through the LDS pipe and the next step waits for it.
// The pairs, their order (16, 8, 4, 2, 1) and the operand order are those of the shuffle loops in iq_kernels.cu, so every lane
// holds the same bits.  tests/hip/iq_dpp_sums.cu compares the two forms.
#pragma once

#include <cuda_runtime.h>

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)   // (gfx10 and later; gfx906 has neither permlanex16 nor row_xmask)
namespace strata::kernels::iq_dpp {

// the value of lane ^ O
template<int O>
__device__ __forceinline__ float xchg(float v) {
    static_assert(O == 16 || O == 8 || O == 4 || O == 2 || O == 1);
    if constexpr (O == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | O, 0xf, 0xf, false));   // row_xmask:O
}

// the sum over each group of W consecutive lanes, in every lane of the group
template<int W>
__device__ __forceinline__ float subwarp_sum(float v) {
    if constexpr (W >= 32) v += xchg<16>(v);
    if constexpr (W >= 16) v += xchg<8>(v);
    if constexpr (W >= 8)  v += xchg<4>(v);
    if constexpr (W >= 4)  v += xchg<2>(v);
    if constexpr (W >= 2)  v += xchg<1>(v);
    return v;
}
__device__ __forceinline__ float warp_sum(float v) { return subwarp_sum<32>(v); }

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xchg<16>(v));
    v = fmaxf(v, xchg<8>(v));
    v = fmaxf(v, xchg<4>(v));
    v = fmaxf(v, xchg<2>(v));
    v = fmaxf(v, xchg<1>(v));
    return v;
}

}  // namespace strata::kernels::iq_dpp
#endif
