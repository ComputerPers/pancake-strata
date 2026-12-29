// include/strata/core/xtx_q4_pf.hpp - STRATA_XTX_Q4_PF: a long prompt's routed experts on the gfx11 matrix-core kernels, on an RX 7900 XTX or an RX 7900 XT.
//
//   STRATA_XTX_Q4_PF=fp16   gate/up and down on native_h11p_kernel with FP16 inputs (what STRATA_KQP_STRIX=1 runs on Strix Halo), every K-quant and i-quant pair
//   STRATA_XTX_Q4_PF=int8   the pairs STRATA_PF_F16=2 does not take on native_w11_kernel with int8 inputs
//   unset, 0                off: the experts take the paths they took before
//
// From 6Xkljk8Vj7Tk1k4/Strata 752237e19 (MIT), which turns it on with STRATA_XTX_Q4=1 on the RX 7900 XTX.  Here it has to be asked for by name, it does not need
// STRATA_XTX_Q4 or STRATA_RDNA23, and it also takes the RX 7900 XT: the same chip (Navi 31, gfx1100, 1,536 VGPRs per SIMD) with 84 of 96 CUs and 20 GB.  The kernels
// size their grid from the CU count and check the FP16 rows against the buffer they got, so neither number is built into them.  The RX 7900 GRE and the other
// RDNA3 cards (gfx1101, gfx1102) are refused: nobody has run it there.
//
// Answers change on either setting (other rounding than the path it replaces).
#pragma once

#include "strata/core/rdna23_opt.hpp"
#include "strata/core/xtx_q4.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

enum class XtxPf : int { Off = 0, Fp16 = 1, Int8 = 2 };

/// What a value of STRATA_XTX_Q4_PF asks for.  `known` (optional): false for a text that is none of the documented values (it reads as off).
inline XtxPf xtx_q4_pf_parse(const char* v, bool* known = nullptr) noexcept {
    if (known != nullptr) *known = true;
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) return XtxPf::Off;
    if (std::strcmp(v, "fp16") == 0) return XtxPf::Fp16;
    if (std::strcmp(v, "int8") == 0) return XtxPf::Int8;
    if (known != nullptr) *known = false;
    return XtxPf::Off;
}

/// The mode asked for in the environment.  Says nothing about the card.
inline XtxPf xtx_q4_pf_requested() {
    static const XtxPf mode = [] {
        bool known = true;
        const char* v = std::getenv("STRATA_XTX_Q4_PF");
        const XtxPf m = xtx_q4_pf_parse(v, &known);
        // A misspelt value reads as off.  It gets a line, since the run would otherwise look like one that has the switch on
        // and shows no gain.
        if (!known) std::fprintf(stderr, "strata: STRATA_XTX_Q4_PF=%s is not fp16, int8 or 0; it stays off\n", v);
        return m;
    }();
    return mode;
}

/// The mode on device `dev`: off unless it was asked for and the card is an RX 7900 XTX or an RX 7900 XT.  Cached per device, one line each.
inline XtxPf xtx_q4_pf(int dev) {
    const XtxPf want = xtx_q4_pf_requested();
    if (want == XtxPf::Off || dev < 0 || dev >= 64) return XtxPf::Off;
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && !defined(STRATA_HIP_GFX906)
    static std::atomic<int> cache[64]{};   // 0 = unchecked, 1 = matched, 2 = refused
    const int st = cache[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 1 ? want : XtxPf::Off;
    cudaDeviceProp p{};
    const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
    if (!got) (void) cudaGetLastError();
    bool ok = got && xtx_q4_props_match(p);
    if (got && !ok) {
        Rdna23Props rp{};
        rp.integrated = p.integrated;
        rp.warpSize = p.warpSize;
        rp.gcnArchName = p.gcnArchName;
        rp.multiProcessorCount = p.multiProcessorCount;
        rp.totalGlobalMem = (uint64_t) p.totalGlobalMem;
        rp.name = p.name;
        rp.pci_device_id = rdna23_read_pci_id(dev);
        ok = rdna23_match_props(rp) == Rdna23Card::Rx7900Xt;   // (not the RX 7900 GRE, which rdna23_rx7900xt() counts in)
    }
    int exp = 0;
    if (cache[dev].compare_exchange_strong(exp, ok ? 1 : 2, std::memory_order_acq_rel)) {
        const char* mode = want == XtxPf::Fp16 ? "fp16" : "int8";
        if (ok)
            std::fprintf(stderr, "strata: STRATA_XTX_Q4_PF=%s: device %d (%s, %d CUs), a long prompt's experts on the gfx11 matrix-core kernels\n",
                         mode, dev, p.name, p.multiProcessorCount);
        else if (!got)
            std::fprintf(stderr, "strata: STRATA_XTX_Q4_PF=%s refused: device %d's properties could not be read\n", mode, dev);
        else
            std::fprintf(stderr, "strata: STRATA_XTX_Q4_PF=%s refused: device %d (%s, %s, %d CUs, %.1f GiB) is not an RX 7900 XTX or an RX 7900 XT\n",
                         mode, dev, p.name, p.gcnArchName, p.multiProcessorCount, (double) p.totalGlobalMem / (double) (1ull << 30));
    }
    return ok ? want : XtxPf::Off;
#else
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_acq_rel))
        std::fprintf(stderr, "strata: STRATA_XTX_Q4_PF refused: not a HIP (gfx1100) build\n");
    return XtxPf::Off;
#endif
}

/// The mode on the current device.
inline XtxPf xtx_q4_pf() {
    if (xtx_q4_pf_requested() == XtxPf::Off) return XtxPf::Off;
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && !defined(STRATA_HIP_GFX906)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return XtxPf::Off;
    }
    return xtx_q4_pf(dev);
#else
    return xtx_q4_pf(0);
#endif
}

}  // namespace strata::core
