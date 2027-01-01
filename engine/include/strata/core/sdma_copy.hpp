#pragma once
// STRATA_REFILL_SDMA=1 (opt-in, default off; AMD, Linux): copies from pinned RAM to the card that are handed to the card's SDMA engine
// through the HSA runtime directly.
//
// hipMemcpyAsync from registered memory is not always a DMA: the runtime may run it as a copy kernel, and that kernel shares
// the compute units with the decode window running beside it.  On 2x RX 7900 XTX (ROCm, Qwen3.8-Flash IQ3_S, a 128K prompt) the
// first eight windows beside a late refill (late_refill.hpp) took 85 ms instead of 20 that way; hsa_amd_memory_async_copy
// leaves the compute units alone.
//
// From Junjie Li's Strata-rdna3 (github.com/nicejunjie/Strata-rdna3, src/core/sdma_copy.cpp, commit 6d1baae137; MIT
// License, Copyright (c) 2026 Niko1221 and the Strata contributors; the licence text: LICENSE).  Changed here: the HSA
// runtime is the one libamdhip64 has loaded, found with dlopen, so that the engine does not link to it.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#if defined(STRATA_USE_HIP) && defined(__linux__) && __has_include(<hsa/hsa_ext_amd.h>)
#define STRATA_HAVE_SDMA_COPY 1
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#endif

namespace strata::core {

class SdmaCopier {
public:
    /// A counter that `n` copies take down to 0.
    struct Done { uint64_t handle = 0; };

#if defined(STRATA_HAVE_SDMA_COPY)
    /// The copier of HIP device `dev` (null: `err` says why).  `engine` >= 0 asks for that SDMA engine, -1 leaves the choice to the runtime.
    static std::unique_ptr<SdmaCopier> open(int dev, int engine, std::string& err) {
        std::unique_ptr<SdmaCopier> c(new SdmaCopier);
        if (!c->load(err)) return nullptr;
        if (c->init_() != HSA_STATUS_SUCCESS) { err = "hsa_init failed"; return nullptr; }   // a reference more: HIP has it up already
        Agents all{c.get(), {}};
        if (c->iterate_(&SdmaCopier::collect, &all) != HSA_STATUS_SUCCESS) { err = "hsa_iterate_agents failed"; return nullptr; }
        char bus[64] = {0};
        unsigned dom = 0, b = 0, d = 0, f = 0;
        if (hipDeviceGetPCIBusId(bus, (int) sizeof(bus), dev) != hipSuccess || std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
            err = "the card's PCI address is not known";
            return nullptr;
        }
        const uint32_t bdf = (b << 8) | (d << 3) | f;
        for (const Agent& a : all.v) {
            if (!a.gpu && c->cpu_.handle == 0) c->cpu_ = a.agent;
            if (a.gpu && a.bdf == bdf && a.domain == dom && c->gpu_.handle == 0) c->gpu_ = a.agent;
        }
        if (c->gpu_.handle == 0 || c->cpu_.handle == 0) { err = std::string("no HSA agent for ") + bus; return nullptr; }
        c->engine_ = engine;
        return c;
    }
    bool create(Done& d, int64_t n) const {
        hsa_signal_t s{0};
        if (sig_create_((hsa_signal_value_t) n, 0, nullptr, &s) != HSA_STATUS_SUCCESS) return false;
        d.handle = s.handle;
        return true;
    }
    void destroy(Done& d) const {
        if (d.handle != 0) (void) sig_destroy_(hsa_signal_t{d.handle});
        d.handle = 0;
    }
    /// One copy the counter waits for will not come.
    void skip(Done& d) const { if (d.handle != 0) sig_sub_(hsa_signal_t{d.handle}, 1); }
    /// Queues a copy; false: not taken (the caller copies another way and calls skip).
    bool copy(void* dst, const void* src, size_t bytes, const Done& d) const {
        const hsa_signal_t s{d.handle};
        return (engine_ >= 0 && on_engine_ != nullptr
                    ? on_engine_(dst, gpu_, src, cpu_, bytes, 0, nullptr, s, (hsa_amd_sdma_engine_id_t) (1u << engine_), true)
                    : async_copy_(dst, gpu_, src, cpu_, bytes, 0, nullptr, s)) == HSA_STATUS_SUCCESS;
    }
    /// Until every copy has landed; false when one failed (the counter is below 0) or `timeout_ms` passed.
    bool wait(const Done& d, int timeout_ms = 30000) const {
        if (d.handle == 0) return true;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const hsa_signal_value_t v = sig_wait_(hsa_signal_t{d.handle}, HSA_SIGNAL_CONDITION_LT, 1, wait_ticks_, HSA_WAIT_STATE_BLOCKED);
            if (v == 0) return true;
            if (v < 0) return false;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) return false;
        }
    }

private:
    struct Agent { hsa_agent_t agent; uint32_t bdf = 0, domain = 0; bool gpu = false; };
    struct Agents { const SdmaCopier* c; std::vector<Agent> v; };
    static hsa_status_t collect(hsa_agent_t a, void* data) {
        auto* all = static_cast<Agents*>(data);
        hsa_device_type_t t;
        if (all->c->info_(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
        Agent x;
        x.agent = a;
        x.gpu = t == HSA_DEVICE_TYPE_GPU;
        if (x.gpu) {
            (void) all->c->info_(a, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_BDFID, &x.bdf);
            (void) all->c->info_(a, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_DOMAIN, &x.domain);
        }
        all->v.push_back(x);
        return HSA_STATUS_SUCCESS;
    }
    bool load(std::string& err) {
        void* h = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);   // the copy HIP runs on; never closed
        if (h == nullptr) { err = "libhsa-runtime64.so.1 is not loaded"; return false; }
        bool ok = true;
        auto get = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, name));
            if (fn == nullptr) { err = std::string(name) + " is missing in the HSA runtime"; ok = false; }
        };
        get(init_, "hsa_init");
        get(iterate_, "hsa_iterate_agents");
        get(info_, "hsa_agent_get_info");
        get(sys_info_, "hsa_system_get_info");
        get(sig_create_, "hsa_signal_create");
        get(sig_destroy_, "hsa_signal_destroy");
        get(sig_sub_, "hsa_signal_subtract_screlease");
        get(sig_wait_, "hsa_signal_wait_scacquire");
        get(async_copy_, "hsa_amd_memory_async_copy");
        if (!ok) return false;
        on_engine_ = reinterpret_cast<decltype(on_engine_)>(dlsym(h, "hsa_amd_memory_async_copy_on_engine"));   // ROCm 5.5 and later
        uint64_t hz = 0;
        if (sys_info_(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hz) == HSA_STATUS_SUCCESS && hz > 0) wait_ticks_ = hz / 100;
        return true;
    }
    decltype(&hsa_init) init_ = nullptr;
    decltype(&hsa_iterate_agents) iterate_ = nullptr;
    decltype(&hsa_agent_get_info) info_ = nullptr;
    decltype(&hsa_system_get_info) sys_info_ = nullptr;
    decltype(&hsa_signal_create) sig_create_ = nullptr;
    decltype(&hsa_signal_destroy) sig_destroy_ = nullptr;
    decltype(&hsa_signal_subtract_screlease) sig_sub_ = nullptr;
    decltype(&hsa_signal_wait_scacquire) sig_wait_ = nullptr;
    decltype(&hsa_amd_memory_async_copy) async_copy_ = nullptr;
    decltype(&hsa_amd_memory_async_copy_on_engine) on_engine_ = nullptr;
    uint64_t wait_ticks_ = 10000000;   // about 10 ms, then the time limit is looked at
    hsa_agent_t gpu_{0}, cpu_{0};
    int engine_ = -1;
#else
    static std::unique_ptr<SdmaCopier> open(int, int, std::string& err) { err = "only on AMD, on Linux, built with the HSA headers"; return nullptr; }
    bool create(Done&, int64_t) const { return false; }
    void destroy(Done&) const {}
    void skip(Done&) const {}
    bool copy(void*, const void*, size_t, const Done&) const { return false; }
    bool wait(const Done&, int = 30000) const { return true; }

private:
#endif
    SdmaCopier() = default;
};

}  // namespace strata::core
