#pragma once
// The guards of STRATA_ROUTE_PRIOR (all opt-in, all change the output; none set: the bonus as before).  The residency bonus
// changes which experts run, so one displaced pick inside a tool call's JSON or a code fence can break it.
//
//   STRATA_ROUTE_PRIOR_PROTECT=N             the router's first N picks (0..10) are never displaced (route_prior.cu)
//   STRATA_ROUTE_PRIOR_KEEP_P=x              nor are the picks at least x (0..1) as probable as the router's top one
//   STRATA_ROUTE_PRIOR_SCOPE=answer|think|all  the bonus is off inside a tool call and a code fence / outside the thinking,
//                                            and while the prompt is read (route_prior_scope.hpp has the rules)
//   STRATA_ROUTE_PRIOR_AUTO=1 (+ _AUTO_MIN_T=N)  the bonus only in lookup windows (route_prior_auto.hpp)
//   STRATA_ROUTE_PRIOR_MARKS=name=id,...     the marker token ids of a scope (default: Qwen 3.8 / Flash-Next)
//   STRATA_ROUTE_PRIOR_STATS=1               a line per request: in how many windows the bonus was on
//
// A scope or _AUTO is a mapped float (1 = bonus on, 0 = the router's own top-10 stands) that route_prior.cu reads on the
// GPU, so it works inside the captured window graphs.  The serial serve loop opens it for one verify window and closes it
// again behind it: every window that loop does not run (the prompt's, --batch's, --pipeline-windows', `strata generate`'s)
// is routed exactly.  PROTECT / KEEP_P after mandoof1/Strata 3e0489e118 and zsariboga/Strata 8d7042ad97 (MIT).
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/program/route_prior_auto.hpp"
#include "strata/program/route_prior_scope.hpp"
#include "strata/program/runtime_config.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::program {

class RoutePriorGuard {
public:
    static RoutePriorGuard& get() { static RoutePriorGuard g; return g; }

    /// Before the first verifier is initialised (a window graph bakes the kernel's arguments in).  `acts`: the model's shape
    /// is the one the bonus knows (512 experts, 10 per token).  `serial_note`: what of this run stays without the bonus
    /// under a scope or _AUTO ("" : only the prompt).  false: a setting that cannot be honoured (the caller stops).
    bool init(bool acts, const char* serial_note) {
        const char* protect_s = RuntimeConfig::value("STRATA_ROUTE_PRIOR_PROTECT");
        const char* keep_s = RuntimeConfig::value("STRATA_ROUTE_PRIOR_KEEP_P");
        const char* scope_s = RuntimeConfig::value("STRATA_ROUTE_PRIOR_SCOPE");
        const char* auto_s = RuntimeConfig::value("STRATA_ROUTE_PRIOR_AUTO");
        auto given = [](const char* v) { return v != nullptr && v[0] != 0; };
        if (!given(protect_s) && !given(keep_s) && !given(scope_s) && !given(auto_s)) return true;   // no guard asked for: not a call, not a log line
        const float lambda = strata::route_prior_resolve(RuntimeConfig::value("STRATA_ROUTE_PRIOR"), false, false, 0.0);
        if (!(lambda > 0.0f) || !acts) {
            std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_PROTECT / _KEEP_P / _SCOPE / _AUTO: off: %s\n",
                         acts ? "STRATA_ROUTE_PRIOR is not on (the guards only act on its bonus)"
                              : "STRATA_ROUTE_PRIOR acts on a router of 512 experts, 10 per token, only");
            return true;
        }
        int protect = given(protect_s) ? std::atoi(protect_s) : 0;
        if (protect < 0 || protect > 10) {
            std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_PROTECT=%s is not in 0..10: %d\n", protect_s, protect < 0 ? 0 : 10);
            protect = protect < 0 ? 0 : 10;
        }
        float keep_p = given(keep_s) ? (float) std::atof(keep_s) : 0.0f;
        if (given(keep_s) && !(keep_p >= 0.0f && keep_p <= 1.0f)) {
            std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_KEEP_P=%s is not in 0..1: not used\n", keep_s);
            keep_p = 0.0f;
        }
        bool known = true;
        scope_ = parse_prior_scope(scope_s, &known);
        if (!known) std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_SCOPE=%s is not answer, think or all: no scope\n", scope_s);
        std::string merr;
        if (!parse_prior_marks(RuntimeConfig::value("STRATA_ROUTE_PRIOR_MARKS"), marks_, merr)) {
            std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_MARKS: %s\n", merr.c_str());
            return false;
        }
        auto_.on = parse_prior_auto(auto_s, &known);
        if (!known) std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_AUTO=%s is not 0 or 1: off\n", auto_s);
        const char* min_s = RuntimeConfig::value("STRATA_ROUTE_PRIOR_AUTO_MIN_T");
        auto_.min_t = parse_prior_auto_min_t(min_s, &known);
        if (!known)
            std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_AUTO_MIN_T=%s is not a row count in 0..%d: 0 (any lookup window)\n",
                         min_s, kPriorAutoMaxMinT);
        lambda_ = lambda;
        const float* d_gate = nullptr;
        if (scope_ != PriorScope::Everywhere || auto_.on) {
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess || d != h) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR_SCOPE / _AUTO: the mapped gate word could not be set up (every "
                                     "card must read it at the host's address); unset them or STRATA_ROUTE_PRIOR\n");
                return false;
            }
            gate_ = (volatile float*) h;
            *gate_ = 0.0f;   // closed until a window opens it
            d_gate = (const float*) d;
        }
        strata::kernels::route_prior_configure(d_gate, protect, keep_p);
        const char* where = scope_ == PriorScope::All      ? "every decode window"
                            : scope_ == PriorScope::Answer ? "decode windows outside tool calls and code fences"
                            : scope_ == PriorScope::Think  ? "decode windows inside the thinking"
                            : auto_.on                     ? "decode windows"
                                                           : "every window";
        std::fprintf(stderr, "strata: STRATA_ROUTE_PRIOR=%.2f with guards (lossy: changes the output): STRATA_ROUTE_PRIOR_PROTECT=%d, "
                             "_KEEP_P=%.2f, _SCOPE=%s, _AUTO=%d: the bonus acts in %s%s%s\n", lambda, protect, keep_p,
                     scope_ == PriorScope::All ? "all" : scope_ == PriorScope::Answer ? "answer" : scope_ == PriorScope::Think ? "think" : "(none)",
                     auto_.on ? 1 : 0, where,
                     auto_.on ? (", only with looked-up drafts and at least " + std::to_string(std::max(2, auto_.min_t)) + " rows").c_str() : "",
                     gate_ != nullptr ? serial_note : "");
        return true;
    }

    /// One request of the serial serve loop: open() before a verify window, close() behind it.
    class Request {
    public:
        explicit Request(RoutePriorGuard& g) : g_(g), state_(g.marks_) {}
        ~Request() {
            if (g_.gate_ == nullptr) return;
            close();
            static const bool stats = RuntimeConfig::value("STRATA_ROUTE_PRIOR_STATS") != nullptr;
            if (stats && total_ > 0)
                std::fprintf(stderr, "strata serve: STRATA_ROUTE_PRIOR: the bonus was on in %lld of %lld verify windows\n",
                             (long long) open_, (long long) total_);
        }
        Request(const Request&) = delete;
        Request& operator=(const Request&) = delete;
        /// `consumed`: the request's tokens before the window; `win`: its T rows, the fed-back head first; `merged`: a first
        /// window that holds prompt tokens (exact); `from_lookup` / `chain_rows`: where its drafts came from.
        void open(const std::vector<int32_t>& consumed, const int32_t* win, int T, bool merged, bool from_lookup, int chain_rows) {
            if (g_.gate_ == nullptr) return;
            state_.sync(consumed.data(), consumed.size());
            const bool on = prior_gate_open(!merged && state_.window_open(g_.scope_, win, T), g_.auto_, g_.lambda_,
                                            prior_window_kind(merged, from_lookup, chain_rows, T), T);
            *g_.gate_ = on ? 1.0f : 0.0f;
            ++total_;
            open_ += on ? 1 : 0;
        }
        void close() { if (g_.gate_ != nullptr) *g_.gate_ = 0.0f; }
    private:
        RoutePriorGuard& g_;
        PriorScopeState state_;
        int64_t open_ = 0, total_ = 0;
    };

private:
    volatile float* gate_ = nullptr;   ///< null: no scope and no _AUTO
    PriorScope scope_ = PriorScope::Everywhere;
    PriorMarks marks_;
    PriorAutoConfig auto_;
    float lambda_ = 0.0f;
};

}  // namespace strata::program
