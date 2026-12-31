// include/strata/kernels/route_prior.hpp - STRATA_ROUTE_PRIOR=lambda (opt-in, changes the output): cache-conditioned
// routing in verify windows.  See src/kernels/cuda/route_prior.cu.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Top-10 per token over `logits` (n_tok x 512) where a resident expert (`res_layer[e] >= 0`, the layer's residency
/// table) gets `lambda` added to its logit for the SELECTION; the weights are the router's own probabilities
/// (softmax over the 512 unbiased logits) renormalised over the 10 picked, as the native router does.
void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, void* stream);

/// The guards of the bonus (all opt-in).  Call it once at start-up, before any window graph is captured: the kernel's
/// arguments are baked into a captured graph.  Never called, or called with (nullptr, 0, 0): the kernel without guards.
///  - `gate` (STRATA_ROUTE_PRIOR_SCOPE / _AUTO): a mapped float (its device address) the serve loop writes before each
///    window and the kernel reads at run time: > 0 scales lambda by it (1 = the full bonus), else the kernel returns at once
///    and the router's own top-10, already in ids / weights, stands (the window is routed exactly).  nullptr: no gate.
///  - `protect` (STRATA_ROUTE_PRIOR_PROTECT=N, 0..10): the router's own first N picks are never displaced.
///  - `keep_p` (STRATA_ROUTE_PRIOR_KEEP_P=x): nor are the router's picks whose probability is at least x of its top
///    pick's.  0: off.
void route_prior_configure(const float* gate, int protect, float keep_p);

}  // namespace strata::kernels
