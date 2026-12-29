// Resolve DFlash2 block-attention mode independently of the device backend.
#pragma once

#include <string_view>

namespace strata::core {

inline constexpr bool dflash2_causal_attention(std::string_view mode, std::string_view geometry) {
    if (mode == "causal") return true;
    if (mode == "noncausal") return false;
    return geometry == "q4_lite";
}

/// The same with the pack's own word (`cfg causal` of a DF2P index: 1 causal, 0 not, -1 the pack does not say).  An explicit mode still wins; a pack that
/// says nothing (an older pack, and the Flash-Next packs) keeps the geometry's rule.
inline constexpr bool dflash2_causal_attention(std::string_view mode, std::string_view geometry, int pack) {
    if (mode != "causal" && mode != "noncausal" && pack >= 0) return pack != 0;
    return dflash2_causal_attention(mode, geometry);
}

}  // namespace strata::core
