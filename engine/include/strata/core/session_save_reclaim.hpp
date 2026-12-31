// Optional SAVE admission: free reconstructible host caches, never the live device state.
#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"

namespace strata::core {

struct SessionSaveReclaimed {
    size_t checkpoints = 0, parked = 0, bytes = 0;
};

// Called BEFORE session_save_checkpoints selects a pointer into chain. Probe after each
// eviction: freed capacity is not necessarily physical RAM returned by the allocator.
// No allocation is needed here. Unknown telemetry / sizes cannot justify cache eviction.
// Preserve every explicit pin and exactly the checkpoints the file would have selected.  With STRATA_SESSION_KEEP_ROOT=1
// the root is one of them, and it is the last to go.
template<class Probe>
SessionSaveReclaimed session_save_reclaim(std::vector<ConversationCheckpoint>& chain,
                                        ConversationCache& cache, const SessionSaveLive& live,
                                        uint64_t floor, Probe available) {
    SessionSaveReclaimed out;
    const auto* selected = session_deepest_checkpoint(chain);
    const auto* root = session_keep_root_env() ? session_root_checkpoint(chain, selected) : nullptr;
    const uint64_t need_deepest = session_save_peak_bytes(selected, live);
    uint64_t need = need_deepest;
    if (root) {
        const uint64_t twice = live.lent ? 0 : root->bytes() > UINT64_MAX / 2 ? UINT64_MAX : 2 * uint64_t(root->bytes());
        need = twice > UINT64_MAX - need ? UINT64_MAX : need + twice;
    }
    auto room = available();
    auto done = [&] { return !room || need == UINT64_MAX || conversation_memory_admit(room, need, floor); };
    if (done()) return out;
    if (cache.retained_bytes()) {
        out.bytes += cache.retained_bytes();
        { auto unused = cache.take_reuse(); }
        room = available();
        if (done()) return out;
    }
    while (true) {
        const size_t before = cache.bytes();
        if (!cache.evict_oldest()) break; // pinned conversations stay parked
        ++out.parked;
        out.bytes += before - cache.bytes();
        room = available();
        if (done()) return out;
    }
    size_t keep = selected ? size_t(selected - chain.data()) : chain.size();
    size_t keep_root = root ? size_t(root - chain.data()) : chain.size();
    // Erase from the back to preserve order, ties and the selected checkpoint's storage.
    for (size_t i = chain.size(); i-- > 0;) {
        if (i == keep || i == keep_root || chain[i].pinned) continue;
        out.bytes += chain[i].bytes();
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < keep) --keep;
        if (root && i < keep_root) --keep_root;
        ++out.checkpoints;
        room = available();
        if (done()) break;
    }
    if (root && !done()) {
        need = need_deepest;   // the save drops the root from the file rather than fail
        if (!done() && !chain[keep_root].pinned) {
            out.bytes += chain[keep_root].bytes();
            chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(keep_root));
            ++out.checkpoints;
        }
    }
    return out;
}

} // namespace strata::core
