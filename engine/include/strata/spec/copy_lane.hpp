#pragma once
// STRATA_COPY_LANE=1 (opt-in, off by default): the switches that belong together when a reply copies text the engine already holds (a coding agent's
// edits), set by one name.  Each part keeps its own switch, and one that is set by hand, 0 included, wins over the lane.
//
//   copy window next   STRATA_MTP_LOOKUP_SKIP=8, _FULL=24        no MTP chain that the lookup window would throw away
//   no copy window     STRATA_MTP_DROP_TAIL=1, _MIN_CUM_P=0.3    a shorter chain where the draft head is unsure
//   what is copied     STRATA_DRAFT_VFILE=1, _CURSOR=1           the files as they are now, and the place in them after an edit
//   between requests   STRATA_SUFFIX_KEEP=4                      the lookup index is kept, not built again
//
// The first two act on the same chain but never on the same round: a round whose next window comes from the lookup has one draft at most, and the
// tail rule never drops the first draft.  Every token is still checked by the verifier.  Header-only, no GPU call.
#include <cstddef>
#include <cstdlib>

namespace strata::spec::copy_lane {

struct Part { const char* name; const char* value; };

inline constexpr Part kParts[] = {
    {"STRATA_MTP_LOOKUP_SKIP", "8"},
    {"STRATA_MTP_LOOKUP_SKIP_FULL", "24"},
    {"STRATA_MTP_DROP_TAIL", "1"},
    {"STRATA_MTP_MIN_CUM_P", "0.3"},
    {"STRATA_DRAFT_VFILE", "1"},
    {"STRATA_DRAFT_VFILE_CURSOR", "1"},
    {"STRATA_SUFFIX_KEEP", "4"},
};
inline constexpr size_t kPartCount = sizeof(kParts) / sizeof(kParts[0]);

inline bool requested(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// Calls set(name, value) for every part that get(name) does not know yet.  Returns how many were set.
template <class Get, class Set>
int apply(Get&& get, Set&& set) {
    int n = 0;
    for (const Part& p : kParts)
        if (get(p.name) == nullptr) { set(p.name, p.value); ++n; }
    return n;
}

}  // namespace strata::spec::copy_lane
