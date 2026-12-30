// include/strata/core/hip_levels.hpp - the independent programs of a captured graph side by side on ONE hardware queue (HIP, Linux).
//
// A verify window is a graph of about 900 programs.  Recorded as a chain, each starts when the one before has ended: on an RX 7900 XTX that is
// 2.0-2.2 us of an idle card a program (barrier and cache invalidate between two packets), and the small programs (the mixers' gates, the router, the
// shared expert) keep most of the card idle while they run.  The recorder knows which programs do not wait for each other and can put them on branches
// (STRATA_SH_STREAM, STRATA_SIDE_MIXER), but ROCm spreads a graph with branches over several hardware queues: no ready-made packets any more and
// signals at every fork and join, 4-5 us each.  Slower than the chain, so those branches are off on this card.
//
// Off unless STRATA_HIP_LEVELS=1 asks for it.
//
// Two settings of the runtime, read once when HIP starts, keep a graph with branches on the queue of its stream, ready-made packets included:
//   DEBUG_HIP_FORCE_GRAPH_QUEUES=1   one queue for all branches
//   DEBUG_HIP_FORCE_ASYNC_QUEUE=1    a kernel node starts without the barrier bit when it has exactly one parent, that parent has several children, and
//                                    the node is not the first of them
// The second rule looks at a node and its parent only.  In a graph of any other shape than the one below it gains next to nothing (the second node of a
// branch has two parents), and it can start a node before its own parent: the parent may still wait for the barrier of a sibling queued later.  So with the
// two settings on every graph is linked anew, in levels (a node's level: the longest way to it from a node without a parent):
//
//     A -+-> B (barrier) -+-> (join) -+-> D (barrier) -+-> F       every node of a level waits for every node of the level before
//        +-> C -----------+           +-> E -----------+           (join): an empty node between two levels with several nodes; no packet
//
// The packets go out level by level.  The first one of a level has the barrier bit: it waits for everything queued before it, and the others of its level
// come after it in the queue, so they cannot start earlier.  All packets keep their acquire and release fences.
//
// ROCm 10.2 (HIP 7.17) has no DEBUG_HIP_FORCE_ASYNC_QUEUE any more (a variable it does not know changes nothing) and a rule of its own in its place
// (GraphExecSegmented::BuildSyncPlan): it cuts a graph into segments (chains without a fork or a join) and gives them levels; of the segments of a level that
// share a queue, all but the first start without the barrier bit, if every node of the graph is a ready-made packet (kernels, device copies, empty nodes; one
// copy from or to the host switches the rule off for the whole graph).  With one queue and the links below that is the same picture, with two differences: a
// join is a barrier packet there, and the packets go out one segment at a time.  Read in the sources, not measured.
//
// The new links order more than the recorded ones, never less: whatever the runtime does with the two settings, the graph stays correct.  Only the speed
// depends on them, and what may run side by side is what the recorder put on different branches (the CUDA build runs these branches by default).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)   // (some targets of a HIP build do not define STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace strata::core::hip_levels {

using Edges = std::vector<std::pair<int, int>>;   // (parent, child)
using Levels = std::vector<std::vector<int>>;

/// The nodes 0 .. n-1 by level, in the order they were recorded, kernels before copies: only a kernel's packet is sure to carry the barrier bit when it is
/// the first of its level.  Empty when the links have a cycle.
inline Levels levels_of(int n, const Edges& edges, const std::vector<char>& is_kernel) {
    std::vector<std::vector<int>> children((size_t) n);
    std::vector<int> level((size_t) n, 0), waits((size_t) n, 0), order;
    for (const auto& [a, b] : edges) {
        children[(size_t) a].push_back(b);
        ++waits[(size_t) b];
    }
    for (int i = 0; i < n; ++i)
        if (waits[(size_t) i] == 0) order.push_back(i);
    for (size_t k = 0; k < order.size(); ++k)
        for (const int b : children[(size_t) order[k]]) {
            level[(size_t) b] = std::max(level[(size_t) b], level[(size_t) order[k]] + 1);
            if (--waits[(size_t) b] == 0) order.push_back(b);
        }
    if ((int) order.size() != n) return {};
    Levels by(n > 0 ? (size_t) *std::max_element(level.begin(), level.end()) + 1 : 0);
    for (const bool kernels : {true, false})
        for (int i = 0; i < n; ++i)
            if ((is_kernel[(size_t) i] != 0) == kernels) by[(size_t) level[(size_t) i]].push_back(i);
    return by;
}

/// The links of the drawing above.  Joins are nodes of their own, numbered n, n + 1, ...; `joins` returns how many.  A last level with several nodes gets a
/// join too: hipGraphExecUpdate compares two graphs only by the types of their nodes and by how many parents each has, in the order they run.  When every
/// level with several nodes is followed by one with that many parents, these numbers are different for any two different shapes.
inline Edges links_of(const Levels& by, int n, int& joins) {
    Edges links;
    const std::vector<int> none;
    joins = 0;
    for (size_t k = 0; k < by.size(); ++k) {
        const std::vector<int>& next = k + 1 < by.size() ? by[k + 1] : none;
        const bool join = by[k].size() > 1 && next.size() != 1;
        const std::vector<int> middle(1, n + joins);
        for (const int a : by[k])
            for (const int b : join ? middle : next) links.emplace_back(a, b);
        if (!join) continue;
        for (const int b : next) links.emplace_back(n + joins, b);
        ++joins;
    }
    return links;
}

/// The switch: STRATA_HIP_LEVELS=1 (any value but 0) turns it on, whatever the card.  Unset, empty or 0: off.
inline bool wanted(const char* env) { return env != nullptr && *env != '\0' && env[0] != '0'; }

/// What starts a branch without the barrier bit in this runtime.  none: nothing does; the branches would only cost time and stay off.
/// `version` as hipRuntimeGetVersion returns it, major * 10^7 + minor * 10^5 + patch.
enum class Rule { none, setting, built_in };
inline Rule runtime_rule(int version) {
    const int v = version / 100000;
    if (v == 603 || v == 604 || (v >= 700 && v <= 702)) return Rule::setting;   // the second setting (from the sources of ROCm 6.3 to 7.2; 6.2 does not have it)
    if (v == 717) return Rule::built_in;                                         // ROCm 10.2, its own rule; HIP 7.16 (ROCm 10.1) has neither
    return Rule::none;                                                           // also HIP 7.13 to 7.15, which know the setting but were not read or tried
}

inline constexpr const char* kSettings[] = {"DEBUG_HIP_FORCE_GRAPH_QUEUES", "DEBUG_HIP_FORCE_ASYNC_QUEUE"};

#if !defined(_WIN32)
/// Before the first HIP call.  A value the user set wins.
inline void set_runtime_settings() {
    for (const char* s : kSettings) setenv(s, "1", 0);
}
#endif

/// Did HIP start with both settings?  (Asked after set_runtime_settings, or never set.)
inline bool on() {
    static const bool both = [] {
        for (const char* s : kSettings) {
            const char* v = std::getenv(s);
            if (v == nullptr || std::strcmp(v, "1") != 0) return false;
        }
        return true;
    }();
    return both;
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)   // (some targets of a HIP build do not define STRATA_USE_HIP)
/// May the recorder put work on branches: the switch is on, HIP started with both settings, and this runtime has a rule.  Says why not when it was asked for.
inline Rule branches_rule(const char* env) {
    if (!wanted(env)) return Rule::none;
    int version = 0;
    if (hipRuntimeGetVersion(&version) != hipSuccess) version = 0;
    const Rule rule = on() ? runtime_rule(version) : Rule::none;
    if (rule == Rule::none)
        std::fprintf(stderr, "strata: STRATA_HIP_LEVELS=1: the branches stay off: %s (HIP runtime %d.%d)\n",
                     on() ? "this ROCm runtime has no rule that starts a branch without the barrier bit" : "DEBUG_HIP_FORCE_GRAPH_QUEUES or DEBUG_HIP_FORCE_ASYNC_QUEUE is set to another value than 1",
                     version / 10000000, version / 100000 % 100);
    return rule;
}

/// Links `graph` in levels, before it is instantiated or handed to an update of an instantiated one.  Nothing happens while the settings are off, or to a
/// plain chain.
inline hipError_t relink(hipGraph_t graph) {
    if (!on() || graph == nullptr) return hipSuccess;
    size_t n = 0, m = 0;
    hipError_t e = hipGraphGetNodes(graph, nullptr, &n);
    if (e == hipSuccess) e = hipGraphGetEdges(graph, nullptr, nullptr, &m);
    if (e != hipSuccess || n < 2) return e;
    std::vector<hipGraphNode_t> node(n), from(m), to(m);
    e = hipGraphGetNodes(graph, node.data(), &n);
    if (e == hipSuccess && m > 0) e = hipGraphGetEdges(graph, from.data(), to.data(), &m);
    if (e != hipSuccess) return e;

    std::vector<std::pair<hipGraphNode_t, int>> index(n);
    std::vector<char> is_kernel(n, 0);
    for (size_t i = 0; i < n; ++i) {
        index[i] = {node[i], (int) i};
        hipGraphNodeType type;
        if ((e = hipGraphNodeGetType(node[i], &type)) != hipSuccess) return e;
        is_kernel[i] = type == hipGraphNodeTypeKernel;
    }
    std::sort(index.begin(), index.end());
    const auto number = [&](hipGraphNode_t x) { return std::lower_bound(index.begin(), index.end(), std::make_pair(x, 0))->second; };
    Edges edges(m);
    for (size_t i = 0; i < m; ++i) edges[i] = {number(from[i]), number(to[i])};

    const Levels by = levels_of((int) n, edges, is_kernel);
    const bool chain = by.size() == n && m + 1 == n;
    if (by.empty() || chain) return hipSuccess;   // a graph with a cycle is the runtime's to refuse
    int joins = 0;
    const Edges links = links_of(by, (int) n, joins);
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        size_t beside = 0, widest = 0;
        for (const auto& level : by) { beside += level.size() - 1; widest = std::max(widest, level.size()); }
        std::fprintf(stderr, "strata: STRATA_HIP_LEVELS: first graph linked in levels: %zu programs, %zu levels, %zu programs beside another one, at most %zu in a level, %d joins\n",
                     n, by.size(), beside, widest, joins);
    }
    if (m > 0 && (e = hipGraphRemoveDependencies(graph, from.data(), to.data(), m)) != hipSuccess) return e;
    for (int j = 0; j < joins; ++j) {
        node.push_back(nullptr);
        if ((e = hipGraphAddEmptyNode(&node.back(), graph, nullptr, 0)) != hipSuccess) return e;
    }
    from.clear();
    to.clear();
    for (const auto& [a, b] : links) {
        from.push_back(node[(size_t) a]);
        to.push_back(node[(size_t) b]);
    }
    return hipGraphAddDependencies(graph, from.data(), to.data(), links.size());
}
#endif

}  // namespace strata::core::hip_levels
