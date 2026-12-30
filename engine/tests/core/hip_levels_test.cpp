// tests/core/hip_levels_test.cpp - the shape hip_levels.hpp gives a graph, against a model of what ROCm does with it (no GPU).
//
// The model (hip_graph_internal, ROCm 6.3 to 7.2, with the two settings on): the nodes go into one queue breadth first, and a kernel has the barrier bit
// unless it has exactly one parent, that parent has several children and another one is the first of them.  A packet with the bit starts when everything
// before it has ended, one without it when the packet before it has started.
#include "strata/core/hip_levels.hpp"

#include <cstdio>
#include <map>
#include <random>

using namespace strata::core::hip_levels;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct Packet { int node; bool barrier; };

static std::vector<Packet> rocm_queue(int n, const Edges& links) {
    std::vector<std::vector<int>> parents((size_t) n), children((size_t) n);
    for (const auto& [a, b] : links) {
        children[(size_t) a].push_back(b);
        parents[(size_t) b].push_back(a);
    }
    std::vector<int> order, waits((size_t) n);
    for (int i = 0; i < n; ++i)
        if ((waits[(size_t) i] = (int) parents[(size_t) i].size()) == 0) order.push_back(i);
    for (size_t k = 0; k < order.size(); ++k)
        for (const int b : children[(size_t) order[k]])
            if (--waits[(size_t) b] == 0) order.push_back(b);
    std::vector<Packet> queue;
    for (const int i : order) {
        const auto& p = parents[(size_t) i];
        const bool any_order = p.size() == 1 && children[(size_t) p[0]].size() > 1 && children[(size_t) p[0]][0] != i;
        queue.push_back({i, !any_order});
    }
    return queue;
}

/// The same for ROCm 10.2 (HIP 7.17, BuildSyncPlan, one queue): the graph is cut into segments (a chain ends at a fork and before a join), the segments get
/// levels and go out level by level, and the first packet of every segment but a level's first has no barrier bit.  A join has a packet here.
static std::vector<Packet> rocm_10_2_queue(int n, const Edges& links) {
    std::vector<std::vector<int>> parents((size_t) n), children((size_t) n);
    for (const auto& [a, b] : links) {
        children[(size_t) a].push_back(b);
        parents[(size_t) b].push_back(a);
    }
    const auto starts = [&](int i) { return parents[(size_t) i].size() != 1 || children[(size_t) parents[(size_t) i][0]].size() != 1; };
    std::vector<int> order, waits((size_t) n), level((size_t) n, 0);        // level: of the segment a node is in
    for (int i = 0; i < n; ++i)
        if ((waits[(size_t) i] = (int) parents[(size_t) i].size()) == 0) order.push_back(i);
    int last = 0;
    for (size_t k = 0; k < order.size(); ++k)
        for (const int b : children[(size_t) order[k]]) {
            level[(size_t) b] = std::max(level[(size_t) b], level[(size_t) order[k]] + (starts(b) ? 1 : 0));
            last = std::max(last, level[(size_t) b]);
            if (--waits[(size_t) b] == 0) order.push_back(b);
        }
    std::vector<Packet> queue;
    for (int l = 0; l <= last; ++l) {
        bool first = true;
        for (const int i : order) {
            if (level[(size_t) i] != l || !starts(i)) continue;
            queue.push_back({i, first});
            first = false;
            for (int x = i; children[(size_t) x].size() == 1 && !starts(children[(size_t) x][0]);) queue.push_back({x = children[(size_t) x][0], true});
        }
    }
    return queue;
}

/// Does every node start after all its recorded parents have ended?  That takes a barrier bit behind the parent and not behind the node.
static bool in_order(const std::vector<Packet>& queue, int n, const Edges& recorded) {
    std::vector<int> at((size_t) n, -1), barrier((size_t) n, -1);
    int k = 0, last = -1;
    for (const Packet& p : queue) {
        if (p.node >= n) continue;   // a join: no packet
        if (p.barrier) last = k;
        at[(size_t) p.node] = k++;
        barrier[(size_t) p.node] = last;
    }
    for (const auto& [a, b] : recorded)
        if (at[(size_t) a] < 0 || at[(size_t) b] < 0 || barrier[(size_t) b] <= at[(size_t) a]) return false;
    return k == n;
}

/// Is every recorded link also in the new graph, as a way from the parent to the child?
static bool contains(int total, const Edges& links, const Edges& recorded) {
    std::vector<std::vector<int>> children((size_t) total);
    for (const auto& [a, b] : links) children[(size_t) a].push_back(b);
    for (const auto& [a, b] : recorded) {
        std::vector<char> seen((size_t) total, 0);
        std::vector<int> todo{a};
        while (!todo.empty()) {
            const int x = todo.back();
            todo.pop_back();
            for (const int y : children[(size_t) x])
                if (!seen[(size_t) y]) { seen[(size_t) y] = 1; todo.push_back(y); }
        }
        if (!seen[(size_t) b]) return false;
    }
    return true;
}

/// What hipGraphExecUpdate compares of two graphs: of each node, in the order they run, its type and how many parents it has.
static std::vector<std::pair<int, int>> compared(int n, int total, const Edges& links, const std::vector<char>& is_kernel) {
    std::vector<int> parents((size_t) total, 0);
    for (const auto& l : links) ++parents[(size_t) l.second];
    std::vector<std::pair<int, int>> out;
    for (const Packet& p : rocm_queue(total, links)) out.emplace_back(p.node >= n ? 2 : is_kernel[(size_t) p.node], parents[(size_t) p.node]);
    return out;
}

/// The links, with every node named by its place in the queue.
static Edges by_place(int total, const Edges& links) {
    std::vector<int> place((size_t) total);
    int k = 0;
    for (const Packet& p : rocm_queue(total, links)) place[(size_t) p.node] = k++;
    Edges out;
    for (const auto& [a, b] : links) out.emplace_back(place[(size_t) a], place[(size_t) b]);
    std::sort(out.begin(), out.end());
    return out;
}

int main() {
    const auto kernels = [](int n) { return std::vector<char>((size_t) n, 1); };
    int joins = 0;

    // a chain stays a chain
    {
        const Edges chain{{0, 1}, {1, 2}, {2, 3}};
        const Levels by = levels_of(4, chain, kernels(4));
        CHECK(by == (Levels{{0}, {1}, {2}, {3}}));
        CHECK(links_of(by, 4, joins) == chain && joins == 0);
    }
    // two nodes side by side, twice: one join, and only the first node of a level has the barrier bit
    {
        const Edges e{{0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 5}};
        const Levels by = levels_of(6, e, kernels(6));
        CHECK(by == (Levels{{0}, {1, 2}, {3, 4}, {5}}));
        const Edges l = links_of(by, 6, joins);
        CHECK(joins == 1);
        std::vector<int> free_nodes;
        for (const Packet& p : rocm_queue(6 + joins, l))
            if (p.node < 6 && !p.barrier) free_nodes.push_back(p.node);
        CHECK(free_nodes == (std::vector<int>{2, 4}));
        free_nodes.clear();
        for (const Packet& p : rocm_10_2_queue(6 + joins, l))
            if (p.node < 6 && !p.barrier) free_nodes.push_back(p.node);
        CHECK(free_nodes == (std::vector<int>{2, 4}));
    }
    // a copy never takes the first place of its level, where the barrier bit is needed
    {
        std::vector<char> k = kernels(4);
        k[1] = 0;
        CHECK(levels_of(4, {{0, 1}, {0, 2}, {1, 3}, {2, 3}}, k) == (Levels{{0}, {2, 1}, {3}}));
    }
    // the recorded links alone are not enough for the runtime's rule: 5 is the second child of 1 and gets no barrier bit, but the first child, 4, still
    // waits for 3 and is queued later, so 5 would start beside its own parent
    {
        const Edges e{{0, 1}, {0, 2}, {2, 3}, {1, 4}, {3, 4}, {1, 5}};
        CHECK(!in_order(rocm_queue(6, e), 6, e));
        const Edges l = links_of(levels_of(6, e, kernels(6)), 6, joins);
        CHECK(in_order(rocm_queue(6 + joins, l), 6, e));
    }
    CHECK(levels_of(2, {{0, 1}, {1, 0}}, kernels(2)).empty());   // a cycle: left alone, the instantiation reports it
    CHECK(levels_of(0, {}, {}).empty());

    // any graph: every recorded link holds, in the new links and in the queue; linking the result again changes nothing
    std::mt19937 rng(1);
    for (int r = 0; r < 2000; ++r) {
        const int n = 2 + (int) (rng() % 40);
        Edges e;
        std::vector<char> k((size_t) n);
        for (int b = 0; b < n; ++b) {
            k[(size_t) b] = rng() % 8 != 0;
            for (int a = 0; a < b; ++a)
                if (rng() % (unsigned) (b - a + 1) == 0) e.emplace_back(a, b);
        }
        const Levels by = levels_of(n, e, k);
        const Edges l = links_of(by, n, joins);
        CHECK(contains(n + joins, l, e));
        CHECK(in_order(rocm_queue(n + joins, l), n, e));
        CHECK(in_order(rocm_10_2_queue(n + joins, l), n, e));
        k.resize((size_t) (n + joins), 0);
        int again = 0;
        CHECK(links_of(levels_of(n + joins, l, k), n + joins, again).size() == l.size() && again == 0);
        if (fails > 0) break;
    }

    // An update of an instantiated graph keeps the old links, so it may only go through when the new graph has the same ones.  As recorded that is not sure:
    // 0 -> 1, 0 -> 2 and 0 -> 1 -> 2 look alike to the runtime.  Linked in levels, graphs that look alike are linked alike.
    CHECK(compared(3, 3, {{0, 1}, {0, 2}}, kernels(3)) == compared(3, 3, {{0, 1}, {1, 2}}, kernels(3)));
    std::map<std::vector<std::pair<int, int>>, Edges> seen;
    int alike = 0;
    for (int r = 0; r < 20000 && fails == 0; ++r) {
        const int n = 2 + (int) (rng() % 5);
        Edges e;
        std::vector<char> k((size_t) n);
        for (int b = 0; b < n; ++b) {
            k[(size_t) b] = rng() % 8 != 0;
            for (int a = 0; a < b; ++a)
                if (rng() % 2 == 0) e.emplace_back(a, b);
        }
        const Edges l = links_of(levels_of(n, e, k), n, joins);
        const auto [it, fresh] = seen.emplace(compared(n, n + joins, l, k), by_place(n + joins, l));
        CHECK(it->second == by_place(n + joins, l));
        alike += !fresh;
    }
    CHECK(alike > 1000);

    // the switch is opt-in, and the runtimes that have a rule
    CHECK(!wanted(nullptr) && !wanted("") && !wanted("0") && wanted("1"));
    CHECK(runtime_rule(60342131) == Rule::setting && runtime_rule(70253211) == Rule::setting && runtime_rule(71726434) == Rule::built_in);
    for (const int v : {60241134, 71300000, 71500000, 71600000, 71800000, 71900000}) CHECK(runtime_rule(v) == Rule::none);

    std::printf(fails ? "%d checks failed\n" : "hip_levels: all checks passed\n", fails);
    return fails ? 1 : 0;
}
