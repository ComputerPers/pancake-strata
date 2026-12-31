// STRATA_WINDOW_POLICY: the causal last-N-windows rule (spec/window_policy.hpp), CPU only.  The expected kept rows below come
// from the rule's first model (a Python script) on the same synthetic trace (rows 7 5 6 9 4 6 3 8 5 5 6 9, accepted
// 3 0 1 5 2 2 0 4 1 1 3 6).  Then with the expert rule it is used with: kept rows are uncapped, the rest are capped.
#include "strata/core/verify_ecap.hpp"
#include "strata/spec/window_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::spec;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::vector<int> run_causal(int n, int margin) {
    const int rows[12] = {7, 5, 6, 9, 4, 6, 3, 8, 5, 5, 6, 9};
    const int acc[12] = {3, 0, 1, 5, 2, 2, 0, 4, 1, 1, 3, 6};
    WindowPolicyCfg c;
    c.n = n;
    c.margin = margin;
    WindowPolicy p(c);
    std::vector<int> ks;
    for (int i = 0; i < 12; ++i) {
        ks.push_back(p.kept_rows(rows[i]));
        p.observe(acc[i]);
    }
    return ks;
}

int main() {
    // ---- the value
    CHECK(window_policy_parse(nullptr).n == 0);
    CHECK(window_policy_parse("").n == 0);
    {
        const WindowPolicyCfg c = window_policy_parse("4");
        CHECK(c.n == 4 && c.margin == 0 && c.cap == 0);
        const WindowPolicyCfg d = window_policy_parse("8,2,1");
        CHECK(d.n == 8 && d.margin == 2 && d.cap == 1);
    }
    CHECK(window_policy_parse("0").n == -1);
    CHECK(window_policy_parse("65").n == -1);
    CHECK(window_policy_parse("4,17").n == -1);
    CHECK(window_policy_parse("4,1,64").n == -1);
    CHECK(window_policy_parse("4,1,0,3").n == -1);
    CHECK(window_policy_parse("x").n == -1);
    CHECK(window_policy_parse("4,").n == -1);
    CHECK(window_policy_parse("-1").n == -1);

    // ---- the same kept rows as the oracle tool's causal rule (causal_ks)
    CHECK((run_causal(1, 0) == std::vector<int>{7, 4, 1, 2, 4, 3, 3, 1, 5, 2, 2, 4}));
    CHECK((run_causal(2, 1) == std::vector<int>{7, 5, 4, 3, 4, 6, 3, 3, 4, 5, 3, 4}));
    CHECK((run_causal(4, 0) == std::vector<int>{7, 4, 3, 3, 4, 3, 3, 4, 3, 3, 3, 4}));
    CHECK((run_causal(8, 2) == std::vector<int>{7, 5, 5, 5, 4, 6, 3, 5, 5, 5, 5, 6}));

    // ---- off: nothing changes, observe is a no-op, the window keeps every row
    {
        WindowPolicy off;
        off.observe(5);
        CHECK(!off.on() && off.kept_rows(9) == 9);
    }
    // ---- history longer than N: only the last N count (ring wraps past kMaxN)
    {
        WindowPolicyCfg c;
        c.n = 2;
        WindowPolicy p(c);
        for (int i = 0; i < 200; ++i) p.observe(0);
        p.observe(5);
        p.observe(5);
        CHECK(p.kept_rows(16) == 6);   // mean 5 -> 5 + 1
        p.observe(0);
        CHECK(p.kept_rows(16) == 4);   // mean 2.5 -> ceil 3 + 1
        CHECK(p.kept_rows(2) == 2);    // never more than T
    }
    // ---- with the expert rule: a 6-row window, one missed expert of its own per row
    {
        const int64_t T = 6, K = 1;
        int64_t first_of[6];
        bool missed[6], rd[6], dr[6];
        for (int64_t i = 0; i < T * K; ++i) { first_of[i] = i; missed[i] = true; }
        WindowPolicyCfg c;
        c.n = 1;
        WindowPolicy p(c);
        p.observe(2);   // 2 accepted -> rows 0..2 kept, 3..5 read nothing of their own
        CHECK(p.kept_rows(6) == 3);
        CHECK(strata::core::verify_ecap_drop(first_of, missed, T, K, p.kept_rows(6), c.cap, rd, dr) == 3);
        for (int i = 0; i < 6; ++i) CHECK(dr[i] == (i >= 3));
        CHECK(strata::core::verify_ecap_drop(first_of, missed, T, K, p.kept_rows(6), 1, rd, dr) == 0);   // cap 1: one each
        WindowPolicy z(c);
        z.observe(0);   // nothing accepted: only the committed row is kept
        CHECK(z.kept_rows(6) == 1);
        CHECK(strata::core::verify_ecap_drop(first_of, missed, T, K, z.kept_rows(6), c.cap, rd, dr) == 5 && !dr[0]);
        // no history: every row is kept, nothing is dropped
        WindowPolicy cold(c);
        CHECK(strata::core::verify_ecap_drop(first_of, missed, T, K, cold.kept_rows(6), c.cap, rd, dr) == 0);
        // an expert a kept row reads stays for the later rows
        first_of[5] = 1;
        CHECK(strata::core::verify_ecap_drop(first_of, missed, T, K, p.kept_rows(6), c.cap, rd, dr) == 2 && !dr[5] && dr[3] && dr[4]);
    }
    if (fails == 0) std::printf("window_policy_test: ok\n");
    return fails == 0 ? 0 : 1;
}
