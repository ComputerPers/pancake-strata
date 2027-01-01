// STRATA_REFILL_OVERLAP: the order of the lent slots and the windows their parts join at (include/strata/program/late_refill.hpp).
#include <cstdio>

#include "strata/program/late_refill.hpp"

namespace lr = strata::program::late_refill;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // off by default: nothing set, empty, 0 and a negative value
    CHECK(!lr::config(nullptr, nullptr, nullptr, nullptr).on());
    CHECK(!lr::config("", "8", "100", "0").on());
    CHECK(!lr::config("0", nullptr, nullptr, nullptr).on());
    CHECK(!lr::config("-3", nullptr, nullptr, nullptr).on());
    CHECK(lr::parts(100, lr::config("0", "4", nullptr, nullptr)).empty());
    const lr::Config c = lr::config("2", nullptr, "16", "8192");
    CHECK(c.on() && c.windows == 2 && c.parts == 4 && c.head == 16 && c.head_min == 8192);
    CHECK(lr::config("1", "0", "-1", "-1").parts == 1 && lr::config("1", "0", "-1", "-1").head == 0);

    // the most used first, equal ones in the order they came, an index past the table counts as unused
    {
        std::vector<lr::Row> r = {{0, 10}, {1, 11}, {2, 12}, {3, 13}, {9, 14}};
        lr::order(r, {1.0f, 5.0f, 1.0f, 7.0f});
        CHECK((r == std::vector<lr::Row>{{3, 13}, {1, 11}, {0, 10}, {2, 12}, {9, 14}}));
        std::vector<lr::Row> s = {{4, 1}, {2, 2}, {3, 3}};
        lr::order(s, {});
        CHECK((s == std::vector<lr::Row>{{4, 1}, {2, 2}, {3, 3}}));
    }
    // every row in exactly one part, in order, one part every `windows` windows
    for (size_t n : {size_t(1), size_t(3), size_t(4), size_t(5), size_t(6800), size_t(6801)}) {
        const auto p = lr::parts(n, c);
        CHECK(!p.empty() && p.size() <= 4);
        size_t at = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            CHECK(p[i].lo == at && p[i].hi > p[i].lo);
            CHECK(p[i].due == (int64_t) (i + 1) * 2);
            at = p[i].hi;
        }
        CHECK(at == n);
    }
    CHECK(lr::parts(0, c).empty());
    if (failed == 0) std::printf("late_refill_test: ok\n");
    return failed == 0 ? 0 : 1;
}
