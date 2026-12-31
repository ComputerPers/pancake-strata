// nan_streak_test: STRATA_NAN_RESTART (strata/core/nan_streak.hpp) - its values, and when a run of failed requests ends the engine.
// Host-only.
#include "strata/core/nan_streak.hpp"

#include <cstdio>
#include <initializer_list>

using strata::core::NanStreak;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

int main() {
    for (const char* v : {"", "0", "-3", "on", "2x", "1001", " "}) check(NanStreak::parse(v) == 0, v);
    check(NanStreak::parse(nullptr) == 0, "unset is off");
    check(NanStreak::parse("1") == 1 && NanStreak::parse("2") == 2 && NanStreak::parse("1000") == 1000, "1 to 1000");

    NanStreak off(NanStreak::parse(nullptr));
    for (int i = 0; i < 5000; ++i) check(!off.hit(), "off: it never ends the engine");
    check(!off.on(), "off");

    NanStreak one(1);
    check(one.hit(), "1: the first one ends it");

    NanStreak two(2);
    check(two.on() && !two.hit() && two.streak() == 1, "2: the first one does not");
    two.clean();
    check(two.streak() == 0 && !two.hit(), "2: a finite request between them starts again");
    check(two.hit() && two.streak() == 2, "2: two in a row end it");

    if (failures == 0) std::printf("nan_streak_test: ok\n");
    return failures == 0 ? 0 : 1;
}
