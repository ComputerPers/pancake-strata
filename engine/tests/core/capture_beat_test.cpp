// capture_beat.hpp (STRATA_CAPTURE_BEAT): the switch's values and the rule for when a captured window graph beats.  No GPU.
#include <cstdio>

#include "strata/core/capture_beat.hpp"
#include "strata/core/progress.hpp"

using namespace strata::core;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(!capture_beat_parse(nullptr) && !capture_beat_parse("") && !capture_beat_parse("0") && !capture_beat_parse("on"));
    CHECK(!capture_beat_parse("11") && capture_beat_parse("1"));
    CHECK(!capture_beats(false, true, true));   // off: never, as before
    CHECK(capture_beats(true, true, true));
    CHECK(!capture_beats(true, false, true));   // the upload failed: no progress was seen
    CHECK(!capture_beats(true, true, false));   // the wait failed
    const uint64_t before = progress().beats.load();
    for (int t = 1; t <= 4; ++t)
        if (capture_beats(true, true, t != 3)) progress_beat();
    CHECK(progress().beats.load() == before + 3);
    if (failed) { std::fprintf(stderr, "capture_beat_test: %d failure(s)\n", failed); return 1; }
    std::printf("capture_beat_test: ok\n");
    return 0;
}
