// STRATA_STANDIN_LEARN (core/standin_learn.hpp): the scale of a stand-in, on experts whose right scale is known.
#include "strata/core/standin_learn.hpp"

#include <cstdio>
#include <cstdlib>

static void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "standin_learn_test: FAILED: %s\n", what); std::exit(1); }
}

int main() {
    using strata::core::StandinLearner;
    constexpr int64_t kLayers = 2, kExperts = 8, kN = 16, kTop = 3;
    // expert e's output is (e + 1) * x, but expert 7 has no bytes
    auto eval = [](int64_t, int32_t e, const float* x, float* y) {
        if (e == 7) return false;
        for (int i = 0; i < kN; ++i) y[i] = (float) (e + 1) * x[i];
        return true;
    };
    std::vector<float> table((size_t) (kLayers * kExperts), -1.0f), x((size_t) (2 * kN));
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) (i % 5) - 1.5f;
    {
        StandinLearner l(kLayers, kExperts, kN, 1, eval);
        require(!l.scales(table.data()), "a scale without a sample");
        // row 0: expert 1 serves for 5; row 1: 3 serves for 2 at another rank, the rest are the router's picks
        const int32_t was[] = {-1, -1, 5, 2, -1, -1}, now[] = {0, 4, 1, 3, 6, 0};
        for (int i = 0; i < 15; ++i) { l.moved(1, was, now, x.data(), 2, kTop); l.drain(); }
        require(!l.scales(table.data()), "a scale after 30 samples of the layer");
        for (int i = 0; i < 40; ++i) { l.moved(1, was, now, x.data(), 2, kTop); l.drain(); }
        require(l.scales(table.data()), "no scale after 55 samples");
        require(std::abs(table[(size_t) (kExperts + 5)] - 3.0f) < 1e-5f, "6 x over 2 x is 3");
        require(std::abs(table[(size_t) (kExperts + 2)] - 0.75f) < 1e-5f, "3 x over 4 x is 0.75");
        for (int64_t i = 0; i < kLayers * kExperts; ++i)
            if (i != kExperts + 5 && i != kExperts + 2) require(table[(size_t) i] == 1.0f, "an expert never replaced keeps 1");
        require(!l.scales(table.data()), "an unchanged table is not copied again");
        // an expert with few samples takes the layer's scale
        const int32_t was4[] = {4}, now4[] = {4};
        l.moved(1, was4, now4, x.data(), 1, 1);
        l.drain();
        require(l.scales(table.data()) && table[(size_t) (kExperts + 4)] > 0.75f && table[(size_t) (kExperts + 4)] < 3.0f, "the layer's scale");
        // no bytes: no sample
        const int32_t was7[] = {7};
        l.moved(1, was7, now4, x.data(), 1, 1);
        l.drain();
        require(l.report().find("1 not available") != std::string::npos, "a missing expert is counted");
    }
    {   // every 4th move, and out-of-range ids are no moves
        int64_t calls = 0;
        StandinLearner l(kLayers, kExperts, kN, 4, [&](int64_t, int32_t, const float*, float* y) {
            ++calls;
            for (int i = 0; i < kN; ++i) y[i] = 1.0f;
            return true;
        });
        const int32_t was[] = {3, 99, -1}, now[] = {1, 1, 1};
        for (int i = 0; i < 16; ++i) l.moved(0, was, now, x.data(), 1, kTop);
        l.drain();
        require(calls == 8, "4 of 16 moves, two experts each");
    }
    {   // destroyed with work in the queue
        StandinLearner l(kLayers, kExperts, kN, 1, eval);
        const int32_t was[] = {3}, now[] = {1};
        for (int i = 0; i < 200; ++i) l.moved(0, was, now, x.data(), 1, 1);
    }
    std::puts("standin_learn_test: ok");
    return 0;
}
