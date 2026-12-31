// src/spec/suffix_keep_test.cpp - SuffixKeep: what the prompt-lookup index holds from one request of a conversation to the next.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/suffix_keep.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using strata::spec::SuffixDrafter;
using strata::spec::SuffixKeep;
using Ids = std::vector<int64_t>;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr int64_t kTurn = 9;
void add(Ids& to, const Ids& more) { to.insert(to.end(), more.begin(), more.end()); }
/// n different tokens from `first` on
Ids run(int64_t first, int n) {
    Ids r;
    for (int i = 0; i < n; ++i) r.push_back(first + i);
    return r;
}
void reply(SuffixDrafter& s, const Ids& text) { for (int64_t t : text) s.append((int32_t) t); }
/// the index's proposal after `text` was generated, 4 tokens
std::vector<int32_t> next_of(SuffixDrafter& s, const Ids& text) {
    reply(s, text);
    std::vector<int32_t> out(4, -1);
    out.resize((size_t) s.propose(4, out.data()));
    return out;
}
bool ends_with(const SuffixDrafter& s, const Ids& prompt) {
    const auto& h = s.history();
    if (h.size() < prompt.size()) return false;
    for (size_t i = 0; i < prompt.size() && i < 64; ++i)
        if (h[h.size() - 1 - i] != (int32_t) prompt[prompt.size() - 1 - i]) return false;
    return true;
}
}  // namespace

int main() {
    std::printf("suffix_keep_test\n");
    const Ids sys = run(100, 200), ask_a = run(1000, 40), ask_b = run(2000, 40), think = run(3000, 50), answer = run(4000, 30);
    Ids a1 = sys;                         // system, turn, the first message, turn (the reply starts)
    a1.push_back(kTurn); add(a1, ask_a); a1.push_back(kTurn);
    Ids a2 = a1;                          // the follow-up without the reasoning of the first reply
    add(a2, answer); a2.push_back(kTurn); add(a2, run(5000, 20)); a2.push_back(kTurn);
    Ids b1 = sys;                         // another conversation with the same system prompt
    b1.push_back(kTurn); add(b1, ask_b); b1.push_back(kTurn);
    const std::vector<int32_t> thought = {3010, 3011, 3012, 3013};
    {
        SuffixDrafter s(3, 64, 8192);
        SuffixKeep k(2, 4096);
        check(k.begin(s, a1, kTurn) == 0 && s.size() == a1.size(), "a first request: its prompt only");
        reply(s, think); reply(s, answer);
        check(k.begin(s, a2, kTurn) >= think.size() && ends_with(s, a2), "a follow-up: the dropped reasoning stays, the prompt's end comes last");
        check(next_of(s, run(3000, 10)) == thought, "the dropped reasoning is proposed again");
        // another conversation: nothing of this one, and back again
        check(k.begin(s, b1, kTurn) == 0 && s.size() == b1.size(), "another conversation with the same system prompt: its prompt only");
        check(next_of(s, run(3000, 10)).empty(), "the first conversation's text is not proposed there");
        Ids a3 = a2;
        add(a3, run(6000, 10)); a3.push_back(kTurn);
        check(k.begin(s, a3, kTurn) > 0 && ends_with(s, a3) && next_of(s, run(3020, 10)) == std::vector<int32_t>({3030, 3031, 3032, 3033}),
              "back in the first conversation: its text is there again");
    }
    {
        SuffixDrafter s(3, 64, 8192);
        SuffixKeep k(1, 4096);
        k.begin(s, a1, kTurn);
        reply(s, think);
        check(k.begin(s, a1, kTurn) > 0 && ends_with(s, a1) && next_of(s, run(3000, 10)) == thought, "the same prompt again: the earlier reply is proposed");
        k.begin(s, b1, kTurn);
        check(k.begin(s, a2, kTurn) == 0 && s.size() == a2.size(), "one conversation remembered: the older one starts again");
    }
    {
        SuffixDrafter s(3, 64, 8192), plain(3, 64, 8192);
        SuffixKeep k(1, 60);
        k.begin(s, a1, kTurn);
        reply(s, think); reply(s, answer);   // more than 60 tokens beside the follow-up's prompt
        check(k.begin(s, a2, kTurn) == 0 && s.size() == a2.size(), "more text than `spare`: the index starts again from the prompt");
        for (int64_t t : a2) plain.append((int32_t) t);
        check(s.history() == plain.history(), "... and holds what it holds without the switch");
    }
    {
        SuffixDrafter s(3, 64, 8192), other(3, 64, 8192);
        SuffixKeep k(2, 4096);
        k.begin(s, a1, kTurn);
        reply(other, run(7000, 400));
        std::swap(s, other);                 // STRATA_PIPED_LOOKUP: the batch slot took the index
        check(k.begin(s, a2, kTurn) == 0 && s.size() == a2.size(), "an exchanged index: its text is not taken for the conversation's");
    }
    {   // what reset() clears beside the tokens is cleared for a follow-up too: the kept index drafts as a new one filled with the same tokens
        const auto fresh_state = [](SuffixDrafter& d) { d.set_raw_guard(true); d.set_long8_index(true); };
        SuffixDrafter s(3, 64, 8192), n(3, 64, 8192);
        fresh_state(s); fresh_state(n);
        SuffixKeep k(1, 4096);
        k.begin(s, a1, kTurn);
        reply(s, think); reply(s, answer);
        reply(s, run(3000, 10));             // the reasoning again: a proposal, which is then rejected
        std::vector<int32_t> x(4), y(4);
        const int got = s.propose(4, x.data());
        s.observe(4, 0);
        check(got > 0 && s.raw_guard_cooldown() > 0, "a rejected proposal: the raw guard cools down");
        check(k.begin(s, a2, kTurn) > 0 && s.raw_guard_cooldown() == 0 && s.last_match() == 0 && s.last_source() == 0,
              "a follow-up: the raw guard and the last match start again");
        const std::vector<int32_t> held = s.history();
        n.append(held.data(), held.size());
        n.set_prompt_len(held.size());
        bool same = true;
        for (const Ids& text : {run(3000, 12), run(1005, 9), run(4003, 14), run(8000, 5), run(100, 20)})
            for (int64_t t : text) {
                s.append((int32_t) t); n.append((int32_t) t);
                const int ks = s.propose(4, x.data()), kn = n.propose(4, y.data());
                same = same && ks == kn && std::equal(x.begin(), x.begin() + ks, y.begin()) && s.last_match() == n.last_match() && s.last_source() == n.last_source();
                s.observe(ks, ks / 2); n.observe(kn, kn / 2);
            }
        check(same, "... and every later proposal is that of a new index with the same tokens");
        check(k.bytes() > 0 && k.bytes() <= 16 * 4096, "the remembered tokens' RAM is counted");
    }
    {   // position(): where the index's tokens stand in the context of the running request
        const auto right = [](const SuffixKeep& k, const SuffixDrafter& s, const Ids& ctx, size_t& known) {
            known = 0;
            for (size_t i = 0; i < s.size(); ++i) {
                const int64_t p = k.position(i);
                if (p < 0) continue;
                ++known;
                if (p >= (int64_t) ctx.size() || (int32_t) ctx[(size_t) p] != s.history()[i]) return false;
            }
            return true;
        };
        SuffixDrafter s(3, 64, 8192);
        SuffixKeep k(2, 4096);
        size_t known = 0;
        k.begin(s, a1, kTurn);
        reply(s, think); reply(s, answer);
        Ids ctx = a1;
        add(ctx, think); add(ctx, answer);
        check(right(k, s, ctx, known) && known == s.size(), "position(): a first request and its reply count as the context does");
        k.begin(s, a2, kTurn);
        reply(s, think);
        ctx = a2; add(ctx, think);
        check(right(k, s, ctx, known) && known >= ctx.size() && known < s.size() && k.position(s.size() - 1) == (int64_t) ctx.size() - 1,
              "position(): a follow-up without the reasoning: the prompt is found, the dropped text has no position");
        Ids a3 = ctx; a3.push_back(kTurn); add(a3, run(6000, 10));
        k.begin(s, a3, kTurn);
        check(right(k, s, a3, known) && known >= a3.size() && k.position(s.size() - 1) == (int64_t) a3.size() - 1, "position(): it goes on from there");
        k.begin(s, b1, kTurn);
        check(right(k, s, b1, known) && known == b1.size(), "position(): another conversation");
        k.begin(s, a3, kTurn);
        check(right(k, s, a3, known) && known >= a3.size(), "position(): and back");
        const SuffixKeep off(0, 0);
        check(off.position(17) == 17, "position(): without the switch the index is the context");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
