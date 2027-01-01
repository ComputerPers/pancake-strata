// STRATA_SESSION_KEEP_ROOT: a session file keeps the root checkpoint too; off by default.  Pure host code, no model.
// ctest runs it twice, with the switch unset and set.
#include "strata/core/conversation_file.hpp"
#include "strata/core/session_save_reclaim.hpp"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

using namespace strata::core;

static int checks_run = 0;
static void check(bool ok, const char* label) {
    ++checks_run;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

static ConversationCheckpoint ck(size_t tokens, size_t gdn_bytes = 64) {
    ConversationCheckpoint c;
    c.ids.assign(tokens, 1);
    c.gdn.assign(gdn_bytes, 2);
    return c;
}

int main() {
    const bool on = session_keep_root_env();
    // a turn checkpoint, the root, the deepest
    const std::vector<ConversationCheckpoint> chain{ck(300), ck(100, 4096), ck(700, 1 << 20)};
    check(session_root_checkpoint(chain, &chain[2]) == &chain[1], "root: the shallowest");

    const auto off = session_checkpoints_kept(chain, false);
    check(off.size() == 1 && off[0] == &chain[2], "off: the deepest only");
    const auto both = session_checkpoints_kept(chain, true);
    check(both.size() == 2 && both[0] == &chain[1] && both[1] == &chain[2], "on: root, then deepest");
    check(session_checkpoints_kept({ck(100)}, true).size() == 1, "one checkpoint: one kept");
    check(session_checkpoints_kept({ck(100), ck(100)}, true).size() == 1, "same length: one kept");
    check(session_checkpoints_kept({}, true).empty(), "no checkpoints: none");
    auto pinned = chain;
    pinned[0].pinned = true;
    const auto with_pin = session_checkpoints_kept(pinned, true);
    check(with_pin.size() == 2 && with_pin[0] == &pinned[1] && with_pin[1] == &pinned[0], "pin: root and the pinned one");

    SessionSaveLive live;
    live.state_bytes = 5000; live.tokens = 1000; live.images = 1; live.kv_layers = 13;
    const uint64_t need_one = session_save_peak_bytes(&chain[2], live);
    const uint64_t need_two = need_one + 2 * (uint64_t) chain[1].bytes();
    check(session_save_peak_bytes(off, live) == need_one, "preflight: one kept is the single-checkpoint number");
    check(session_save_peak_bytes(both, live) == need_two, "preflight: the root adds two copies of itself");

    std::vector<ConversationCheckpoint> out;
    std::string why;
    uint64_t asked = 0;
    check(session_save_checkpoints(chain, live, [&](uint64_t n, std::string&) { asked = n; return true; }, out, why),
          "save: admitted");
    check(asked == (on ? need_two : need_one), "save: asks for what it copies");
    check(out.size() == (on ? 2u : 1u) && out.back().ids.size() == 700 && out.front().ids.size() == (on ? 100u : 700u),
          "save: the copies follow the switch");
    // RAM for the deepest only: the save goes on without the root
    check(session_save_checkpoints(chain, live, [&](uint64_t n, std::string& w) { if (n > need_one) w = "low RAM"; return n <= need_one; },
                                   out, why) && out.size() == 1 && out[0].ids.size() == 700 && why.empty(),
          "save: no room for the root, the deepest alone");
    check(!session_save_checkpoints(chain, live, [](uint64_t, std::string& w) { w = "low RAM"; return false; }, out, why)
              && out.empty() && why == "low RAM", "save: no room at all, refused");

    // the RAM reclaim before a save keeps the root while there is room for it
    auto reclaimed = [&](uint64_t room_after_first) {
        auto c = chain;
        ConversationCache cache(0, 0);
        int probes = 0;
        session_save_reclaim(c, cache, live, 0, [&]() -> std::optional<uint64_t> {
            return ++probes == 1 ? 0 : room_after_first;
        });
        return c;
    };
    auto roomy = reclaimed(need_two);
    // one checkpoint has to go: the turn checkpoint with the switch on, the root (next from the back) with it off
    check(roomy.size() == 2 && roomy[0].ids.size() == (on ? 100u : 300u) && roomy[1].ids.size() == 700,
          "reclaim: the root stays with the switch on");
    auto tight = reclaimed(need_one);
    check(!tight.empty() && tight.back().ids.size() == 700, "reclaim: the deepest stays");
    check(tight.size() == 2, "reclaim: one eviction is enough for the deepest alone");
    auto none = reclaimed(0);
    check(none.size() == 1 && none[0].ids.size() == 700, "reclaim: short of RAM, the root goes too");

    std::printf("session_keep_root_test: %d checks passed (switch %s)\n", checks_run, on ? "on" : "off");
    return 0;
}
