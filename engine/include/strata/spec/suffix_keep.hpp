// include/strata/spec/suffix_keep.hpp - the prompt-lookup index kept from one request of a conversation to the next (STRATA_SUFFIX_KEEP=N).
//
// The serve loop's index holds the request's prompt and the reply so far, and starts again with every request.  A follow-up prompt repeats most of the
// conversation, but not the text that the client or the chat template dropped from it (the reasoning of earlier turns, a shortened tool result, a
// regenerated reply), and a model often writes that text again.  With the switch the index keeps it: a request that continues a conversation adds only the
// part of its prompt that the index does not hold.
//
// A request continues a conversation when its prompt starts with that conversation's root: its first prompt up to the last turn token, which is the system
// prompt and the first message.  Another conversation, also one with the same system prompt, never reads this one's text.  The last N conversations are
// remembered (tokens in RAM; the index is rebuilt from them when a request switches), and an index that would hold more than `spare` tokens beside the
// request's own prompt starts again from that prompt.  Drafts only: the verifier decides every token, so the output does not depend on any of this.
//
// Only the tokens stay from one request to the next.  set_prompt_len() starts the index's other per-request state again, as reset() does: the shadow copies
// and their cue scanners, the raw guard, the 8-gram index, the series counter.  forget_match() does the same for the last match and the copy cursor.
//
// Cost beside the index (which the caller makes twice as large): bytes() of token copies, at most 16 bytes per context token and conversation.  A
// follow-up adds only its new tokens.  A switch to another remembered conversation empties the index and adds that conversation's tokens again, at most two
// context lengths, on the host before the prompt is read; without the switch every request adds its whole prompt.
//
// Header only, no device types.  Index: spec::SuffixDrafter, or anything with reset(), append(ptr, n), size(), history(), forget_match(), set_prompt_len().
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixKeep {
public:
    /// `conversations`: how many are remembered (0 = off); `spare`: the most tokens an index may hold beside the request's prompt.
    SuffixKeep(int conversations, size_t spare) : max_((size_t) std::max(0, conversations)), spare_(spare) {}
    bool on() const { return max_ > 0; }
    /// The RAM of the remembered conversations' tokens, beside the index.
    size_t bytes() const {
        size_t n = 0;
        for (const Conv& c : conv_) n += (c.seq.capacity() + c.text.capacity()) * sizeof(int32_t);
        return n;
    }

    /// A request starts: `sfx` gets its prompt, after what the index already holds of this conversation.  Returns the kept tokens that are not part
    /// of the prompt's common start (0: the index holds this prompt only, as without the switch).
    template <class Index>
    size_t begin(Index& sfx, const std::vector<int64_t>& prompt, int64_t turn_token) {
        fold_reply(sfx);
        const std::vector<int32_t> ids(prompt.begin(), prompt.end());
        size_t best = conv_.size(), common = 0;
        for (size_t i = 0; i < conv_.size(); ++i) {
            const size_t l = common_start(conv_[i].seq, ids);
            if (l >= conv_[i].root && (best == conv_.size() || l > common)) { best = i; common = l; }
        }
        if (active_ != kNone && active_ != best) conv_[active_].text = sfx.history();
        size_t from = 0;
        bool keep = false;
        if (best != conv_.size()) {
            const Conv& c = conv_[best];
            // the index ends with the conversation's last token: a prompt that goes on from there is added as it is, one that left the conversation
            // earlier with some of the tokens before that point, so that the text behind the next token is the prompt's own
            from = common == c.seq.size() ? common : common - std::min(common, kOverlap);
            const size_t held = best == active_ ? sfx.size() : c.text.size();
            keep = held >= from && held - from <= spare_;
            if (keep && best != active_) {
                sfx.reset();
                sfx.append(c.text.data(), c.text.size());
            }
        } else {
            if (conv_.size() >= max_) conv_.erase(std::min_element(conv_.begin(), conv_.end(), [](const Conv& a, const Conv& b) { return a.used < b.used; }));
            best = conv_.size();
            conv_.emplace_back();
            size_t root = ids.size();
            for (size_t i = ids.size(); turn_token >= 0 && i-- > 1;)
                if (prompt[i] == turn_token) { root = i; break; }
            conv_[best].root = std::max<size_t>(1, root);
        }
        if (!keep) { sfx.reset(); from = 0; }
        const size_t kept = sfx.size() - from;
        if (!keep) conv_[best].own = 0;
        else if (Conv& c = conv_[best]; common != c.seq.size()) {   // the prompt left the conversation: its own copy starts here
            c.prefix = c.own == 0 ? common : std::min(c.prefix, common);
            c.own = sfx.size();
            c.shift = kept;
        }
        sfx.append(ids.data() + from, ids.size() - from);
        sfx.forget_match();
        sfx.set_prompt_len(sfx.size());
        Conv& c = conv_[best];
        c.seq = ids;
        c.text = {};   // the index holds it now: give the memory back
        c.used = ++clock_;
        active_ = best;
        base_ = sfx.size();
        return kept;
    }

    /// The context position of the index's token `i` (STRATA_ROUTE_MEM keeps what it knows by position); -1: text the context no longer holds.
    int64_t position(size_t i) const {
        if (active_ == kNone || conv_[active_].own == 0) return (int64_t) i;
        const Conv& c = conv_[active_];
        return i >= c.own ? (int64_t) (i - c.shift) : i < c.prefix ? (int64_t) i : -1;
    }

private:
    static constexpr size_t kNone = (size_t) -1;
    static constexpr size_t kOverlap = 64;   // the longest match the serve loop's index looks for
    struct Conv {
        std::vector<int32_t> seq;    // the last request: its prompt, then the reply
        std::vector<int32_t> text;   // what the index held when another conversation took it
        size_t root = 1;
        size_t own = 0, shift = 0;   // from `own` on the index's token i is the context's i - shift (own 0: they count alike)
        size_t prefix = 0;           // ... and below `prefix` it is the context's i
        uint64_t used = 0;
    };

    static size_t common_start(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const size_t n = std::min(a.size(), b.size());
        return (size_t) (std::mismatch(a.begin(), a.begin() + (std::ptrdiff_t) n, b.begin()).first - a.begin());
    }

    /// The last request's reply is what the index holds after its prompt.  An index that no longer ends that prompt where it did was exchanged for another
    /// one (STRATA_PIPED_LOOKUP): its conversation is forgotten.
    template <class Index>
    void fold_reply(const Index& sfx) {
        if (active_ == kNone) return;
        Conv& c = conv_[active_];
        const std::vector<int32_t>& h = sfx.history();
        const size_t tail = std::min(c.seq.size(), kOverlap);
        if (h.size() >= base_ && base_ >= tail && std::equal(c.seq.end() - (std::ptrdiff_t) tail, c.seq.end(), h.begin() + (std::ptrdiff_t) (base_ - tail))) {
            c.seq.insert(c.seq.end(), h.begin() + (std::ptrdiff_t) base_, h.end());
        } else {
            conv_.erase(conv_.begin() + (std::ptrdiff_t) active_);
            active_ = kNone;
        }
    }

    size_t max_, spare_;
    std::vector<Conv> conv_;
    size_t active_ = kNone;   // the conversation whose text the index holds
    size_t base_ = 0;         // the index's size when the last request started: its reply follows
    uint64_t clock_ = 0;
};

}  // namespace strata::spec
