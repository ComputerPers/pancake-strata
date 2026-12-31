// include/strata/program/tool_guard.hpp - one request's tool calls held to the tools' schemas (serve/tool_guard.py,
// STRATA_TOOL_GUARD=1), checked on the tokens a verify window drew.
//
// The server reads the schemas and sends what a call may hold (`tool_guard=` on GEN, the text begin() takes):
//     <call>:<think>[:<open>]!<function>;...       the ids of <tool_call> and, inside the thinking, of </think> (else -1);
//                                                  open: the prompt ends inside a call, that many tokens from its <tool_call> on
//     <function> = <name>*  or  <name>[,<parameter>...]      * : only the name is held, its parameters are free
//     <parameter> = <name>[:<kinds>[:<word>|...]]            r : required; the value is an integer (i), a number (n) or one
//                                                            of the words (w); free without any of the three
// with every word percent-encoded.
// From the <tool_call> token on, a byte-level walk follows
//     <function=NAME> <parameter=NAME> VALUE </parameter> ... </function> </tool_call>
// and scan() names the first token that leaves it; the caller draws that row again under mask() (Verifier::redraw_row).
// Outside a call, inside a free value, and behind a <tool_call> that no `<` follows (an answer that shows the tag), all is free.
#pragma once
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program {

class ToolGuard {
public:
    /// `pieces`: every token's bytes (kept by the caller; empty: a token that cannot stand in a call); `ends`: the
    /// tokens that end a reply.  False with `err` when `spec` cannot be read; the request then runs without a guard.
    bool begin(const std::string& spec, std::vector<int64_t> ends, const std::vector<std::string>& pieces, std::string& err) {
        ends_ = std::move(ends);
        pieces_ = &pieces;
        const size_t bang = spec.find('!');
        char* e = nullptr;
        call_ = (int32_t) std::strtol(spec.c_str(), &e, 10);
        if (*e == ':') think_end_ = (int32_t) std::strtol(e + 1, &e, 10);
        if (*e == ':') open = std::strtol(e + 1, &e, 10);
        if (bang == std::string::npos || e != spec.c_str() + bang) { err = "a bad header"; return false; }
        thinking_ = think_end_ >= 0;
        for (const std::string& text : split(spec.substr(bang + 1), ';')) {
            std::vector<std::string> parts = split(text, ',');
            Function f;
            f.open = !parts[0].empty() && parts[0].back() == '*';
            if (f.open) parts[0].pop_back();
            f.tag = "<function=" + parts[0] + ">";
            for (size_t i = 1; i < parts.size(); ++i) {
                const std::vector<std::string> field = split(parts[i], ':');
                const std::string kinds = field.size() > 1 ? field[1] : "";
                if (kinds.find_first_not_of("rinw") != std::string::npos) { err = "an unknown kind of parameter"; return false; }
                const auto has = [&](char k) { return kinds.find(k) != std::string::npos; };
                Parameter p{"<parameter=" + field[0] + ">", has('r'), has('i'), has('n'), {}};
                if (has('w') && field.size() > 2)
                    for (const std::string& w : split(field[2], '|')) p.words.push_back(decoded(w));
                f.parameters.push_back(std::move(p));
            }
            if (parts[0].empty() || f.parameters.size() > kMaxParameters) { err = "a bad function"; return false; }
            functions_.push_back(std::move(f));
        }
        return true;
    }

    /// Follows out[0..rows) and returns the first refused row, or -1; the walk stands before that row then.
    int scan(const int32_t* out, int rows) {
        for (int t = 0; t < rows; ++t) {
            if (thinking_) { thinking_ = out[t] != think_end_; continue; }
            State next = st_;
            if (!accept(next, out[t])) return t;
            calls += st_.at == At::Idle && next.at != At::Idle;
            st_ = std::move(next);
        }
        return -1;
    }

    /// The tokens allowed next, in token_mask.hpp's encoding.  False when there are none.
    bool mask(std::vector<uint32_t>& words) const {
        words.assign((pieces_->size() + 31) / 32, 0u);
        bool first[256];   // only a token whose first byte may follow is walked
        for (int c = 0; c < 256; ++c) { State s = st_; first[c] = step(s, (char) c); }
        size_t n = 0;
        for (size_t id = 0; id < pieces_->size(); ++id) {
            const std::string& b = (*pieces_)[id];
            if (!ends((int64_t) id) && (b.empty() || !first[(unsigned char) b[0]])) continue;
            State s = st_;
            if (accept(s, (int32_t) id)) { words[id / 32] |= 1u << (id % 32); ++n; }
        }
        return n > 0;
    }

    /// The token drawn under mask(); false if it is refused after all.
    bool take(int32_t token) { ++redraws; return scan(&token, 1) < 0; }

    int64_t open = 0;   ///< the prompt's last tokens to scan() before the reply's
    int64_t calls = 0, redraws = 0;
private:
    static constexpr size_t kMaxParameters = 256;
    static constexpr int kMaxRun = 64;   // whitespace between two parts, and the characters of a number: neither may go on for ever
    struct Parameter {
        std::string tag;                 // <parameter=NAME>
        bool required, integer, number;
        std::vector<std::string> words;
        bool free() const { return !integer && !number && words.empty(); }
    };
    struct Function { std::string tag; bool open = false; std::vector<Parameter> parameters; };   // <function=NAME>
    enum class At : uint8_t { Idle, Name, Body, Value, CallEnd, Free, Typed, Word, Number, ValueEnd };
    struct State {
        At at = At::Idle;
        bool after_value = false;  // Body: a value's </parameter> was just read; it may have been part of the value
        uint8_t k = 0;             // Value, Free: matched bytes of the tag that ends it.  Number: where in it (see number())
        int run = 0, function = 0, parameter = 0;
        std::bitset<kMaxParameters> used;
        std::string buf;           // the tag or word being written
    };

    static bool space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    /// Whether buf + c begins `full`.
    static bool begins(std::string_view full, const std::string& buf, char c) {
        return full.size() > buf.size() && full[buf.size()] == c && full.substr(0, buf.size()) == buf;
    }
    static std::vector<std::string> split(const std::string& s, char sep) {
        std::vector<std::string> out(1);
        for (const char c : s)
            if (c == sep) out.emplace_back();
            else out.back() += c;
        return out;
    }
    static std::string decoded(const std::string& s) {
        std::string out;
        for (size_t i = 0; i < s.size(); ++i)
            if (s[i] == '%' && i + 2 < s.size()) {
                out += (char) std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
                i += 2;
            } else out += s[i];
        return out;
    }
    const Parameter& parameter(const State& s) const { return functions_[(size_t) s.function].parameters[(size_t) s.parameter]; }
    bool ends(int64_t id) const {
        for (const int64_t e : ends_) if (e == id) return true;
        return false;
    }
    static void go(State& s, At at) { s.at = at; s.k = 0; s.run = 0; s.buf.clear(); }

    bool accept(State& s, int32_t id) const {
        if (s.at == At::Idle) {   // a call opens at its token: the same letters in an answer's text open nothing
            if (id == call_) { s = State{}; s.at = At::Name; }
            return true;
        }
        if (ends(id)) {           // a reply that stops inside a value is the server's to repair, as without a guard
            const bool ok = s.at == At::Value || s.at == At::Free;
            s = State{};
            return ok;
        }
        if (id < 0 || (size_t) id >= pieces_->size() || (*pieces_)[(size_t) id].empty()) return false;
        for (const char c : (*pieces_)[(size_t) id])
            if (!step(s, c)) return false;
        return true;
    }

    bool step(State& s, char c) const {
        const char* tag = s.at == At::Value || s.at == At::ValueEnd ? "</parameter>" : "</tool_call>";
        bool found = false;
        switch (s.at) {
        case At::Idle: return true;
        case At::Name:
            if (s.buf.empty() && c != '<') { if (!space(c)) go(s, At::Idle); return true; }
            for (size_t i = 0; i < functions_.size(); ++i) {
                const std::string& name = functions_[i].tag;
                if (!begins(name, s.buf, c)) continue;
                found = true;
                if (name.size() != s.buf.size() + 1) continue;
                s.function = (int) i;
                go(s, functions_[i].open ? At::Free : At::Body);
                return true;
            }
            if (found) s.buf += c;
            return found;
        case At::Body: return body(s, c);
        case At::Value: case At::Free:
            s.k = (uint8_t) (c == tag[s.k] ? s.k + 1 : c == '<' ? 1 : 0);   // (either tag has one '<')
            if (tag[s.k] == '\0') { s.after_value = true; go(s, s.at == At::Value ? At::Body : At::Idle); }
            return true;
        case At::Typed:
            if (space(c)) return ++s.run <= kMaxRun;
            if ((parameter(s).integer || parameter(s).number) && (digit(c) || c == '-')) {
                go(s, At::Number);
                s.k = c == '-' ? 0 : c == '0' ? 1 : 2;
                return true;
            }
            go(s, At::Word);
            return step(s, c);
        case At::Word:
            for (const std::string& w : parameter(s).words)
                if (begins(w, s.buf, c)) { s.buf += c; return true; }
            for (const std::string& w : parameter(s).words)
                if (w == s.buf) { go(s, At::ValueEnd); return step(s, c); }
            return false;
        case At::Number: return number(s, c);
        case At::ValueEnd: case At::CallEnd:
            if (s.buf.empty() && space(c)) return ++s.run <= kMaxRun;
            if (!begins(tag, s.buf, c)) return false;
            s.buf += c;
            if (s.buf == tag) { s.after_value = false; go(s, s.at == At::ValueEnd ? At::Body : At::Idle); }
            return true;
        }
        return false;
    }

    /// Between two parameters: the next one that is declared and not written yet, or </function> once every required one is.
    bool body(State& s, char c) const {
        if (s.buf.empty() && space(c)) {
            if (++s.run > kMaxRun && s.after_value) go(s, At::Value);
            return s.run <= kMaxRun;
        }
        const Function& f = functions_[(size_t) s.function];
        bool found = false, complete = true;
        for (size_t i = 0; i < f.parameters.size(); ++i) {
            const Parameter& p = f.parameters[i];
            if (s.used[i]) continue;
            complete = complete && !p.required;
            if (!begins(p.tag, s.buf, c)) continue;
            found = true;
            if (p.tag.size() != s.buf.size() + 1) continue;
            s.used.set(i);
            s.parameter = (int) i;
            go(s, p.free() ? At::Value : At::Typed);
            return true;
        }
        if (complete && begins("</function>", s.buf, c)) {
            s.buf += c;
            if (s.buf == "</function>") go(s, At::CallEnd);
            return true;
        }
        if (found) { s.buf += c; return true; }
        // the </parameter> before this was part of the value, unless what follows it already reads as the call going on
        if (!s.after_value || s.buf.size() > 2 || s.buf == "<p" || (s.buf == "<" && (c == '/' || c == 'p'))) return false;
        const uint8_t k = begins("</parameter>", s.buf, c) ? (uint8_t) (s.buf.size() + 1) : c == '<' ? 1 : 0;
        go(s, At::Value);
        s.k = k;
        return true;
    }

    /// k: 0 after '-', 1 a leading 0, 2 whole digits, 3 after '.', 4 decimals, 5 after e, 6 after e+, 7 the exponent's digits
    bool number(State& s, char c) const {
        const bool real = parameter(s).number;
        int k = -1;
        if (digit(c)) k = s.k == 0 ? (c == '0' ? 1 : 2) : s.k == 1 ? -1 : s.k == 2 ? 2 : s.k <= 4 ? 4 : 7;
        else if (c == '.' && real && (s.k == 1 || s.k == 2)) k = 3;
        else if ((c == 'e' || c == 'E') && real && (s.k == 1 || s.k == 2 || s.k == 4)) k = 5;
        else if ((c == '+' || c == '-') && s.k == 5) k = 6;
        if (k >= 0) { s.k = (uint8_t) k; return ++s.run <= kMaxRun; }
        if (s.k != 1 && s.k != 2 && s.k != 4 && s.k != 7) return false;
        go(s, At::ValueEnd);
        return step(s, c);
    }

    std::vector<Function> functions_;
    std::vector<int64_t> ends_;
    const std::vector<std::string>* pieces_ = nullptr;
    int32_t call_ = -1, think_end_ = -1;
    bool thinking_ = false;
    State st_;
};

}  // namespace strata::program
