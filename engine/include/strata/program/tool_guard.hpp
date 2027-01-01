// include/strata/program/tool_guard.hpp - one request's tool calls held to the tools' schemas (serve/tool_guard.py,
// STRATA_TOOL_GUARD=1), checked on the tokens a verify window drew.
//
// The server reads the schemas and sends what a call may hold (`tool_guard=` on GEN, the text begin() takes):
//     <call>:<think>[:<open>]!<function>;...[!<node>;...]     the ids of <tool_call> and, inside the thinking, of </think> (else -1);
//                                                  open: the prompt ends inside a call, that many tokens from its <tool_call> on
//     <function> = <name>*  or  <name>[,<parameter>...]      * : only the name is held, its parameters are free
//     <parameter> = <name>[:<kinds>[:<word>|...]]            r : required; the value is an integer (i), a number (n) or one
//                                                            of the words (w), or JSON (j, the word is its node's number);
//                                                            free without any of the four
//     <node> = *  or  <kinds>:<word>|...:<items>:<others>:<key>/<node>[r],...       a JSON value: a string (s), integer (i),
//                  number (n), array (a) of <items>, object (o) of the keys and of any <others> (x: none), or a word as it is
//                  written in JSON; an empty node number stands for any value
// with every word and key percent-encoded.
// From the <tool_call> token on, a byte-level walk follows
//     <function=NAME> <parameter=NAME> VALUE </parameter> ... </function> </tool_call>
// and scan() names the first token that leaves it; the caller draws that row again under mask() (Verifier::redraw_row).
// Outside a call, inside a free value, and behind a <tool_call> that no `<` follows (an answer that shows the tag), all is free.
#pragma once
#include <algorithm>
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
        const std::vector<std::string> tables = split(spec.substr(bang + 1), '!');
        if (tables.size() > 1)
            for (const std::string& text : split(tables[1], ';'))
                if (!add_node(text)) { err = "a bad JSON node"; return false; }
        for (const std::string& text : split(tables[0], ';')) {
            std::vector<std::string> parts = split(text, ',');
            Function f;
            f.open = !parts[0].empty() && parts[0].back() == '*';
            if (f.open) parts[0].pop_back();
            f.tag = "<function=" + parts[0] + ">";
            for (size_t i = 1; i < parts.size(); ++i) {
                const std::vector<std::string> field = split(parts[i], ':');
                const std::string kinds = field.size() > 1 ? field[1] : "";
                if (kinds.find_first_not_of("rinwj") != std::string::npos) { err = "an unknown kind of parameter"; return false; }
                const auto has = [&](char k) { return kinds.find(k) != std::string::npos; };
                Parameter p{"<parameter=" + field[0] + ">", has('r'), has('i'), has('n'), {}};
                if (has('w') && field.size() > 2)
                    for (const std::string& w : split(field[2], '|')) p.words.push_back(decoded(w));
                if (has('j')) p.json = field.size() > 2 ? std::atoi(field[2].c_str()) : -1;
                last_node_ = std::max(last_node_, p.json);
                f.parameters.push_back(std::move(p));
            }
            if (parts[0].empty() || f.parameters.size() > kMaxParameters) { err = "a bad function"; return false; }
            functions_.push_back(std::move(f));
        }
        if (last_node_ >= (int) nodes_.size()) { err = "a JSON node that is not there"; return false; }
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

    /// The walk stands inside a call (STRATA_VERIFY_ECAP does not cap the experts of such a window).
    bool inside() const { return st_.at != At::Idle; }

    int64_t open = 0;   ///< the prompt's last tokens to scan() before the reply's
    int64_t calls = 0, redraws = 0;
private:
    static constexpr size_t kMaxParameters = 256;
    static constexpr size_t kMaxKeys = 64, kMaxKey = 128, kMaxDepth = 64;   // of a JSON object, a key, a value
    static constexpr int kMaxRun = 64;   // whitespace between two parts, and the characters of a number: neither may go on for ever
    struct Parameter {
        std::string tag;                 // <parameter=NAME>
        bool required, integer, number;
        std::vector<std::string> words;
        int json = -1;
        bool free() const { return !integer && !number && words.empty() && json < 0; }
    };
    struct Key { std::string name; int node; bool required; };
    struct Node {   // (as it stands here: any value)
        bool string = true, integer = true, number = true, array = true, object = true, others = true;
        std::vector<std::string> words = {"true", "false", "null"};
        int items = -1, other = -1;
        std::vector<Key> keys;
    };
    struct Function { std::string tag; bool open = false; std::vector<Parameter> parameters; };   // <function=NAME>
    enum class At : uint8_t { Idle, Name, Body, Value, CallEnd, Free, Typed, Word, Number, ValueEnd, Json };
    enum class Js : uint8_t { Value, FirstItem, FirstKey, NextKey, Key, Colon, String, Escape, Hex, Number, Word, After };
    struct Open { int node; bool object; uint64_t used; };   // an array or object that is not closed yet
    struct State {
        At at = At::Idle;
        bool after_value = false;  // Body: a value's </parameter> was just read; it may have been part of the value
        uint8_t k = 0;             // Value, Free: matched bytes of the tag that ends it.  Number: where in it (see number())
        Js js = Js::Value;
        int run = 0, function = 0, parameter = 0;
        std::bitset<kMaxParameters> used;
        std::string buf;           // the tag, word or key being written
        int node = -1;             // Json: the value being written
        std::vector<Open> stack;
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
            const bool ok = s.at == At::Value || s.at == At::Free || (s.at == At::Json && s.js == Js::String);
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
        case At::Json: return json(s, c);
        case At::Typed:
            if (space(c)) return ++s.run <= kMaxRun;
            if ((parameter(s).integer || parameter(s).number) && (digit(c) || c == '-')) {
                go(s, At::Number);
                s.k = c == '-' ? 0 : c == '0' ? 1 : 2;
                return true;
            }
            go(s, At::Word);
            return step(s, c);
        case At::Word: return word(s, c, parameter(s).words);
        case At::Number: return number(s, c, parameter(s).number);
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
            go(s, p.free() ? At::Value : p.json >= 0 ? At::Json : At::Typed);
            s.node = p.json;
            s.js = Js::Value;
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
    bool number(State& s, char c, bool real) const {
        int k = -1;
        if (digit(c)) k = s.k == 0 ? (c == '0' ? 1 : 2) : s.k == 1 ? -1 : s.k == 2 ? 2 : s.k <= 4 ? 4 : 7;
        else if (c == '.' && real && (s.k == 1 || s.k == 2)) k = 3;
        else if ((c == 'e' || c == 'E') && real && (s.k == 1 || s.k == 2 || s.k == 4)) k = 5;
        else if ((c == '+' || c == '-') && s.k == 5) k = 6;
        if (k >= 0) { s.k = (uint8_t) k; return ++s.run <= kMaxRun; }
        if (s.k != 1 && s.k != 2 && s.k != 4 && s.k != 7) return false;
        done(s);
        return step(s, c);
    }
    bool word(State& s, char c, const std::vector<std::string>& words) const {
        for (const std::string& w : words)
            if (begins(w, s.buf, c)) { s.buf += c; return true; }
        for (const std::string& w : words)
            if (w == s.buf) { done(s); return step(s, c); }
        return false;
    }
    /// Behind a whole value: the parameter's, or one inside an array or object.
    static void done(State& s) {
        if (s.stack.empty()) go(s, At::ValueEnd);
        else to(s, Js::After);
    }
    static void to(State& s, Js js) { s.js = js; s.k = 0; s.run = 0; s.buf.clear(); }

    bool add_node(const std::string& text) {
        nodes_.emplace_back();
        if (text == "*") return true;
        Node& n = nodes_.back();
        const std::vector<std::string> field = split(text, ':');
        if (field.size() != 5 || field[0].find_first_not_of("sinao") != std::string::npos) return false;
        const auto has = [&](char k) { return field[0].find(k) != std::string::npos; };
        const auto number_of = [&](const std::string& t) {
            const int id = t.empty() || t == "x" ? -1 : std::atoi(t.c_str());
            last_node_ = std::max(last_node_, id);
            return id;
        };
        n.string = has('s'); n.integer = has('i'); n.number = has('n'); n.array = has('a'); n.object = has('o');
        n.words.clear();
        if (!field[1].empty())
            for (const std::string& w : split(field[1], '|')) n.words.push_back(decoded(w));
        n.items = number_of(field[2]);
        n.others = field[3] != "x";
        n.other = number_of(field[3]);
        if (!field[4].empty())
            for (const std::string& t : split(field[4], ',')) {
                const size_t slash = t.find('/');
                if (slash == std::string::npos) return false;
                const bool required = t.back() == 'r';
                n.keys.push_back({decoded(t.substr(0, slash)), number_of(t.substr(slash + 1, t.size() - slash - 1 - required)), required});
            }
        return n.keys.size() <= kMaxKeys;
    }
    const Node& node(int id) const { return id < 0 ? any_ : nodes_[(size_t) id]; }

    /// One byte of a JSON value (s.node), whitespace between its parts as the model likes it.
    bool json(State& s, char c) const {
        const bool between = s.js == Js::Value || s.js == Js::FirstItem || s.js == Js::FirstKey || s.js == Js::NextKey ||
                             s.js == Js::Colon || s.js == Js::After;
        if (between && space(c)) return ++s.run <= kMaxRun;
        switch (s.js) {
        case Js::Value: {
            const Node& n = node(s.node);
            if (c == '"' && n.string) { to(s, Js::String); return true; }
            if ((c == '{' && n.object) || (c == '[' && n.array)) {
                if (s.stack.size() >= kMaxDepth) return false;
                s.stack.push_back({s.node, c == '{', 0});
                to(s, c == '{' ? Js::FirstKey : Js::FirstItem);
                return true;
            }
            if ((digit(c) || c == '-') && (n.integer || n.number)) {
                to(s, Js::Number);
                s.k = c == '-' ? 0 : c == '0' ? 1 : 2;
                return true;
            }
            to(s, Js::Word);
            return json(s, c);
        }
        case Js::Word: return word(s, c, node(s.node).words);
        case Js::Number: return number(s, c, node(s.node).number);
        case Js::String:
            if (c == '"') done(s);
            else if (c == '\\') to(s, Js::Escape);
            return (unsigned char) c >= 0x20;
        case Js::Escape:
            to(s, c == 'u' ? Js::Hex : Js::String);
            return std::string_view("\"\\/bfnrtu").find(c) != std::string_view::npos;
        case Js::Hex:
            if (++s.k == 4) to(s, Js::String);
            return digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        case Js::Colon:
            to(s, Js::Value);
            return c == ':';
        case Js::FirstItem:
            if (c == ']') return close(s, c);
            s.node = node(s.stack.back().node).items;
            to(s, Js::Value);
            return json(s, c);
        case Js::After:
            if (c != ',') return close(s, c);
            if (!s.stack.back().object) s.node = node(s.stack.back().node).items;
            to(s, s.stack.back().object ? Js::NextKey : Js::Value);
            return !s.stack.back().object || key_left(s);
        case Js::FirstKey: case Js::NextKey:
            if (c == '}' && s.js == Js::FirstKey) return close(s, c);
            to(s, Js::Key);
            return c == '"' && key_left(s);
        case Js::Key: return key(s, c);
        }
        return false;
    }
    bool key_left(const State& s) const {
        const Node& n = node(s.stack.back().node);
        for (size_t i = 0; i < n.keys.size(); ++i) if (!((s.stack.back().used >> i) & 1u)) return true;
        return n.others;
    }
    bool close(State& s, char c) const {
        const Open& top = s.stack.back();
        const std::vector<Key>& keys = node(top.node).keys;
        for (size_t i = 0; top.object && i < keys.size(); ++i)
            if (keys[i].required && !((top.used >> i) & 1u)) return false;
        if (c != (top.object ? '}' : ']')) return false;
        s.stack.pop_back();
        done(s);
        return true;
    }
    /// A declared key once, spelled as it is; with others allowed any key, but none with an escape: it could spell a declared one.
    bool key(State& s, char c) const {
        const Node& n = node(s.stack.back().node);
        bool begun = false, taken = false;
        for (size_t i = 0; i < n.keys.size(); ++i) {
            const bool used = ((s.stack.back().used >> i) & 1u) != 0;
            begun = begun || (!used && begins(n.keys[i].name, s.buf, c));
            if (c != '"' || s.buf != n.keys[i].name) continue;
            if (used) { taken = true; continue; }
            s.stack.back().used |= 1ull << i;
            s.node = n.keys[i].node;
            to(s, Js::Colon);
            return true;
        }
        if (n.others && c == '"' && !taken && !begun) {
            s.node = n.other;
            to(s, Js::Colon);
            return true;
        }
        if (!begun && (!n.others || c == '"' || c == '\\' || (unsigned char) c < 0x20 || s.buf.size() >= kMaxKey)) return false;
        s.buf += c;
        return true;
    }

    std::vector<Function> functions_;
    std::vector<Node> nodes_;
    Node any_;
    int last_node_ = -1;
    std::vector<int64_t> ends_;
    const std::vector<std::string>* pieces_ = nullptr;
    int32_t call_ = -1, think_end_ = -1;
    bool thinking_ = false;
    State st_;
};

}  // namespace strata::program
