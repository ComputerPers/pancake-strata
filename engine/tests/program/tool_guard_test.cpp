// tests/program/tool_guard_test.cpp - program/tool_guard.hpp: what a tool call may hold, over a byte vocabulary (no GPU, no pack).
#include "strata/program/tool_guard.hpp"

#include <cstdio>

using strata::program::ToolGuard;

static int failed = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++failed; std::fprintf(stderr, "FAILED: %s\n", what.c_str()); }
}

static constexpr int32_t kCall = 256, kCallEnd = 257, kEos = 259, kEmpty = 260;
static std::vector<std::string> vocab() {
    std::vector<std::string> v(256);
    for (int c = 0; c < 256; ++c) v[(size_t) c] = (char) c;
    v.insert(v.end(), {"<tool_call>", "</tool_call>", "</think>", "<|im_end|>", ""});
    return v;
}
static const std::vector<std::string> kPieces = vocab();

static ToolGuard guard(const char* spec = "256:-1!get_weather,city:r,unit,days:r;typed,unit:w:celsius|fahrenheit|a%20b%7Cc,days:ri,temp:n,on:iw:true|null;long_name_and_more,x:r;long_name;open*") {
    ToolGuard g;
    std::string err;
    check(g.begin(spec, {kEos}, kPieces, err), "a spec is read");
    return g;
}
static std::vector<int32_t> tokens(const std::string& s) {
    std::vector<int32_t> out;
    for (size_t i = 0; i < s.size();) {
        int32_t id = (unsigned char) s[i];
        for (int32_t t = kCall; t <= kEos; ++t)
            if (s.compare(i, kPieces[(size_t) t].size(), kPieces[(size_t) t]) == 0) id = t;
        out.push_back(id);
        i += kPieces[(size_t) id].size();
    }
    return out;
}
/// The text up to the first refused token; the whole text when none is.
static std::string kept(ToolGuard& g, const std::string& s) {
    const std::vector<int32_t> t = tokens(s);
    const int miss = g.scan(t.data(), (int) t.size());
    std::string out;
    for (int i = 0; i < (miss < 0 ? (int) t.size() : miss); ++i) out += kPieces[(size_t) t[(size_t) i]];
    return out;
}
static void passes(const std::string& s) {
    ToolGuard g = guard();
    check(kept(g, s) == s, "passes: " + s);
}
static void stops(const std::string& s, const std::string& at) {
    ToolGuard g = guard();
    check(kept(g, s + at + "~") == s, "stops: " + s + at);
}
/// The single bytes the mask leaves after `s`, in order; `special`: a tag token it must allow.
static std::string next(const std::string& s, int32_t special = -1) {
    ToolGuard g = guard();
    check(kept(g, s) == s, "the text before a mask is kept");
    std::vector<uint32_t> w;
    check(g.mask(w), "a mask has a token");
    const auto on = [&](int32_t t) { return ((w[(size_t) t / 32] >> (t % 32)) & 1u) != 0; };
    check(!on(kEmpty), "a token without text is never allowed");
    if (special >= 0) check(on(special), "the tag's own token is allowed");
    std::string out;
    for (int32_t c = ' ' + 1; c < 256; ++c) if (on(c)) out += (char) c;
    return out;
}

int main() {
    const std::string head = "<tool_call>\n<function=get_weather>\n";
    const std::string city = "<parameter=city>\nCluj\n</parameter>\n", days = "<parameter=days>\n3\n</parameter>\n";
    const std::string end = "</function>\n</tool_call>";
    // whole calls, two in a turn, any order, no newlines, indented tags; text around a call is free, the tag in it too
    passes("A `<tool_call>` holds <function=nothing>.\n\n" + head + city + days + end + "\n" + head + days + city + end + "<|im_end|>");
    passes("<tool_call><function=get_weather><parameter=city>Cluj</parameter><parameter=days>3</parameter></function></tool_call>");
    passes("<tool_call>\n  <function=get_weather>\n    <parameter=days>  12 </parameter>\n    " + city + "  </function>\n</tool_call>");
    // names: only the tools', whole, and a long one that begins like another
    stops("<tool_call>\n<function=get_", "x");
    stops("<tool_call>\n<", "p");
    passes("<tool_call>\n<function=long_name>\n" + end);
    passes("<tool_call>\n<function=long_name_and_more>\n<parameter=x>\n</parameter>\n" + end);
    check(next("<tool_call>\n<function=long_name") == ">_", "both long names go on");
    // parameters: declared, once, and none required left out; those of `open` are free
    check(next(head) == "<" && next(head + "<") == "p", "a call without `city` and `days` cannot close");
    stops(head + city + "<", "/");
    stops(head + city + "<parameter=", "c");
    passes("<tool_call>\n<function=open>\n<any> <tool_call> {}\n" + end + "\n" + head + city + days + end);
    // a value is free, its closing tag included when the call does not go on behind it
    passes(head + "<parameter=city>\n<b> </parameter> is a tag, </parameters> none, </</parameter>\n" + days + end);
    passes(head + days + "<parameter=city>\nif (a < b) </parameter></parameter>\n" + end);
    // typed values: whole, with or without the newlines around them
    const std::string typed = "<tool_call>\n<function=typed>\n", unit = typed + "<parameter=unit>\n";
    passes(unit + "celsius\n</parameter>\n" + days + "<parameter=temp>\n-1.5e+3\n</parameter>\n<parameter=on>null</parameter>" + end);
    passes(unit + "a b|c</parameter><parameter=temp>0</parameter><parameter=on> 7 </parameter>  " + days + end);
    check(next(unit) == "acf" && next(unit + "cels") == "i", "an enum's letters");
    stops(unit + "cel", "\n");
    stops(unit + "celsius\n", "f");
    stops(unit + "celsius\n</parameter>\n<", "/");
    stops(unit + "celsius\n</parameter>\n", "x");
    stops(typed + "<parameter=days>\n", "\"");
    stops(typed + "<parameter=days>\n", "<");
    stops(typed + "<parameter=days>\n3", ".");
    stops(typed + "<parameter=days>\n0", "1");
    stops(typed + "<parameter=days>\n-", "\n");
    stops(typed + "<parameter=days>\n3\n", "4");
    stops(typed + "<parameter=days>\n3", "<|im_end|>");
    stops(typed + "<parameter=temp>\n1.", "\n");
    stops(typed + "<parameter=on>\n", "f");
    // the end of the reply: refused in a call's tags, free inside a value
    stops(head + city, "<|im_end|>");
    passes(head + "<parameter=city>\nClu<|im_end|>");
    check(next(head + city + days + "</function>\n", kCallEnd) == "<", "only </tool_call> is left");
    {   // nothing is held in the thinking
        ToolGuard g = guard("256:258!f");
        const std::string s = "<tool_call>\nanything</think>\n\n<tool_call>\n<function=f>";
        check(kept(g, s + "x") == s && g.calls == 1, "the guard starts behind the thinking");
    }
    {   // a refused token leaves the walk where it was, and the call goes on from the one drawn instead
        ToolGuard g = guard();
        check(kept(g, head + city + end) == head + city + "<", "`days` is missing");
        check(g.take('p') && g.redraws == 1, "the token drawn again is taken");
        check(kept(g, days.substr(2) + end) == days.substr(2) + end, "the call ends");
    }
    // JSON values: `j` takes {name (required), n: integer, tags: [a|b], sub: {any key: number}} or null, `any` any array or object
    const char* spec = "256:-1!json,j:rj:0,any:j:4!o:null::x:name/1r,n/2,tags/3,sub/5,k%5C%22/;s::::;i::::;a::6::;ao::::;o:::7:;"
                       ":%22a%22|%22b%22:::;n::::";
    const auto json = [&](const std::string& value, const std::string& rest = "") {
        ToolGuard g = guard(spec);
        const std::string s = "<tool_call>\n<function=json>\n<parameter=j>\n" + value;
        const std::string k = kept(g, s + rest);
        check(k == s, "json: " + value + (rest.empty() ? "" : " before " + rest) + ", kept " + k);
    };
    const std::string shut = "\n</parameter>\n</function>\n</tool_call>";
    json("{\"name\": \"x\", \"n\": -3, \"tags\": [\"a\", \"b\"], \"sub\": {\"any key\": 1.5e3, \"b\": 0}}" + shut);
    json("{\n    \"tags\": [\n        \"a\"\n    ],\n    \"sub\": {},\n    \"name\": \"a \\\"b\\\" \\u00e9 </x>\"\n}" + shut);   // indented
    json("null" + shut);
    json("{\"name\":\"\",\"tags\":[]}</parameter></function></tool_call>");
    json("{\"k\\\"\": {\"x\": [1, true]}, \"name\": \"\"}" + shut);   // a declared key that holds an escape
    json("", "[");
    json("", "\"");
    json("{", "}");
    json("{\"", "x");
    json("{\"n", "o");
    json("{\"", "\\u006eame");                       // an escape spells no other key
    json("{\"name\": ", "3");
    json("{\"name\": \"x\"", "]");
    json("{\"name\": \"x\", ", "}");
    json("{\"name\": \"x\", \"n", "ame\"");       // a key once
    json("{\"name\": \"x\", \"n\": 3", ".5");
    json("{\"n\": 3", "}");
    json("{\"tags\": [\"", "c");
    json("{\"tags\": [\"a\",", "]");
    json("{\"sub\": {\"a", "\\");
    json("{\"sub\": {\"a\": ", "\"1\"");
    json("{\"name\": \"a", "\n");
    json("{\"name\": \"a\\", "x");
    json("{\"name\": \"x\"}", ",");
    json("{\"name\": \"x\"", "<|im_end|>");
    json("{\"name\": \"x<|im_end|>");
    json("null</parameter><parameter=any>[{\"a\": [null, 1.5, {}]}, \"x\"]" + shut);
    json("null</parameter><parameter=any>", "3");
    {   // a call that is open in the prompt: read first, then held like any other
        ToolGuard g = guard("256:-1:7!long_name_and_more,x:r;long_name");
        const std::string opening = "<tool_call>\n<function=long_name_and_more>\n";
        check(!g.inside(), "nothing is read yet");
        check(g.open == 7 && kept(g, opening) == opening && g.calls == 1 && g.inside(), "the opening is read");
        check(kept(g, "</function>") == "<", "`x` is still required");
    }
    std::string err;
    for (const char* bad : {"", "256", "x:-1!f", "256:-1", "256:-1!", "256:-1:2:3!f", "256:-1!f,a:z", "256:-1!f,a:rt", "256:-1!f,a:j:0", "256:-1!f,a:j:0!s", "256:-1!f,a:j:0!a::1::"})
        check(!ToolGuard().begin(bad, {kEos}, kPieces, err), "a bad spec is refused");
    std::printf("tool_guard_test: %d failed\n", failed);
    return failed == 0 ? 0 : 1;
}
