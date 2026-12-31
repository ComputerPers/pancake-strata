"""serve/test_tool_guard.py - STRATA_TOOL_GUARD=1 without a GPU: the engine's request line, and which requests carry it."""
import json
import os
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import tool_guard as G
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

TEMPLATE = ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja")
TEXT = {"type": "string"}
WEATHER = {"name": "get_weather", "description": "d", "parameters": {
    "type": "object", "required": ["city"], "properties": {"city": TEXT, "unit": TEXT}}}
WEATHER_TEXT = "get_weather,city:r,unit"


class TagTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<tool_call>", "</think>"]
    CALL, THINK_END = 256 + len(ByteTokenizer.SPECIALS), 257 + len(ByteTokenizer.SPECIALS)


class Schemas(unittest.TestCase):
    def test_parameters(self):
        p = {"properties": {"p": TEXT}}
        for params, want in ((p, "f,p"), ({**p, "additionalProperties": False, "required": ["p", "q"]}, "f,p:r"), ({"properties": {}}, "f"),
                             ({**p, "additionalProperties": True}, "f*"), ({**p, "additionalProperties": {}}, "f*"), ({**p, "anyOf": []}, "f*"),
                             ({"$ref": "#/x"}, "f*"), ({}, "f*"), (None, "f*"), ({"properties": {"a b": TEXT}}, "f*")):
            with self.subTest(params=params):
                self.assertEqual(G.functions([{"name": "f", "parameters": params}]), want)

    def test_values(self):
        integer, null = {"type": "integer"}, {"type": "null"}
        root = {"$defs": {"unit": {"enum": ["c", "f"]}, "a/b": integer, "loop": {"$ref": "#/$defs/loop"}, "text": TEXT}}
        for schema, want in (
                (integer, ":i"), ({"type": "number"}, ":n"), ({"type": "boolean"}, ":w:true|True|false|False"),
                ({"type": ["integer", "null"]}, ":iw:null|None"), ({"anyOf": [integer, null]}, ":iw:null|None"),
                ({"oneOf": [{"type": "number"}, {"$ref": "#/$defs/unit"}]}, ":nw:c|f"),
                ({"$ref": "#/$defs/unit"}, ":w:c|f"), ({"$ref": "#/$defs/a~1b"}, ":i"), ({"const": None}, ":w:null|None"),
                ({"type": "string", "enum": ["a b", "x|y", "a:b,c;d=!", 3]}, ":w:a%20b|x%7Cy|a%3Ab%2Cc%3Bd%3D%21|3"),
                # free: what the tags could not carry as itself, and every schema beyond a plain value
                (TEXT, ""), ({"type": ["string", "null"]}, ""), ({"anyOf": [TEXT, null]}, ""), ({"type": ["string", "array"]}, ""),
                ({"enum": ["<b>"]}, ""), ({"enum": [""]}, ""), ({"enum": []}, ""), ({"enum": [1.5]}, ""),
                ({"enum": [["a"]]}, ""), ({"enum": 3}, ""), ({"anyOf": [integer, {"enum": ["3 m"]}]}, ""), ({"anyOf": []}, ""),
                ({"allOf": [integer]}, ""), ({"$ref": "#/$defs/loop"}, ""), ({"$ref": "#/$defs/no"}, ""), ({"$ref": "other.json"}, ""),
                ({"$ref": "#/$defs/text"}, ""), ({}, ""), (True, ""), (None, ""), ({"type": 3}, ""), ({"type": []}, "")):
            with self.subTest(schema=schema):
                self.assertEqual(G.functions([{"name": "f", "parameters": {**root, "properties": {"p": schema}}}]), "f,p" + want)

    def test_json_values(self):
        integer, null, x = {"type": "integer"}, {"type": "null"}, "s::::"
        point = {"type": "object", "properties": {"x": integer, "a\"/ä": TEXT}, "required": ["x", "z"]}
        root = {"$defs": {"point": point, "tree": {"type": "object", "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/tree"}}}},
                          "loop": {"$ref": "#/$defs/loop"}}}
        points = f"o:::x:x/%sr,a%%5C%%22%%2F%%C3%%A4/%s;i::::;{x}"
        for schema, want in (
                ({"type": "array", "items": integer}, "a::1::;i::::"), ({"type": "array"}, "a::::"), ({"type": "object"}, "o::::"),
                ({"type": "array", "prefixItems": [integer], "items": integer}, "a::::"),
                ({"$ref": "#/$defs/point"}, points % (1, 2)), ({"anyOf": [{"$ref": "#/$defs/point"}, null]}, "o:null" + (points % (1, 2))[2:]),
                ({"type": "array", "items": {"$ref": "#/$defs/point"}}, "a::1::;" + points % (2, 3)),
                ({"$ref": "#/$defs/tree"}, "o:::x:kids/1;a::0::"),
                ({"type": "object", "additionalProperties": {"type": "number"}}, "o:::1:;n::::"),
                ({**point, "additionalProperties": True}, (points % (1, 2)).replace(":x:", "::", 1)),
                ({**point, "patternProperties": {"^y": {}}}, (points % (1, 2)).replace(":x:", "::", 1)),
                ({"type": "array", "items": {"enum": ["a|b", 1, None]}}, "a::1::;:%22a%7Cb%22|1|null:::"),
                ({"type": "array", "items": {"type": ["string", "boolean"]}}, "a::1::;s:true|false:::"),
                # any value where two shapes begin alike or a keyword is not read
                ({"type": "array", "items": {"anyOf": [point, {"type": "object"}]}}, "a::1::;*"),
                ({"type": "array", "items": {"allOf": [point]}}, "a::1::;*"), ({"type": "array", "items": {"$ref": "#/$defs/loop"}}, "a::1::;*"),
                ({"type": "array", "items": {"enum": [1.5]}}, "a::1::;*"), ({"type": "array", "items": True}, "a::::")):
            with self.subTest(schema=schema):
                self.assertEqual(G.functions([{"name": "f", "parameters": {**root, "properties": {"t": TEXT, "p": schema}}}]),
                                 "f,t,p:j:0!" + want)
        deep = {"type": "array"}
        for _ in range(100):
            deep = {"type": "array", "items": deep}
        self.assertLess(len(G.functions([{"name": "f", "parameters": {"properties": {"p": deep}}}])), 1000)

    def test_names(self):
        self.assertEqual(G.functions([WEATHER, {"type": "function", "function": WEATHER}], ["get_weather", "old"]),
                         WEATHER_TEXT + ";old*")
        for name in ("a>b", "a;b", "a b", "", None):
            self.assertIsNone(G.functions([WEATHER, {"name": name}]))
        self.assertEqual(G.engine_key({G.KEY: "a client's own value\nGEN 1"}), "")


class Engine(MockEngine):
    info, keys = {"tool_guard": "1"}, []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.key = G.engine_key(sampling)
        self.keys.append(self.key)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Requests(unittest.TestCase):
    def setUp(self):
        tok = TagTokenizer()
        self.engine = Engine(tok, "ok", max_context=16384)
        self.svc = Service(self.engine, tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def key(self, switch="1", **kw):
        body = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none",
                "tools": [{"type": "function", "function": WEATHER}], **kw}
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with mock.patch.dict(os.environ, {"STRATA_TOOL_GUARD": switch}), urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.engine.key

    def forced(self, opening, *replies, **kw):
        """The last pass's prompt ends with `opening`, and its key says how long that is."""
        self.engine.scripts = [self.engine.tok.encode(s, parse_special=True) for s in replies]
        self.engine.script, self.engine.turns, self.engine.keys = self.engine.scripts[0], 0, []
        key, ids = self.key(**kw), self.engine.tok.encode(opening, parse_special=True)
        self.assertEqual(self.engine.last_prompt[-len(ids):], ids)
        self.assertRegex(key, rf"^ tool_guard={TagTokenizer.CALL}:-1:{len(ids)}!")

    def test_a_forced_call(self):
        named, name = "<tool_call>\n<function=get_weather>\n", {"name": "get_weather"}
        rest = "<parameter=city>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>"
        for choice in ({"type": "function", "function": name}, {"type": "function", **name}, {"type": "any"}, "required"):
            with self.subTest(choice=choice):
                self.forced(named, rest, tool_choice=choice)
        long = {"name": "mcp__a_server_with_a_long_name__" + "and_a_tool_" * 5, "parameters": {"properties": {}}}
        both = [{"type": "function", "function": f} for f in (WEATHER, long)]
        self.forced(f"<tool_call>\n<function={long['name']}>\n", "</function>\n</tool_call><|im_end|>", tools=both,
                    tool_choice={"type": "function", "function": {"name": long["name"]}})
        self.forced("<tool_call>\n", "<function=get_weather>\n" + rest, tools=both, tool_choice="required")
        # behind the thinking: the first pass waits for its end, the next one starts inside the call
        self.forced(named, "A thought.\n</think>\n\n", rest, tool_choice="required", reasoning_effort="high")
        self.assertEqual(self.engine.keys[0], f" tool_guard={TagTokenizer.CALL}:{TagTokenizer.THINK_END}!{WEATHER_TEXT}")

    def test_which_requests(self):
        call = TagTokenizer.CALL
        self.assertEqual(self.key(), f" tool_guard={call}:-1!{WEATHER_TEXT}")
        self.assertEqual(self.key(reasoning_effort="high"), f" tool_guard={call}:{TagTokenizer.THINK_END}!{WEATHER_TEXT}")
        for kw in ({"tool_choice": "auto"}, {"tool_choice": {"type": "auto"}}):
            self.assertIn("get_weather", self.key(**kw))
        for kw in ({"switch": "0"}, {"tools": []}, {"tool_choice": "none"}):
            with self.subTest(kw=kw):
                self.assertEqual(self.key(**kw), "")
        with mock.patch.object(G, "functions", side_effect=ValueError("odd")):      # unguarded, not refused
            self.assertEqual(self.key(), "")
        self.svc.undeclared_tool_calls = "call"
        self.assertEqual(self.key(), "")
        self.svc.undeclared_tool_calls, self.engine.info = "text", {}     # an older engine, or one with --batch
        self.assertEqual(self.key(), "")
