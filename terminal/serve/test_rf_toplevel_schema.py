"""STRATA_RF_TOPLEVEL_SCHEMA (serve/structured.py, off by default).  No GPU, no model."""
import http.client
import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import structured
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


class Shape(unittest.TestCase):
    def setUp(self):
        self.addCleanup(structured.configure, {}, lambda m: None)

    def test_off_by_default_leaves_the_request(self):
        said = []
        self.assertFalse(structured.configure({}, say=said.append))
        req = {"response_format": {"type": "json_object", "schema": SCHEMA}}
        self.assertIs(structured.with_toplevel_schema(req), req)
        self.assertEqual(said, [])

    def test_on_reads_both_types(self):
        said = []
        self.assertTrue(structured.configure({"STRATA_RF_TOPLEVEL_SCHEMA": "1"}, say=said.append))
        self.assertIn("STRATA_RF_TOPLEVEL_SCHEMA=1", said[0])
        for kind in ("json_object", "json_schema"):
            req = {"response_format": {"type": kind, "schema": SCHEMA, "strict": True}}
            out = structured.with_toplevel_schema(req)
            self.assertEqual(out["response_format"],
                             {"type": "json_schema", "json_schema": {"name": "response", "schema": SCHEMA, "strict": True}})
            self.assertEqual(req["response_format"]["type"], kind)       # the caller's object is not changed

    def test_on_keeps_other_shapes(self):
        structured.configure({"STRATA_RF_TOPLEVEL_SCHEMA": "1"}, say=lambda m: None)
        for fmt in (None, "json", {"type": "text", "schema": SCHEMA}, {"type": "json_object"},
                    {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}):
            req = {"response_format": fmt}
            self.assertIs(structured.with_toplevel_schema(req), req)


class Http(unittest.TestCase):
    def setUp(self):
        self.addCleanup(structured.configure, {}, lambda m: None)

    def status(self, on):
        structured.configure({"STRATA_RF_TOPLEVEL_SCHEMA": "1"} if on else {}, say=lambda m: None)
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, '{"b": 1}', max_context=8192), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200,
                                     "reasoning_effort": "none",
                                     "response_format": {"type": "json_object", "schema": SCHEMA}}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read().decode()
        finally:
            conn.close()

    def test_the_schema_is_checked_only_when_on(self):
        status, body = self.status(False)
        self.assertEqual(status, 200, body)                             # any JSON object, as before
        structured.jsonschema_modules()
        status, body = self.status(True)
        if structured.jsonschema_modules() is None:
            self.assertEqual(status, 200, body)                         # without jsonschema: one JSON object
        else:
            self.assertEqual(status, 502, body)                         # the answer lacks "a"


if __name__ == "__main__":
    unittest.main()
