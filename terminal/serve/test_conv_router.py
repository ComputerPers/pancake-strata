"""STRATA_CONV_ROUTE (serve/conv_router.py, off by default).  No GPU, no model."""
import http.client
import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import conv_router, tune
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


def user(text):
    return {"role": "user", "content": text}


class Switch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(conv_router.configure, {}, False, lambda m: None)
        self.said = []

    def configure(self, tune_on, **env):
        conv_router.configure(env, tune_on, say=self.said.append)

    def test_off_by_default_and_for_other_words(self):
        for env in ({}, {"STRATA_CONV_ROUTE": "off"}, {"STRATA_CONV_ROUTE": "1"}):
            self.configure(True, **env)
            self.assertIsNone(conv_router.ROUTE)
        self.assertEqual(self.said, [])

    def test_start_line(self):
        self.configure(False, STRATA_CONV_ROUTE="shadow", STRATA_CONV_ROUTE_BATCH_AFTER="2")
        self.assertEqual((conv_router.ROUTE_MODE, conv_router.ROUTE.batch_after, conv_router.ROUTE.cache_on), ("shadow", 2, "start"))
        self.assertEqual(len(self.said), 1)
        self.assertIn("STRATA_CONV_ROUTE=shadow", self.said[0])

    def test_on_needs_tune(self):
        self.configure(False, STRATA_CONV_ROUTE="on")
        self.assertIsNone(conv_router.ROUTE)
        self.assertIn("STRATA_TUNE=1", self.said[0])


class Routing(unittest.TestCase):
    def test_a_run_of_single_shots_turns_the_cache_off_and_a_conversation_on(self):
        r = conv_router.Router(batch_after=3)
        self.assertEqual(r.decide([user("a")])[0], None)
        self.assertEqual(r.decide([user("b")])[0], None)
        self.assertEqual(r.decide([user("c")])[0], "batch")
        self.assertEqual(r.decide([user("d")])[0], None)
        self.assertEqual(r.decide([user("a")])[0], "chat")              # seen before
        for text in "efg":
            mode = r.decide([user(text)])[0]
        self.assertEqual(mode, "batch")
        self.assertEqual(r.decide([user("h")], tools=[{"name": "t"}])[0], "chat")
        self.assertEqual((r.value("chat"), r.value("batch")), ("start", 0))

    def test_no_message_list_and_two_turns_count_as_a_conversation(self):
        for messages in (None, [user("x"), {"role": "assistant", "content": "y"}, user("z")]):
            r = conv_router.Router(batch_after=1)
            self.assertEqual(r.decide([user("a")])[0], "batch")
            self.assertEqual(r.decide(messages)[0], "chat")

    def test_revert(self):
        r = conv_router.Router(batch_after=1)
        self.assertEqual(r.decide([user("a")])[0], "batch")
        r.revert()
        self.assertEqual(r.mode, "chat")
        self.assertEqual(r.decide([user("b")])[0], "batch")


class Http(unittest.TestCase):
    def setUp(self):
        self.addCleanup(conv_router.configure, {}, False, lambda m: None)
        self.addCleanup(tune.configure, {}, lambda m: None)

    def start(self, **env):
        conv_router.configure(env, tune.configure(env, say=lambda m: None), say=lambda m: None)
        tok = ByteTokenizer()
        engine = MockEngine(tok, "hello", max_context=4096)
        self.calls = []

        def change(settings):
            self.calls.append(dict(settings))
            return dict(settings)

        engine.tune = change
        httpd = serve(Service(engine, tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja")), port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd

    def post(self, httpd, text):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [user(text)], "max_tokens": 4}),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            return r.status
        finally:
            conn.close()

    def test_routing_changes_the_engine_only_when_on(self):
        for mode, want in (("shadow", []), ("on", [{"prompt_cache": 0}, {"prompt_cache": "start"}])):
            httpd = self.start(STRATA_TUNE="1", STRATA_CONV_ROUTE=mode, STRATA_CONV_ROUTE_BATCH_AFTER="2")
            for text in ("one", "two", "three", "one"):
                self.assertEqual(self.post(httpd, text), 200)
            self.assertEqual(self.calls, want, mode)


if __name__ == "__main__":
    unittest.main()
