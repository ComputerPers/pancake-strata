"""STRATA_SIDE_QUERY_ONESHOT=1 (serve/side_query.py): a /v1/messages request without tools and with one user message goes to the
engine as strata_checkpoint false.  Off (the default), the request is unchanged.  Mock engine."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
from serve import side_query  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

ONE = {"messages": [{"role": "user", "content": "summarize this page"}]}
TOOL = {"name": "read", "description": "read a file", "input_schema": {"type": "object", "properties": {}}}
TURNS = {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]}


class Engine(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class Request(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = Engine(tok, "</think>\n\nhello", max_context=4096)
        cls.httpd = serve(Service(cls.engine, tok, ChatTemplate(TERMINAL / "serve" / "chat_template.jinja")), port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/v1/messages"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def sent(self, body, on=True):
        r = urllib.request.Request(self.url, data=json.dumps({"model": "m", "max_tokens": 32, **body}).encode(),
                                   headers={"Content-Type": "application/json"})
        with mock.patch.object(side_query, "ON", on), urllib.request.urlopen(r, timeout=30) as got:
            self.assertEqual(got.status, 200)
        return self.engine.last

    def test_a_side_query_keeps_no_checkpoint(self):
        for body in (ONE, {**ONE, "system": "You are an agent.", "tools": []}):
            sampling = self.sent(body)
            self.assertIs(sampling.get("strata_checkpoint"), False)
            self.assertIn(" ckpt=0", StrataEngine.sampling_keys(sampling))

    def test_agent_turns_keep_theirs(self):
        self.assertNotIn("strata_checkpoint", self.sent({**ONE, "tools": [TOOL]}))
        self.assertNotIn("strata_checkpoint", self.sent(TURNS))

    def test_the_clients_own_value_wins(self):
        self.assertIs(self.sent({**ONE, "strata_checkpoint": True}).get("strata_checkpoint"), True)

    def test_off_changes_nothing(self):
        self.assertNotIn("strata_checkpoint", self.sent(ONE, on=False))


class Configure(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, side_query, "ON", side_query.ON)

    def test_only_1_is_on_and_says_so_once(self):
        for value in (None, "", "0", "2", "true"):
            lines = []
            self.assertFalse(side_query.configure({} if value is None else {"STRATA_SIDE_QUERY_ONESHOT": value}, say=lines.append))
            self.assertEqual(lines, [])
        for applies in (True, False):
            lines = []
            self.assertTrue(side_query.configure({"STRATA_SIDE_QUERY_ONESHOT": "1"}, applies, lines.append))
            self.assertEqual(len(lines), 1)
            self.assertEqual("no effect" in lines[0], not applies)


if __name__ == "__main__":
    unittest.main()
