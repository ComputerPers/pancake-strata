"""STRATA_THINKING_POLICY (serve/prompt_kind.py, off by default): nothing when off; a client's own choice is never
overridden; only a prompt that asks for a short direct answer loses its thinking."""
import http.client
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import prompt_kind as PK
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

DIRECT = "In the memo below, reply with the invoice number only:\n\nMemo: the invoice is INV-4471, dated Tuesday."
REASON = "Explain why the sky is blue, in one paragraph."
CODE = "Why does this panic?\n\nTraceback (most recent call last):\n  File \"main.py\", line 12\nKeyError: 'retries'"


def request(text, **more):
    return {"messages": [{"role": "user", "content": text}], **more}


class Policy(unittest.TestCase):
    def setUp(self):
        self.addCleanup(PK.configure, {}, lambda m: None)
        self.said = []

    def mode(self, value):
        PK.configure({"STRATA_THINKING_POLICY": value} if value else {}, say=self.said.append)

    def apply(self, req, api="openai"):
        return PK.apply(req, api, say=self.said.append)

    def test_off_by_default_and_for_a_typo(self):
        for value in ("", "off", "yes", "1"):
            self.mode(value)
            req = request(DIRECT)
            self.assertIs(self.apply(req), req)
        self.assertEqual(self.said, [])

    def test_on_turns_thinking_off_for_a_direct_prompt_in_each_api(self):
        self.mode("on")
        self.assertIn("CHANGES THE PROMPT", self.said[0])
        req = request(DIRECT)
        self.assertEqual(self.apply(req)["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", req)                        # the caller's object is not changed
        self.assertEqual(self.apply(request(DIRECT), "anthropic")["thinking"], {"type": "disabled"})

    def test_reason_and_code_prompts_keep_thinking(self):
        self.mode("on")
        for text in (REASON, CODE):
            req = request(text)
            self.assertIs(self.apply(req), req)

    def test_a_client_choice_is_never_overridden(self):
        self.mode("on")
        for more in ({"reasoning_effort": "high"}, {"reasoning_effort": False}, {"reasoning": {"effort": "low"}},
                     {"thinking": {"type": "enabled"}}, {"output_config": {"effort": "low"}},
                     {"chat_template_kwargs": {"enable_thinking": True}}, {"reasoning_budget_tokens": 100}):
            req = request(DIRECT, **more)
            self.assertIs(self.apply(req), req, more)

    def test_a_tool_result_turn_is_not_the_question(self):
        self.mode("on")
        req = request(REASON)
        req["messages"] += [{"role": "assistant", "content": "ok"},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": DIRECT}]}]
        self.assertIs(self.apply(req, "anthropic"), req)

    def test_shadow_only_logs(self):
        self.mode("shadow")
        req = request(DIRECT)
        self.assertIs(self.apply(req), req)
        self.assertIn("would turn thinking off", self.said[-1])

    def test_a_classifier_failure_leaves_the_request(self):
        self.mode("on")
        with mock.patch.object(PK, "wants_direct_answer", side_effect=RuntimeError("x")):
            req = request(DIRECT)
            self.assertIs(self.apply(req), req)
        self.assertEqual(self.apply({"messages": 5}), {"messages": 5})


class Prompt(unittest.TestCase):
    """Through the server: the counted prompt is shorter or longer only with "on", and a request with its own level is not."""

    def setUp(self):
        self.addCleanup(PK.configure, {}, lambda m: None)

    def count(self, mode, **more):
        PK.configure({"STRATA_THINKING_POLICY": mode} if mode else {}, say=lambda m: None)
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x", max_context=8192), tok, ChatTemplate(TERMINAL / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
        try:
            conn.request("POST", "/v1/messages/count_tokens", json.dumps(request(DIRECT, model="m", **more)),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            body = r.read().decode()
            self.assertEqual(r.status, 200, body)
            return json.loads(body)["input_tokens"]
        finally:
            conn.close()

    def test_the_prompt_changes_only_with_on(self):
        base = self.count("")
        off = self.count("", thinking={"type": "disabled"})
        self.assertNotEqual(base, off)
        self.assertEqual(self.count("shadow"), base)
        self.assertEqual(self.count("on"), off)
        self.assertEqual(self.count("on", thinking={"type": "enabled", "budget_tokens": 2048}),
                         self.count("", thinking={"type": "enabled", "budget_tokens": 2048}))


if __name__ == "__main__":
    unittest.main()
