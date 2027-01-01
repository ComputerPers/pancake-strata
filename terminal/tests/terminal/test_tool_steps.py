"""STRATA_TOOL_STEP_SPLIT=1 (serve/tool_steps.py): call ids name their response, and a merged tool turn is put back into its
steps.  Off (the default), messages and ids are as before.  No engine."""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
from serve import tool_steps  # noqa: E402
from serve.frontend import ChatTemplate, Event, ToolCall, openai_to_messages  # noqa: E402

TEMPLATE = TERMINAL / "serve" / "chat_template.jinja"


def call(cid, name="search"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": {"q": cid}}}


def result(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


A0, A1, B0, C0 = "call_aaaaaaaaaaaaaaaa_0", "call_aaaaaaaaaaaaaaaa_1", "call_bbbbbbbbbbbbbbbb_0", "call_cccccccccccccccc_0"
USER = {"role": "user", "content": "compare these"}


def roles(messages):
    return [(m["role"], len(m.get("tool_calls") or [])) for m in messages]


class Base(unittest.TestCase):
    on = True

    def setUp(self):
        p = mock.patch.object(tool_steps, "ON", self.on)
        p.start()
        self.addCleanup(p.stop)


class Ids(Base):
    def test_calls_of_one_response_share_its_mark_and_keep_their_id(self):
        step, a, b = tool_steps.new_step(), ToolCall("search", {}), ToolCall("search", {})
        step.stamp([Event("tool_start", call=a)])
        first = a.id
        step.stamp([Event("tool_call", call=a), Event("tool_call", call=b), Event("content", "x")])
        self.assertEqual(a.id, first)
        marks = [re.fullmatch(r"call_([0-9a-f]{16})_(\d+)", c.id) for c in (a, b)]
        self.assertEqual(marks[0].group(1), marks[1].group(1))
        self.assertEqual([m.group(2) for m in marks], ["0", "1"])
        other = ToolCall("search", {})
        tool_steps.new_step().stamp([Event("tool_call", call=other)])
        self.assertNotEqual(other.id[:21], a.id[:21])


class Split(Base):
    def test_merged_turn_renders_as_the_stepped_one(self):
        merged = [USER, {"role": "assistant", "content": "", "tool_calls": [call(A0), call(A1), call(B0)]},
                  result(A0, "ra0"), result(A1, "ra1"), result(B0, "rb0")]
        stepped = [USER, {"role": "assistant", "content": "", "tool_calls": [call(A0), call(A1)]},
                   result(A0, "ra0"), result(A1, "ra1"),
                   {"role": "assistant", "content": "", "tool_calls": [call(B0)]}, result(B0, "rb0")]
        got = openai_to_messages({"messages": merged})[0]
        want = openai_to_messages({"messages": stepped})[0]
        self.assertEqual(roles(got), roles(want))
        template = ChatTemplate(TEMPLATE)
        self.assertEqual(template.render(got, enable_thinking=False), template.render(want, enable_thinking=False))

    def test_each_request_of_a_turn_continues_the_previous_one(self):
        template = ChatTemplate(TEMPLATE)
        calls, results, prompts = [], [], []
        for cid in (A0, B0, C0):
            calls.append(call(cid))
            results.append(result(cid, "r" + cid))
            msgs = [USER, {"role": "assistant", "content": "", "tool_calls": list(calls)}] + list(results)
            prompts.append(template.render(openai_to_messages({"messages": msgs})[0], add_generation_prompt=False))
        self.assertTrue(prompts[1].startswith(prompts[0]))
        self.assertTrue(prompts[2].startswith(prompts[1]))

    def test_text_of_a_finished_turn_follows_its_last_results(self):
        merged = [USER, {"role": "assistant", "content": "the answer", "tool_calls": [call(A0), call(B0)]},
                  result(A0, "ra0"), result(B0, "rb0"), {"role": "user", "content": "thanks"}]
        got = openai_to_messages({"messages": merged})[0]
        self.assertEqual(roles(got), [("user", 0), ("assistant", 1), ("tool", 0), ("assistant", 1), ("tool", 0),
                                      ("assistant", 0), ("user", 0)])
        self.assertEqual(got[5]["content"], "the answer")
        self.assertFalse(got[1]["content"])

    def test_text_and_reasoning_of_a_running_turn_are_kept(self):
        merged = [USER, {"role": "assistant", "content": "let me look", "reasoning_content": "hm",
                         "tool_calls": [call(A0), call(B0)]}, result(A0, "ra0"), result(B0, "rb0")]
        got = openai_to_messages({"messages": merged})[0]
        self.assertEqual(roles(got), [("user", 0), ("assistant", 1), ("tool", 0), ("assistant", 1), ("tool", 0)])
        self.assertEqual(got[1]["content"], "let me look")
        self.assertNotIn("reasoning_content", got[1])
        self.assertEqual(got[3]["reasoning_content"], "hm")

    def test_unclear_messages_are_left_as_sent(self):
        old = ["call_" + "0123456789abcdef01234567", "call_" + "89abcdef0123456789abcdef"]
        cases = {
            "one response": [call(A0), call(A1)],
            "ids of another form": [call(old[0]), call(old[1])],
            "a response's calls apart": [call(A0), call(B0), call(A1)],
            "a repeated id": [call(A0), call(B0), call(B0)],
            "a foreign id beside ours": [call(A0), call(old[0])],
        }
        for name, calls in cases.items():
            with self.subTest(name):
                msgs = [USER, {"role": "assistant", "content": "", "tool_calls": calls}] + [result(c["id"], "r") for c in calls]
                self.assertEqual(tool_steps.split(msgs), msgs)
        for name, results in {"a result of an unknown call": [result(A0, "r"), result("call_else", "r")],
                              "a call without a result": [result(A0, "r")]}.items():
            with self.subTest(name):
                msgs = [USER, {"role": "assistant", "content": "", "tool_calls": [call(A0), call(B0)]}] + results
                self.assertEqual(tool_steps.split(msgs), msgs)


class Off(Base):
    on = False

    def test_off_is_the_default_and_changes_nothing(self):
        msgs = [USER, {"role": "assistant", "content": "", "tool_calls": [call(A0), call(B0)]},
                result(A0, "r"), result(B0, "r")]
        self.assertIs(tool_steps.split(msgs), msgs)
        self.assertIsNone(tool_steps.new_step())
        said = []
        for env in ({}, {"STRATA_TOOL_STEP_SPLIT": "0"}):
            self.assertFalse(tool_steps.configure(env, say=said.append))
        self.assertEqual(said, [])

    def test_on_says_so(self):
        said = []
        self.assertTrue(tool_steps.configure({"STRATA_TOOL_STEP_SPLIT": "1"}, say=said.append))
        self.assertTrue(said[0].startswith("[strata] STRATA_TOOL_STEP_SPLIT=1: on"))


if __name__ == "__main__":
    unittest.main()
