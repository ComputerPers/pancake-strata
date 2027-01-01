"""STRATA_TRAILING_REMINDER=1 (serve/trailing_reminder.py): a reminder-only last user message moves into the system turn before
the reply.  Off (the default), prompts are as before.  Mock engine."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TERMINAL))
from serve import trailing_reminder  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

REMINDER = "<system-reminder>\nthe time is 10:00 {not a field}\n</system-reminder>"
TAIL = "<|im_start|>system\n" + REMINDER
HISTORY = [{"role": "system", "content": "be brief"},
           {"role": "user", "content": "find it"},
           {"role": "assistant", "content": "looking", "reasoning_content": "I should search",
            "tool_calls": [{"function": {"name": "search", "arguments": {"q": "it"}}}]},
           {"role": "tool", "content": "found"}]
LAST = {"role": "user", "content": REMINDER}


class Render(unittest.TestCase):
    on = True

    def setUp(self):
        p = mock.patch.object(trailing_reminder, "ON", self.on)
        p.start()
        self.addCleanup(p.stop)
        tok = ByteTokenizer()
        self.template = ChatTemplate(TERMINAL / "serve" / "chat_template.jinja")
        self.svc = Service(MockEngine(tok, ["x"]), tok, self.template, model_name="m")
        self.svc.effort_end = True

    def render(self, messages, **kwargs):
        return self.svc.render_prompt([dict(m) for m in messages], None, kwargs)

    def as_sent(self, messages):
        return self.template.render([dict(m) for m in messages])


class On(Render):
    def test_the_reminder_moves_and_every_text_stays(self):
        got = self.render(HISTORY + [LAST])
        self.assertEqual(got.count(REMINDER), 1)
        self.assertIn(TAIL + "<|im_end|>\n<|im_start|>assistant\n", got)
        for text in ("be brief", "find it", "I should search", "looking", "found"):
            self.assertIn(text, got)

    def test_the_next_request_without_it_continues_the_part_before_the_tail(self):
        got = self.render(HISTORY + [LAST])
        later = self.render(HISTORY + [{"role": "assistant", "content": "here", "reasoning_content": "done"}])
        self.assertTrue(later.startswith(got[:got.index(TAIL)]))

    def test_effort_sentence_and_thinking_off_keep_the_reminder(self):
        for kwargs in ({"reasoning_effort": "low"}, {"enable_thinking": False}):
            with self.subTest(kwargs=kwargs):
                got = self.render(HISTORY + [LAST], **kwargs)
                self.assertEqual(got.count(REMINDER), 1)
                self.assertIn(TAIL, got)
        self.assertIn("Reasoning effort is set to low", self.render(HISTORY + [LAST], reasoning_effort="low"))

    def test_other_last_messages_are_rendered_as_sent(self):
        cases = {
            "text beside the reminder": HISTORY + [{"role": "user", "content": REMINDER + "\nand also this"}],
            "a plain question": HISTORY + [{"role": "user", "content": "and now?"}],
            "no earlier question": [HISTORY[0], LAST],
            "only earlier reminders": [HISTORY[0], LAST, {"role": "assistant", "content": "ok"}, LAST],
            "a picture": HISTORY + [{"role": "user", "content": [{"type": "text", "text": REMINDER}, {"type": "image_url"}]}],
        }
        for name, messages in cases.items():
            with self.subTest(name):
                self.assertIsNone(trailing_reminder.find(messages))

    def test_a_template_that_would_lose_text_renders_as_sent(self):
        plain = self.template.render

        def lossy(messages, **kw):
            if messages[-1].get("content") != REMINDER:           # drops the reasoning once the reminder is not last
                messages = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
            return plain(messages, **kw)

        with mock.patch.object(self.template, "render", side_effect=lossy):
            got = self.render(HISTORY + [LAST])
        self.assertEqual(got, self.as_sent(HISTORY + [LAST]))

    def test_without_a_trailing_turn_nothing_changes(self):
        self.svc.effort_end = False
        self.assertEqual(self.render(HISTORY + [LAST]), self.as_sent(HISTORY + [LAST]))


class Off(Render):
    on = False

    def test_off_is_the_default_and_changes_nothing(self):
        self.assertEqual(self.render(HISTORY + [LAST]), self.as_sent(HISTORY + [LAST]))
        said = []
        self.assertFalse(trailing_reminder.configure({}, say=said.append))
        self.assertEqual(said, [])

    def test_on_says_whether_it_can_act(self):
        said = []
        trailing_reminder.configure({"STRATA_TRAILING_REMINDER": "1"}, applies=False, say=said.append)
        self.assertIn("STRATA_TRAILING_REMINDER=1: on: no effect here", said[0])


if __name__ == "__main__":
    unittest.main()
