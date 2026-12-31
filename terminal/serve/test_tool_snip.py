"""STRATA_TOOL_SNIP (serve/tool_snip.py, off by default).  No GPU, no model."""
import copy
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend, tool_snip


def long_output(n=500):
    lines = [f"line {i} ok" for i in range(n)]
    lines[250] = "src/foo.py:12: error: name 'x' is not defined"
    return "\n".join(lines)


def openai_request(text):
    return {"messages": [{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": None,
                          "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "a", "content": text}]}


def anthropic_request(text):
    return {"messages": [{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": text}]}]}


def tool_of(messages):
    content = [m for m in messages if m["role"] == "tool"][0]["content"]
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


class Snip(unittest.TestCase):
    def setUp(self):
        self.addCleanup(tool_snip.configure, {}, lambda m: None)

    def test_off_by_default(self):
        said = []
        self.assertFalse(tool_snip.configure({}, say=said.append))
        self.assertEqual(said, [])
        text = long_output()
        for convert, req in ((frontend.openai_to_messages, openai_request(text)),
                             (frontend.anthropic_to_messages, anthropic_request(text))):
            self.assertEqual(tool_of(convert(req)[0]), text)

    def test_start_line_says_lossy(self):
        said = []
        self.assertTrue(tool_snip.configure({"STRATA_TOOL_SNIP": "4000"}, say=said.append))
        self.assertIn("STRATA_TOOL_SNIP=4000", said[0])
        self.assertIn("LOSSY", said[0])

    def test_keeps_head_tail_and_diagnosis(self):
        text = long_output()
        out = tool_snip.snip_text(text, 1000, 5, 5, 200)
        for line in ("line 0 ok", "line 499 ok", "src/foo.py:12: error", "lines omitted (STRATA_TOOL_SNIP)"):
            self.assertIn(line, out)
        self.assertNotIn("line 100 ok", out)
        self.assertEqual(out, tool_snip.snip_text(text, 1000, 5, 5, 200))        # the same text every turn

    def test_short_or_one_line_results_stay(self):
        self.assertEqual(tool_snip.snip_text("a\nb", 1000, 1, 1, 10), "a\nb")
        self.assertEqual(tool_snip.snip_text("x" * 5000, 10, 40, 40, 10), "x" * 5000)

    def test_on_filters_tool_results_only_and_leaves_the_request(self):
        tool_snip.configure({"STRATA_TOOL_SNIP": "1000", "STRATA_TOOL_SNIP_HEAD": "5", "STRATA_TOOL_SNIP_TAIL": "5"},
                            say=lambda m: None)
        text = long_output()
        for convert, req in ((frontend.openai_to_messages, openai_request(text)),
                             (frontend.anthropic_to_messages, anthropic_request([{"type": "text", "text": text}]))):
            before = copy.deepcopy(req)
            messages = convert(req)[0]
            self.assertIn("lines omitted", tool_of(messages))
            self.assertEqual(req, before)
        user = frontend.openai_to_messages({"messages": [{"role": "user", "content": text}]})[0]
        self.assertEqual(user[0]["content"], text)


if __name__ == "__main__":
    unittest.main()
