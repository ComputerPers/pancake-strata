"""STRATA_CONTEXT_DEDUP (serve/context_dedup.py, off by default, LOSSY): what is replaced, what never is, and that it is
prefix-stable (a conversation that grows by appending keeps every earlier message's rewritten text).  No process, no GPU."""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import context_dedup as cd  # noqa: E402
from serve import frontend  # noqa: E402


def code_file(name: str, n: int, start: int = 1, prefix: str = "opencode") -> str:
    """A file as a read tool shows it, with line numbers (opencode `00012| `, Claude Code `    12→`)."""
    lines = [f"def {name}_{i}(x):  # line {i} of {name}, padded so a block is long enough" for i in range(n)]
    if prefix == "opencode":
        return "\n".join(f"{start + i:05d}| {t}" for i, t in enumerate(lines))
    return "\n".join(f"{start + i:6d}→{t}" for i, t in enumerate(lines))


def convo(file_text: str) -> list[dict]:
    return [
        {"role": "system", "content": "You are a coding agent.\n" * 3},
        {"role": "user", "content": "read a.py twice"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {}}}]},
        {"role": "tool", "content": file_text},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {}}}]},
        {"role": "tool", "content": file_text},
    ]


class DedupTest(unittest.TestCase):
    def test_a_tool_result_sent_twice_becomes_one_reference(self):
        f = code_file("a", 120)
        out, res = cd.dedup_messages(convo(f))
        self.assertEqual(out[3]["content"], f)                     # the first copy stays whole
        self.assertIn("identical to the earlier read result", out[5]["content"])
        self.assertLess(len(out[5]["content"]), 120)
        self.assertEqual(res.results_deduped, 1)
        self.assertGreater(res.chars_saved, len(f) - 200)

    def test_moved_lines_are_replaced_block_by_block(self):
        """The same code read again at other line numbers (an edit above it): the line-number prefix is ignored."""
        first = code_file("a", 120)
        again = code_file("b", 6) + "\n" + code_file("a", 120, start=7)
        msgs = convo(first)
        msgs[5] = dict(msgs[5], content=again)
        out, res = cd.dedup_messages(msgs)
        self.assertEqual(out[3]["content"], first)
        self.assertGreater(res.blocks_deduped, 0)
        self.assertIn("identical to earlier read result", out[5]["content"])
        self.assertIn("def b_0", out[5]["content"])                # the new lines stay
        self.assertLess(len(out[5]["content"]), len(again) // 2)

    def test_claude_code_line_prefix(self):
        first = code_file("a", 120, prefix="cc")
        again = code_file("a", 120, start=31, prefix="cc")
        msgs = convo(first)
        msgs[5] = dict(msgs[5], content=again)
        out, res = cd.dedup_messages(msgs)
        self.assertGreater(res.blocks_deduped, 0)

    def test_system_and_assistant_turns_are_never_rewritten(self):
        f = code_file("a", 120)
        msgs = [{"role": "system", "content": f},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": f},             # the model quoted it: the cache holds it as written
                {"role": "user", "content": f}]
        out, res = cd.dedup_messages(msgs)
        self.assertEqual(out[0]["content"], f)
        self.assertEqual(out[2]["content"], f)
        self.assertNotEqual(out[3]["content"], f)
        self.assertIn("identical to earlier system prompt", out[3]["content"])

    def test_short_and_unique_content_is_untouched(self):
        msgs = convo(code_file("a", 2))
        out, res = cd.dedup_messages(msgs)
        self.assertEqual(out, msgs)
        self.assertEqual(res.chars_saved, 0)
        unique = [{"role": "user", "content": code_file("a", 80)}, {"role": "tool", "content": code_file("z", 80)}]
        out, res = cd.dedup_messages(unique)
        self.assertEqual(out, unique)

    def test_input_not_changed(self):
        msgs = convo(code_file("a", 120))
        snapshot = [dict(m) for m in msgs]
        cd.dedup_messages(msgs)
        self.assertEqual(msgs, snapshot)

    def test_json_wrapped_result_keeps_its_wrapper(self):
        f = code_file("a", 120)
        msgs = convo(f)
        msgs[5] = dict(msgs[5], content=json.dumps({"path": "a.py", "content": code_file("q", 5) + "\n" + f}))
        out, res = cd.dedup_messages(msgs)
        obj = json.loads(out[5]["content"])
        self.assertEqual(obj["path"], "a.py")
        self.assertIn("identical to earlier", obj["content"])

    def test_image_parts_are_kept(self):
        f = code_file("a", 120)
        msgs = convo(f)
        msgs[5] = dict(msgs[5], content=[{"type": "image", "source": "x.png"},
                                         {"type": "text", "text": code_file("q", 5) + "\n" + f}])
        out, res = cd.dedup_messages(msgs)
        self.assertEqual(out[5]["content"][0], {"type": "image", "source": "x.png"})
        self.assertIn("identical to earlier", out[5]["content"][1]["text"])

    def test_prefix_stable_as_the_conversation_grows(self):
        """Message k's rewritten text depends only on messages 0..k: dedup(history[:n]) is a prefix of dedup(history).
        That is what keeps the engine's exact prefix cache (the only exact reuse for the GDN layers) hitting."""
        rng = random.Random(7)
        files = {n: code_file(n, rng.randint(20, 90)) for n in "abcdefg"}
        history = [{"role": "system", "content": "agent rules\n" * 30 + files["g"]}]
        for turn in range(40):
            kind = rng.random()
            name = rng.choice("abcdefg")
            if kind < 0.4:
                history.append({"role": "assistant", "content": "",
                                "tool_calls": [{"function": {"name": "read", "arguments": {"p": name}}}]})
                body = files[name]
                if rng.random() < 0.5:                       # read again after an edit: lines moved, one line new
                    lines = body.split("\n")
                    lines.insert(rng.randint(0, len(lines)), f"00000| new line {turn} {'x' * 50}")
                    body = "\n".join(lines)
                history.append({"role": "tool", "content": body})
            elif kind < 0.7:
                history.append({"role": "user", "content": f"turn {turn}: look at this\n" + files[name]})
            else:
                history.append({"role": "assistant", "content": f"answer {turn}\n" + files[name][:400]})
        full, res = cd.dedup_messages(history)
        self.assertGreater(res.chars_saved, 0)
        for n in range(1, len(history) + 1):
            part, _ = cd.dedup_messages(history[:n])
            self.assertEqual(part, full[:n], f"prefix of {n} messages changed")


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cd.configure, {}, lambda m: None)

    def test_off_by_default_returns_the_same_list(self):
        said = []
        for env in ({}, {"STRATA_CONTEXT_DEDUP": "0"}):
            self.assertFalse(cd.configure(env, say=said.append))
        self.assertEqual(said, [])
        msgs = convo(code_file("a", 120))
        self.assertIs(cd.apply(msgs), msgs)

    def test_start_line_says_it_changes_the_prompt(self):
        said = []
        self.assertTrue(cd.configure({"STRATA_CONTEXT_DEDUP": "1"}, say=said.append))
        self.assertIn("STRATA_CONTEXT_DEDUP=1", said[0])
        self.assertIn("LOSSY", said[0])

    def test_both_apis_are_deduplicated_when_on(self):
        f = code_file("a", 120)
        openai = {"messages": [{"role": "user", "content": "read a.py twice"}]}
        anthropic = {"messages": [{"role": "user", "content": "read a.py twice"}]}
        for i in ("x", "y"):
            openai["messages"] += [{"role": "assistant", "content": None,
                                    "tool_calls": [{"id": i, "function": {"name": "read", "arguments": "{}"}}]},
                                   {"role": "tool", "tool_call_id": i, "content": f}]
            anthropic["messages"] += [{"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": "read", "input": {}}]},
                                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": f}]}]
        for convert, req in ((frontend.openai_to_messages, openai), (frontend.anthropic_to_messages, anthropic)):
            cd.configure({}, say=lambda m: None)
            plain = json.dumps(convert(req)[0], default=str)
            cd.configure({"STRATA_CONTEXT_DEDUP": "1"}, say=lambda m: None)
            short = json.dumps(convert(req)[0], default=str)
            self.assertLess(len(short), len(plain) * 0.7)
            self.assertIn("identical to", short)


if __name__ == "__main__":
    unittest.main()
