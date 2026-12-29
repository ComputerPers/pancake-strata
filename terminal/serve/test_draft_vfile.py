"""STRATA_DRAFT_VFILE: a conversation's own tool calls replayed into its files as they are now (serve/draft_vfile.py)."""
import contextlib
import io
import json
import threading
import time
import unittest
import urllib.request

from serve.draft_vfile import DraftFiles, FileText, numbered_regions, replay
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.server import ByteTokenizer, StrataEngine
from serve.test_parallel import FakeEngineCase

CODE = ["def area(w, h):", "    return w * h", "", "", "def total(items):", "    s = 0", "    for w, h in items:",
        "        s += area(w, h)", "    return s"]


def arrow(lines, first=1):
    """Claude Code's read: the number, an arrow, the line."""
    return "\n".join(f"{i:6d}→{s}" for i, s in enumerate(lines, first))


def chat(*turns):
    """(name, arguments, result) -> the template's messages."""
    out = [{"role": "user", "content": "go"}]
    for name, args, result in turns:
        out.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]})
        out.append({"role": "tool", "content": result})
    return out


def files(*turns):
    return {path: f.texts() for path, f in replay(chat(*turns)).by_path.items()}


class Reads(unittest.TestCase):
    def test_line_numbers_of_the_usual_tools_are_taken_off(self):
        lines = ["int f() {", "    return 1;", "", "}"]
        forms = {
            "arrow": arrow(lines),
            "tab": "\n".join(f"{i:6d}\t{s}" for i, s in enumerate(lines, 1)),
            "zero padded": "\n".join(f"{i:05d}| {s}" for i, s in enumerate(lines, 1)),
            "bar": "\n".join(f"{i:6d}|{s}" for i, s in enumerate(lines, 1)),
            "colon": "\n".join(f"{i}: {s}" for i, s in enumerate(lines, 1)),
        }
        for form, text in forms.items():
            with self.subTest(form):
                self.assertEqual(numbered_regions(text), ((1, tuple(lines)),))

    def test_an_indented_part_keeps_its_indentation(self):
        text = "    40|    a = 1\n    41|    b = 2\n    42|    c = 3"
        self.assertEqual(numbered_regions(text, 40), ((40, ("    a = 1", "    b = 2", "    c = 3")),))

    def test_the_tools_own_words_around_the_file_are_left_out(self):
        text = ("<path>/r/a.py</path>\n<type>file</type>\n<content>\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(CODE, 1)) +
                "\n\n(End of file - total 9 lines)\n</content>\n<system-reminder>\n1: not the file\n</system-reminder>")
        self.assertEqual(files(("read", {"filePath": "/r/a.py"}, text)), {"/r/a.py": ["\n".join(CODE)]})

    def test_a_short_file(self):
        self.assertEqual(files(("Read", {"file_path": "a"}, "     1→x = 1")), {"a": ["x = 1"]})

    def test_what_a_tool_writes_round_a_short_file_is_no_part_of_it(self):
        for n in (1, 2, 5):
            lines = CODE[:n]
            new = "<path>/r/a.py</path>\n<type>file</type>\n<content>\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(lines, 1))
            old = "<file>\n" + "\n".join(f"{i:05d}| {s}" for i, s in enumerate(lines, 1))
            for head, tail in ((new, "</content>"), (old, "</file>")):
                with self.subTest(n, tail=tail):
                    text = f"{head}\n\n(End of file - total {n} lines)\n{tail}"
                    self.assertEqual(files(("read", {"filePath": "/r/a.py"}, text)), {"/r/a.py": ["\n".join(lines)]})

    def test_a_result_without_numbers_is_the_file(self):
        text = "\n".join(CODE) + "\n"
        self.assertEqual(files(("read_file", {"path": "a.py"}, text)), {"a.py": [text]})
        log = "start\n12: one\nmiddle\n40: two\nend"        # numbers that are the text's own
        self.assertEqual(files(("read_file", {"path": "log"}, log)), {"log": [log]})

    def test_two_parts_of_a_file_meet(self):
        turns = [("Read", {"file_path": "a.py", "offset": 1, "limit": 3}, arrow(CODE[:3])),
                 ("Read", {"file_path": "a.py", "offset": 7, "limit": 3}, arrow(CODE[6:], 7))]
        self.assertEqual(files(*turns), {"a.py": ["\n".join(CODE[:3]), "\n".join(CODE[6:])]})
        turns.append(("Read", {"file_path": "a.py", "offset": 3, "limit": 5}, arrow(CODE[2:7], 3)))
        self.assertEqual(files(*turns), {"a.py": ["\n".join(CODE)]})

    def test_a_failed_read_and_another_tool_show_nothing(self):
        self.assertEqual(files(("Read", {"file_path": "a.py"}, "<tool_use_error>File does not exist.</tool_use_error>"),
                               ("grep", {"pattern": "area", "path": "src"}, "src/a.py:1:def area(w, h):"),
                               ("bash", {"command": "cat a.py"}, "x = 1")), {})


class Edits(unittest.TestCase):
    READ = ("Read", {"file_path": "/r/a.py"}, arrow(CODE))

    def after(self, name, args, result="done"):
        return files(self.READ, (name, args, result))["/r/a.py"][0].split("\n")

    def test_the_names_the_tools_use(self):
        want = CODE[:1] + ["    return h * w"] + CODE[2:]
        old, new = "return w * h", "return h * w"
        for name, args in (("Edit", {"file_path": "/r/a.py", "old_string": old, "new_string": new}),
                           ("edit", {"filePath": "/r/a.py", "oldString": old, "newString": new}),
                           ("edit", {"path": "/r/a.py", "oldText": old, "newText": new}),
                           ("edit_file", {"path": "/r/a.py", "old": old, "new": new}),
                           ("str_replace_based_edit_tool", {"command": "str_replace", "path": "/r/a.py", "old_str": old, "new_str": new}),
                           ("edit", {"path": "/r/./a.py", "edits": [{"oldText": old, "newText": new}]})):
            with self.subTest(name, keys=sorted(args)):
                self.assertEqual(self.after(name, args), want)

    def test_an_edit_that_adds_lines_moves_the_parts_after_it(self):
        f = FileText()
        f.show(1, ["a", "b"])
        f.show(10, ["c", "d"])
        self.assertTrue(f.edit("b", "b1\nb2\nb3"))
        self.assertEqual(f.regions, [(1, ["a", "b1", "b2", "b3"]), (12, ["c", "d"])])
        self.assertTrue(f.edit("b1\nb2\nb3\n", ""))     # its last line end is not in the part shown
        self.assertEqual(f.regions, [(1, ["a"]), (9, ["c", "d"])])

    def test_one_place_or_every_place(self):
        both = {"file_path": "/r/a.py", "old_string": "w, h", "new_string": "h, w"}
        self.assertEqual(self.after("Edit", both)[4:], CODE[4:])
        every = [s.replace("w, h", "h, w") for s in CODE]
        self.assertEqual(self.after("Edit", {**both, "replace_all": True}), every)
        self.assertEqual(self.after("Edit", {**both, "replace_all": "true"}), every)

    def test_edits_of_one_call_are_made_in_order(self):
        got = self.after("MultiEdit", {"file_path": "/r/a.py", "edits": [
            {"old_string": "s = 0", "new_string": "acc = 0"}, {"old_string": "    acc = 0\n", "new_string": "    acc = 0.0\n"}]})
        self.assertEqual(got[5], "    acc = 0.0")

    def test_other_indentation_than_the_files(self):
        got = self.after("edit", {"filePath": "/r/a.py", "oldString": "for w, h in items:\n    s += area(w, h)",
                                  "newString": "    for it in items:\n        s += area(*it)"})
        self.assertEqual(got, CODE[:6] + ["    for it in items:", "        s += area(*it)", "    return s"])

    def test_an_edit_that_failed_or_does_not_fit_changes_nothing(self):
        args = {"file_path": "/r/a.py", "old_string": "return s", "new_string": "return t"}
        self.assertEqual(self.after("Edit", args, "<tool_use_error>String to replace not found in file.</tool_use_error>"), CODE)
        self.assertEqual(self.after("Edit", args, "Error: File has been modified since read"), CODE)
        self.assertEqual(self.after("Edit", {**args, "old_string": "return nothing"}), CODE)
        self.assertEqual(files(("Edit", args, "done")), {})      # a file never shown

    def test_write_insert_and_a_new_file(self):
        self.assertEqual(self.after("Write", {"file_path": "/r/a.py", "content": "x = 1\n"}), ["x = 1", ""])
        self.assertEqual(self.after("str_replace_editor", {"command": "insert", "path": "/r/a.py", "insert_line": 4, "new_str": "K = 2\n"}),
                         CODE[:4] + ["K = 2"] + CODE[4:])
        self.assertEqual(self.after("insert", {"path": "/r/a.py", "insert_line": 0, "insert_text": "# top"}), ["# top"] + CODE)
        self.assertEqual(files(("Edit", {"file_path": "n.py", "old_string": "", "new_string": "y = 2"}, "ok")), {"n.py": ["y = 2"]})

    def test_a_patch(self):
        patch = "\n".join(["*** Begin Patch", "*** Update File: /r/a.py", "@@ def total(items):", "     s = 0", "-    for w, h in items:",
                           "-        s += area(w, h)", "+    for it in items:", "+        s += area(*it)", "     return s",
                           "*** Add File: /r/b.py", "+import a", "+", "+print(a.total([]))", "*** End Patch"])
        got = files(self.READ, ("apply_patch", {"patchText": patch}, "Success"))
        self.assertEqual(got, {"/r/a.py": ["\n".join(CODE[:6] + ["    for it in items:", "        s += area(*it)", "    return s"])],
                               "/r/b.py": ["import a\n\nprint(a.total([]))"]})
        gone = files(self.READ, ("apply_patch", {"input": "*** Begin Patch\n*** Delete File: /r/a.py\n*** End Patch"}, "Success"))
        self.assertEqual(gone, {})
        moved = files(self.READ, ("apply_patch", {"input": "*** Begin Patch\n*** Update File: /r/a.py\n*** Move to: /r/c.py\n@@\n"
                                                           "-    return s\n+    return s + 0\n*** End Patch"}, "Success"))
        self.assertEqual(list(moved), ["/r/c.py"])
        self.assertTrue(moved["/r/c.py"][0].endswith("return s + 0"))

    def test_a_read_after_an_edit_is_the_truth(self):
        edit = ("Edit", {"file_path": "/r/a.py", "old_string": "return s", "new_string": "return t"}, "done")
        self.assertEqual(files(self.READ, edit, self.READ)["/r/a.py"], ["\n".join(CODE)])


class Paths(unittest.TestCase):
    ROOT = ("Read", {"file_path": "a.py"}, arrow(CODE))
    EDIT = {"old_string": "return s", "new_string": "return t"}
    EDITED = "\n".join(CODE[:-1] + ["    return t"])

    def test_files_of_one_name_stay_apart(self):
        test = "def test_x():\n    return s\n"
        for root, other in (("a.py", "tests/a.py"), ("a.py", "/r/tests/a.py"), ("/r/a.py", "/r/tests/r/a.py"), ("src/a.py", "/r/lib/src/a.py")):
            read, write = ("Read", {"file_path": root}, arrow(CODE)), ("Write", {"file_path": other, "content": test}, "ok")
            edit = ("Edit", {"file_path": root, **self.EDIT}, "ok")
            with self.subTest(root=root, other=other):
                self.assertEqual(files(read, write, edit), {root: [self.EDITED], other: [test]})
                self.assertEqual(files(write, read, edit), {root: [self.EDITED], other: [test]})

    def test_a_relative_path_starts_at_the_folder_the_client_names(self):
        turns = chat(self.ROOT, ("Write", {"file_path": "/r/tests/a.py", "content": "x"}, "ok"), ("Edit", {"file_path": "/r/a.py", **self.EDIT}, "ok"))
        for said, folder in (("<env>\n  Working directory: /r\n  Platform: linux\n</env>", "/r"), ("<cwd>/r</cwd>", "/r"),
                             ("Keep your working directory.\nCurrent Working Directory (/r) Files", "/r"), ("The working directory is /r.", "/r")):
            with self.subTest(said):
                got = replay([{"role": "system", "content": said}] + turns)
                self.assertEqual(got.cwd, folder)
                self.assertEqual({p: f.texts() for p, f in got.by_path.items()}, {"/r/a.py": [self.EDITED], "/r/tests/a.py": ["x"]})
        self.assertEqual(replay([{"role": "system", "content": "Working directory: C:\\src\\r\n"}] + chat(self.ROOT)).cwd, "C:/src/r")
        later = chat(self.ROOT) + [{"role": "user", "content": "Working directory: /other"}]
        self.assertEqual(list(replay(later).by_path), ["a.py"])


class Conversations(unittest.TestCase):
    CALLS = [("c1", "Read", {"file_path": "a.py"}), ("c2", "Read", {"file_path": "b.py"})]

    def test_results_in_another_order_reach_their_own_call(self):
        openai = [{"role": "user", "content": "go"},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in self.CALLS]},
                  {"role": "tool", "tool_call_id": "c2", "content": arrow(["b1", "b2"])},
                  {"role": "tool", "tool_call_id": "c1", "content": arrow(["a1", "a2"])}]
        anthropic = [{"role": "user", "content": "go"},
                     {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in self.CALLS]},
                     {"role": "user", "content": [
                         {"type": "tool_result", "tool_use_id": "c2", "content": [{"type": "text", "text": arrow(["b1", "b2"])}]},
                         {"type": "tool_result", "tool_use_id": "c1", "content": arrow(["a1", "a2"])}]}]
        for messages in (openai_to_messages({"messages": openai})[0], anthropic_to_messages({"messages": anthropic})[0]):
            self.assertEqual({p: f.texts() for p, f in replay(messages).by_path.items()}, {"a.py": ["a1\na2"], "b.py": ["b1\nb2"]})

    def test_a_result_that_is_missing_leaves_the_reads_out(self):
        messages = chat(("Read", {"file_path": "a.py"}, arrow(CODE)))
        messages[1]["tool_calls"].append({"function": {"name": "Read", "arguments": {"file_path": "b.py"}}})
        self.assertEqual(len(replay(messages).by_path), 0)

    def test_arguments_of_no_known_kind_are_passed_over(self):
        messages = chat(("Edit", {"arguments": "{broken"}, "x"), ("Edit", {"file_path": 3, "old_string": None}, "x"),
                        ("Edit", {"file_path": "a", "edits": ["x", {"old_string": 1}]}, "x"), ("insert", {"path": "a", "insert_line": "x"}, "x"))
        messages[1]["tool_calls"][0]["function"]["arguments"] = "text"
        self.assertEqual(len(replay(messages).by_path), 0)


class Key(unittest.TestCase):
    def setUp(self):
        self.encoded = []
        tok = ByteTokenizer()

        def encode(text):
            self.encoded.append(text)
            return tok.encode(text)
        self.tok, self.encode = tok, encode

    def ids(self, text):
        return ",".join(map(str, self.tok.encode(text)))

    def test_the_file_touched_last_stands_last(self):
        a, b = ("Read", {"file_path": "a"}, arrow(["aa"])), ("Read", {"file_path": "b"}, arrow(["bb"]))
        d = DraftFiles(self.encode)
        self.assertEqual(d.key(chat(a, b)), self.ids("aa") + ",-1," + self.ids("bb"))
        edit = ("Edit", {"file_path": "a", "old_string": "aa", "new_string": "ac"}, "ok")
        self.assertEqual(d.key(chat(a, b, edit)), self.ids("bb") + ",-1," + self.ids("ac"))
        self.assertEqual(self.encoded, ["bb", "aa", "ac"])      # b was not encoded again
        self.assertEqual(d.key([{"role": "user", "content": "hello"}]), "")

    def test_a_model_that_writes_json_gets_the_text_as_json_holds_it(self):
        turn = ("Read", {"file_path": "a"}, arrow(['say("é")', "\tend"]))
        self.assertEqual(DraftFiles(self.encode, as_is=False).key(chat(turn)), self.ids('say(\\"é\\")\\n\\tend'))

    def test_the_length_is_bounded_and_the_last_file_goes_first(self):
        from serve import draft_vfile
        big = ("Write", {"file_path": "big", "content": "x" * (2 * draft_vfile.MAX_TOKENS)}, "ok")
        last = ("Write", {"file_path": "last", "content": "yy"}, "ok")
        got = DraftFiles(self.encode).key(chat(big, last)).split(",")
        self.assertLessEqual(len(got), draft_vfile.MAX_TOKENS + 1)
        self.assertEqual(got[-3:], ["-1"] + self.ids("yy").split(","))

    def test_what_is_encoded_and_kept_is_bounded(self):
        from serve import draft_vfile
        d, most = DraftFiles(self.encode), draft_vfile.MAX_TOKENS
        for i in range(30):                                     # the versions of one large file
            d.key(chat(("Write", {"file_path": "big", "content": f"{i:4d}" + "x" * (10 * most)}, "ok")))
            self.assertEqual(d.held, sum(map(len, d.seen.values())))
            self.assertLessEqual(d.held, d.KEEP_IDS)
        self.assertEqual({len(text) for text in self.encoded}, {draft_vfile.MAX_CHARS})
        self.assertEqual({len(ids) for ids in d.seen.values()}, {most})
        for i in range(2 * d.KEEP):
            d.key(chat(("Write", {"file_path": "small", "content": str(i)}, "ok")))
        self.assertEqual((len(d.seen), d.held), (d.KEEP, sum(map(len, d.seen.values()))))

    def test_only_an_engine_that_takes_the_key_gets_it(self):
        engine, cancel = StrataEngine.__new__(StrataEngine), threading.Event()
        engine.info = {"draft_file": 1}
        self.assertEqual(engine.draft_file_key(cancel), "")
        cancel._strata_draft_file = "1,2,-1,3"
        self.assertEqual(engine.draft_file_key(cancel), " draft_file=1,2,-1,3")
        for info in ({}, None, {"draft_file": 0}):
            engine.info = info
            self.assertEqual(engine.draft_file_key(cancel), "")


class Requests(FakeEngineCase):
    """An HTTP request with a read and an edit in its history -> the line the engine gets."""

    def begin(self, slots, takes=1):
        self.start(slots)
        self.engine.info["draft_file"] = takes
        self.sent = sent = []
        real = self.engine.proc.stdin

        class Pipe:
            def write(self, text):
                sent.append(text)
                return real.write(text)

            def __getattr__(self, name):
                return getattr(real, name)
        self.engine.proc.stdin = Pipe()

    def ask(self, text="go"):
        messages = [{"role": "user", "content": text}]
        for i, (name, args, result) in enumerate((("Read", {"file_path": "a"}, arrow(["one", "two"])),
                                                  ("Edit", {"file_path": "a", "old_string": "two", "new_string": "three"}, "ok"))):
            messages += [{"role": "assistant", "content": "", "tool_calls": [
                             {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                         {"role": "tool", "tool_call_id": f"c{i}", "content": result}]
        body = {"messages": messages, "max_tokens": 64, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"]

    def lines(self, word):
        return [line.split() for line in self.sent if line.split()[:1] == [word]]

    def test_the_request_line_carries_the_files(self):
        want = "draft_file=" + ",".join(map(str, ByteTokenizer().encode("one\nthree")))
        for slots in (0, 2):
            with self.subTest(slots=slots):
                self.begin(slots)
                self.assertEqual(self.ask(), "ok, done.")
                line, = self.lines("GEN")
                self.assertEqual(line.count(want), 1)
                self.assertNotIn("=", line[-1])             # the prompt's ids come last, without them
                self.assertNotIn(want.split("=")[1], line[-1])
                self.assertEqual(self.chat("no files")["choices"][0]["message"]["content"], "ok, done.")
                self.assertNotIn("draft_file", " ".join(self.lines("GEN")[-1]))
                self.tearDown()

    def test_a_batch_slot_gets_them_too(self):
        self.begin(2)
        first = threading.Thread(target=self.ask, args=("LONGREPLY",))
        first.start()
        time.sleep(0.15)
        self.ask("LONGREPLY second")
        first.join(30)
        self.assertTrue(self.lines("BGEN"))
        for line in self.lines("BGEN"):
            self.assertEqual(sum(x.startswith("draft_file=") for x in line), 1)

    def test_an_engine_that_does_not_take_them_sees_no_change(self):
        self.begin(0, takes=0)
        self.assertEqual(self.ask(), "ok, done.")
        self.assertNotIn("draft_file", "".join(self.sent))

    def test_a_failure_here_does_not_stop_the_request(self):
        self.begin(0)
        self.svc.draft_files = object()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(self.ask(), "ok, done.")
        self.assertIn("were not read for drafting", said.getvalue())
        self.assertNotIn("draft_file", "".join(self.sent))


if __name__ == "__main__":
    unittest.main()
