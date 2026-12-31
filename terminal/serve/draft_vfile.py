"""The files of a coding conversation as they are now, for the engine's prompt lookup (STRATA_DRAFT_VFILE).

The prompt lookup drafts by copying from the prompt.  A coding agent's prompt holds a file as it was read: with line numbers,
and from before the edits that followed.  This module replays the conversation's own tool calls (read, write, edit) into the
current text of each file, without line numbers.  The engine gets that text as tokens for the lookup alone: they are no part of
the prompt, and the model checks every draft, so a file that is wrong here costs speed and never changes a reply.

A call is known by its arguments (a path with an old and a new text is an edit, whatever the tool is called), a result by its
line numbers.  What is not understood is left out.
"""
import functools
import hashlib
import itertools
import json
import posixpath
import re
import threading
from array import array
from collections import OrderedDict

MAX_TOKENS = 32768          # of all the files together; the files touched last come first
MAX_CHARS = 8 * MAX_TOKENS  # of one text: what is encoded at most to fill MAX_TOKENS

_PATH = ("file_path", "filePath", "path", "absolute_path", "target_file", "filename")
_OLD = ("old_string", "oldString", "old_str", "oldText", "old_text", "old")
_NEW = ("new_string", "newString", "new_str", "newText", "new_text", "new")
_ALL = ("replace_all", "replaceAll")
_CONTENT = ("content", "file_text", "contents")
_PATCH = ("patchText", "patch", "input", "diff")
_READ_NAME = re.compile(r"(?:^|[^a-z])(?:read|view|open|cat)", re.I)
# "    12→code" and "12<tab>code" (cat -n), "00012| code", "    12|code", "12: code"
_NUMBERED = re.compile(r"[ \t]{0,8}(\d{1,7})(\t|→|\||:)(.*)", re.S)
# what a tool writes round a read: "<content>", "<path>a.py</path>", "(End of file - total 3 lines)"
_WRAPPER = re.compile(r"\s*(?:</?[a-z_]+>.*|\([^()]*\))\s*")
_NOTE = re.compile(r"\n*<system-reminder>.*?</system-reminder>\s*", re.S)
_ABSOLUTE = re.compile(r"/|~|[a-z]:", re.I)
# the folder a client names in its prompt: "Working directory: /r", "Current Working Directory (/r)", "<cwd>/r</cwd>"
_CWD = re.compile(r"\b(?:working directory|cwd)\b[^\n/\\]{0,8}?((?:[a-z]:[/\\]|/)[^\n<>\"'`)]*)", re.I)
_FAILED = re.compile(r"\s*(?:<tool_use_error>|<error>|error\b|failed\b|file (?:not found|does not exist)|enoent\b|"
                     r"(?:the )?user (?:doesn't want|rejected|declined|denied))", re.I)


def _first(args: dict, names):
    """The first of these arguments that is a text."""
    return next((args[k] for k in names if isinstance(args.get(k), str)), None)


def _lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n")


def _whole(value, default: int) -> int:
    """A line number a call gave, as a number or as its text."""
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


@functools.lru_cache(maxsize=64)       # a conversation brings its old reads again with every turn
def numbered_regions(text: str, start: int = 1) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """The runs of lines with consecutive numbers in a read that began at line `start`, each as (first number, its lines without
    the numbers).  Empty for a text that is not numbered."""
    runs = []                       # [first number, separator, zero padded, lines]
    for line in _lines(text):
        m = _NUMBERED.match(line)
        if not m:
            continue
        number, sep, rest = int(m[1]), m[2], m[3]
        if runs and runs[-1][1] == sep and number == runs[-1][0] + len(runs[-1][3]):
            runs[-1][3].append(rest)
        else:
            runs.append([number, sep, m[1].startswith("0"), [rest]])
    # a stray "12: ..." in a text that is not numbered is no line number: short runs count at the read's start alone, and
    # most of the text has to be numbered
    runs = [r for r in runs if len(r[3]) >= 3 or r[0] in (1, start)]
    if 2 * sum(len(r[3]) for r in runs) < sum(1 for line in _lines(text) if line.strip() and not _WRAPPER.fullmatch(line)):
        return ()
    out = []
    for first, sep, padded, lines in runs:
        # "12: code" and "00012| code" write a space after the mark; "    12|code" does not, there it is the line's own
        if (sep == ":" or padded) and all(not s or s[0] == " " for s in lines):
            lines = [s[1:] for s in lines]
        out.append((first, tuple(lines)))
    return tuple(out)


class FileText:
    """A file as far as the conversation has shown it: runs of lines in order, each with the number of its first line."""

    def __init__(self):
        self.regions: list[tuple[int, list[str]]] = []

    def write(self, text: str) -> None:
        self.regions = [(1, _lines(text))]

    def show(self, start: int, lines) -> None:
        """These lines stand at `start` now, whatever stood there."""
        if not lines:
            return
        end = start + len(lines)
        kept = []
        for at, old in self.regions:
            if at < start:
                kept.append((at, old[:start - at]))
            if at + len(old) > end:
                kept.append((max(at, end), old[max(0, end - at):]))
        self._set(kept + [(start, list(lines))])

    def edit(self, old: str, new: str, every: bool = False) -> bool:
        """Replace `old` with `new` in the shown text: the first place, or every one.  False when it is not there."""
        old, new = "\n".join(_lines(old)), "\n".join(_lines(new))
        if not old:
            return False
        done, shift, out = False, 0, []
        for at, lines in self.regions:
            text = "\n".join(lines)
            if old in text and (every or not done):
                lines = text.replace(old, new, -1 if every else 1).split("\n")
                done = True
            out.append((at + shift, lines))
            shift += len(lines) - (text.count("\n") + 1)
        if not done:                # some tools find the lines with other indentation
            out = self._edit_trimmed(old, new)
            done = out is not None
        if done:
            self._set(out)
        return done

    def _edit_trimmed(self, old: str, new: str):
        want = [s.strip() for s in old.strip("\n").split("\n")]
        if not any(want):
            return None
        for i, (at, lines) in enumerate(self.regions):
            have = [s.strip() for s in lines]
            for j in range(len(have) - len(want) + 1):
                if have[j] == want[0] and have[j:j + len(want)] == want:
                    put = new.strip("\n").split("\n") if new else []
                    shift = len(put) - len(want)
                    return (self.regions[:i] + [(at, lines[:j] + put + lines[j + len(want):])] +
                            [(a + shift, s) for a, s in self.regions[i + 1:]])
        return None

    def insert(self, after: int, text: str) -> None:
        """Put these lines after line `after` (0: at the top)."""
        put = _lines(text[:-1] if text.endswith("\n") else text)
        out = []
        for at, lines in self.regions:
            if at > after + 1:
                out.append((at + len(put), lines))
            elif after < at + len(lines):
                cut = after - at + 1
                out.append((at, lines[:cut] + put + lines[cut:]))
            else:
                out.append((at, lines))
        self._set(out)

    def _set(self, regions) -> None:
        merged = []
        for at, lines in sorted((r for r in regions if r[1]), key=lambda r: r[0]):
            if merged and merged[-1][0] + len(merged[-1][1]) == at:
                merged[-1] = (merged[-1][0], merged[-1][1] + lines)
            else:
                merged.append((at, lines))
        self.regions = merged

    def texts(self) -> list[str]:
        return ["\n".join(lines) for _, lines in self.regions]


def _apply_patch(files, patch: str) -> None:
    """The `*** Begin Patch` form: per file its hunks, each the lines it takes out and the lines it puts there."""
    path, took, put = None, [], []

    def hunk():
        if path is not None and (took or put):
            old, new = "\n".join(took), "\n".join(put)
            if adding:
                files.touch(path).write(new)
            elif old and files.known(path):
                files.touch(path).edit(old, new)
        took.clear()
        put.clear()

    adding = False
    for line in _lines(patch):
        head = re.match(r"\*\*\* (Add|Update|Delete) File: (.+)", line)
        moved = re.match(r"\*\*\* Move to: (.+)", line)
        if head:
            hunk()
            path, adding = head[2].strip(), head[1] == "Add"
            if head[1] == "Delete":
                files.drop(path)
                path = None
        elif moved and path is not None:
            files.move(path, moved[1].strip())
            path = moved[1].strip()
        elif line.startswith("@@") or line.startswith("*** "):
            hunk()
        elif line.startswith("+"):
            put.append(line[1:])
        elif line.startswith("-"):
            took.append(line[1:])
        elif line.startswith(" ") or not line:
            took.append(line[1:])
            put.append(line[1:])
    hunk()


class Files:
    """The files a conversation has shown, the one touched last at the end."""

    def __init__(self, cwd: str = ""):
        """`cwd`: the folder relative paths start from ("": not known)."""
        self.cwd = cwd
        self.by_path: OrderedDict[str, FileText] = OrderedDict()

    def _key(self, path: str) -> str:
        """"/r/src/a.py" and "src/a.py" are one file when the folder is known to be /r.  Otherwise they stay two: "a.py" can as well
        be another file than "/r/tests/a.py", and a mix of two files is worse than a file seen in part."""
        path = path.strip().replace("\\", "/")
        if self.cwd and not _ABSOLUTE.match(path):
            path = f"{self.cwd}/{path}"
        return posixpath.normpath(path)

    def known(self, path: str) -> bool:
        return self._key(path) in self.by_path

    def touch(self, path: str) -> FileText:
        key = self._key(path)
        got = self.by_path.setdefault(key, FileText())
        self.by_path.move_to_end(key)
        return got

    def drop(self, path: str) -> None:
        self.by_path.pop(self._key(path), None)

    def move(self, path: str, to: str) -> None:
        got = self.by_path.pop(self._key(path), None)
        if got is not None:
            self.by_path[self._key(to)] = got

    def call(self, name: str, args: dict, result: str | None) -> None:
        """One tool call and its result (None: the conversation has no result for it)."""
        if result is not None and len(result) < 2000 and _FAILED.match(result):
            return
        patch = _first(args, _PATCH)
        if patch is not None and "*** Begin Patch" in patch:
            _apply_patch(self, patch)
            return
        path = _first(args, _PATH)
        if not path or not path.strip():
            return
        edits = args.get("edits")
        if not isinstance(edits, list):
            edits = [args]
        pairs = [(_first(e, _OLD), _first(e, _NEW), any(str(e.get(k)).lower() == "true" for k in _ALL))
                 for e in edits if isinstance(e, dict)]
        pairs = [p for p in pairs if p[0] is not None and p[1] is not None]
        command, content = args.get("command"), _first(args, _CONTENT)
        if pairs:
            if pairs[0][0] == "" and not self.known(path):      # an edit of nothing makes the file
                self.touch(path).write(pairs[0][1])
            elif self.known(path):
                f = self.touch(path)
                for old, new, every in pairs:
                    f.edit(old, new, every)
        elif "insert_line" in args:
            text = _first(args, _NEW + ("insert_text",))
            if text is not None and self.known(path):
                try:
                    self.touch(path).insert(int(args["insert_line"]), text)
                except (TypeError, ValueError):
                    self.drop(path)
        elif content is not None:
            self.touch(path).write(content)
        elif result is not None and (command == "view" or (command is None and _READ_NAME.search(name))):
            self.read(path, args, result)

    def read(self, path: str, args: dict, result: str) -> None:
        text = _NOTE.sub("\n", result)
        start = _whole(args.get("offset", args.get("start_line")), 1)
        runs = numbered_regions(text, start)
        if runs:
            f = self.touch(path)
            for first, lines in runs:
                f.show(first, lines)
        elif text.strip():
            part = any(args.get(k) is not None for k in ("offset", "limit", "start_line", "end_line", "view_range"))
            if part:
                self.touch(path).show(start, _lines(text.rstrip("\n")))
            else:
                self.touch(path).write(text)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _folder(messages: list[dict]) -> str:
    """The working directory the client's own text names before the first reply, or ""."""
    for m in itertools.takewhile(lambda m: m.get("role") != "assistant", messages):
        found = _CWD.search(_text(m.get("content")))
        if found:
            return found[1].replace("\\", "/").rstrip("/. \t\r")
    return ""


def replay(messages: list[dict]) -> Files:
    """The files as they are after the last message.  `messages` are the template's: a turn's calls, then their results in the
    order of the calls (frontend._order_chat_tool_results)."""
    files = Files(_folder(messages))
    for i, m in enumerate(messages):
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not calls:
            continue
        results = []
        for r in messages[i + 1:]:
            if r.get("role") != "tool":
                break
            results.append(_text(r.get("content")))
        paired = len(results) == len(calls)         # else which result is whose is not known: the calls alone
        for j, call in enumerate(calls):
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, dict):
                files.call(str(fn.get("name") or ""), args, results[j] if paired else None)
    return files


class DraftFiles:
    """A conversation -> the ids of the engine's draft_file= key.  Keeps the ids of the texts it saw last: a turn encodes only
    the files that changed."""

    KEEP = 64                       # texts,
    KEEP_IDS = 8 * MAX_TOKENS       # and their ids together: 1 MB

    def __init__(self, encode, as_is: bool = True):
        """`encode`: text -> ids.  `as_is`: the model writes a call's text as it is; False: inside a JSON string."""
        self.encode, self.as_is = encode, as_is
        self.lock = threading.Lock()
        self.seen: OrderedDict[bytes, array] = OrderedDict()    # by the text's digest: the text itself is not kept
        self.held = 0               # ids in `seen`

    def _ids(self, text: str) -> array:
        """The text's first MAX_TOKENS ids: no key takes more."""
        text = text[:MAX_CHARS]
        name = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
        with self.lock:
            got = self.seen.get(name)
            if got is not None:
                self.seen.move_to_end(name)
                return got
        got = array("i", itertools.islice(self.encode(text if self.as_is else json.dumps(text, ensure_ascii=False)[1:-1]), MAX_TOKENS))
        with self.lock:
            self.held += len(got) - len(self.seen.pop(name, ()))    # (another request may have encoded it meanwhile)
            self.seen[name] = got
            while len(self.seen) > self.KEEP or self.held > self.KEEP_IDS:
                self.held -= len(self.seen.popitem(last=False)[1])
        return got

    def key(self, messages: list[dict]) -> str:
        """The key's value: ids, with -1 between two texts, the file touched last at the end (the lookup prefers the later of
        two equal places).  "" when the conversation has shown no file."""
        parts, room = [], MAX_TOKENS
        for f in reversed(replay(messages).by_path.values()):
            for text in reversed(f.texts()):
                if room > 0 and text.strip():
                    ids = self._ids(text)[:room]
                    room -= len(ids) + 1
                    parts.append(",".join(map(str, ids)))
        return ",-1,".join(reversed(parts))
