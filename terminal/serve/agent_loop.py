"""Helpers for coding agents (opencode, Claude Code), all off by default.  They work on the conversation the client resends,
with the model's tool calls and the results: a statement about what the conversation shows, never about the disk.

    STRATA_TEST_BEFORE_DONE=1          LOSSY.  When the model would end its turn after it changed code and ran no build, test
                                       or program since, it is told once to check (FINISH_NOTE) and the same answer goes on.
                                       Works through the loop guard (STRATA_LOOP_GUARD=1); doc files alone do not count.
    STRATA_EXTERNALIZE_TOKENS=N        LOSSY.  A tool result of more than N tokens (4 characters each, an estimate) is stored in a
                                       file; the prompt gets its start, its end and the path.  The same result always gives the
                                       same text, so the cached start of the conversation stays valid.  _DIR (default: a folder in
                                       the system's temp folder), _HEAD_TOKENS and _TAIL_TOKENS (400 each), _SKIP (tools left
                                       alone, default "read,read_file").  The files are never deleted by the server and hold
                                       whatever the tools printed.  The agent must be allowed to read that folder.
    STRATA_EDIT_OLDSTRING_CHECK=log    An edit whose old text is in nothing the model has read of that file is counted and said in
                                       the server window; "note" (LOSSY) also tells the model when that edit failed.
    STRATA_AGENT_COUNTERS=1            The counters of a request (edits without a check, edits of files never read, ...) as one
                                       line in the server window.  Numbers only.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from typing import NamedTuple

from serve import loop_behaviour as LB, loop_guard as LG

OLDSTRING_MODES = ("off", "log", "note")
CHARS_PER_TOKEN = 4                      # the estimate behind every "tokens" setting here (no tokenizer call)
DOC_SUFFIXES = (".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".csv", ".tsv", ".log")
READ_FILE_TOOLS = ("read", "read_file", "view", "view_file")
PATH_KEYS = ("filePath", "file_path", "path", "file", "filename", "target_file")
OLD_KEYS = ("oldString", "old_string", "old_str", "old_text", "oldText")
NEW_KEYS = ("newString", "new_string", "new_str", "new_text", "newText")
CONTENT_KEYS = ("content", "file_text", "text")
# what an edit tool says when the old text was not found (opencode, Claude Code, str_replace_editor) or not unique
FAIL_MARKERS = ("could not find oldstring", "found multiple matches", "string to replace not found",
                "no match found", "did not appear verbatim", "oldstring not found")
EXTERNALIZED = "[Output too long for the prompt."     # the first words of an excerpt (never externalized twice)


class Settings(NamedTuple):
    counters: bool = False               # STRATA_AGENT_COUNTERS
    finish_nudge: bool = False           # STRATA_TEST_BEFORE_DONE
    oldstring: str = "off"               # STRATA_EDIT_OLDSTRING_CHECK: off | log | note
    externalize_tokens: int = 0          # STRATA_EXTERNALIZE_TOKENS: 0 = off
    externalize_dir: str = ""
    head_tokens: int = 400
    tail_tokens: int = 400
    skip_tools: tuple = ("read", "read_file")

    @property
    def active(self) -> bool:
        """Does any step run?  (False: the request path is exactly what it was.)"""
        return bool(self.counters or self.finish_nudge or self.oldstring != "off" or self.externalize_tokens)

    @property
    def needs_counters(self) -> bool:
        return bool(self.counters or self.finish_nudge or self.oldstring != "off")


def _flag(v) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def _count(v, name: str, default: int) -> int:
    if v is None or str(v).strip() == "":
        return default
    s = str(v).strip()
    if not s.isdigit():
        raise ValueError(f"{name} must be a whole number >= 0, not {v!r}")
    return int(s)


def settings(env=None) -> Settings:
    """The switches from the environment.  ValueError on a value it cannot read (the server stops at the start)."""
    env = os.environ if env is None else env
    mode = str(env.get("STRATA_EDIT_OLDSTRING_CHECK") or "off").strip().lower()
    mode = {"0": "off", "false": "off", "no": "off", "1": "log", "on": "log", "true": "log"}.get(mode, mode)
    if mode not in OLDSTRING_MODES:
        raise ValueError(f"STRATA_EDIT_OLDSTRING_CHECK must be one of {', '.join(OLDSTRING_MODES)}, not {mode!r}")
    tokens = _count(env.get("STRATA_EXTERNALIZE_TOKENS"), "STRATA_EXTERNALIZE_TOKENS", 0)
    head = _count(env.get("STRATA_EXTERNALIZE_HEAD_TOKENS"), "STRATA_EXTERNALIZE_HEAD_TOKENS", 400)
    tail = _count(env.get("STRATA_EXTERNALIZE_TAIL_TOKENS"), "STRATA_EXTERNALIZE_TAIL_TOKENS", 400)
    if tokens and head + tail >= tokens:
        raise ValueError(f"STRATA_EXTERNALIZE_HEAD_TOKENS + _TAIL_TOKENS ({head}+{tail}) must be below "
                         f"STRATA_EXTERNALIZE_TOKENS ({tokens}): the excerpt would be as long as the result")
    skip = env.get("STRATA_EXTERNALIZE_SKIP")
    skip_tools = tuple(t.strip().lower() for t in skip.split(",") if t.strip()) if skip is not None \
        else ("read", "read_file")
    directory = str(env.get("STRATA_EXTERNALIZE_DIR") or "").strip() or \
        os.path.join(tempfile.gettempdir(), "strata-externalized")
    return Settings(_flag(env.get("STRATA_AGENT_COUNTERS")), _flag(env.get("STRATA_TEST_BEFORE_DONE")), mode, tokens,
                    os.path.abspath(os.path.expanduser(directory)), head, tail, skip_tools)


# ---------------------------------------------------------------------------------------------------- reading calls
def _args(call: dict) -> dict:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    return LB._arguments(fn.get("arguments")) if isinstance(fn, dict) else {}


def _name(call: dict):
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    return fn.get("name") if isinstance(fn, dict) else None


def path_of(args: dict) -> str | None:
    for k in PATH_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return os.path.normpath(v.strip())
    return None


def edit_pairs(args: dict) -> list[tuple[str, str]]:
    """The (old, new) texts of an edit call: its own, or those of a multi-edit's `edits` list.  [] for a write."""
    out = []
    items = args.get("edits") if isinstance(args.get("edits"), list) else [args]
    for it in items:
        if not isinstance(it, dict):
            continue
        old = next((it[k] for k in OLD_KEYS if isinstance(it.get(k), str)), None)
        new = next((it[k] for k in NEW_KEYS if isinstance(it.get(k), str)), "")
        if old is not None:
            out.append((old, new))
    return out


def written_text(args: dict) -> str | None:
    """The whole content a write call puts in a file (None for an edit)."""
    if edit_pairs(args):
        return None
    return next((args[k] for k in CONTENT_KEYS if isinstance(args.get(k), str)), None)


# A read tool numbers its lines: opencode "00001| text" (older) or "1: text" (newer), Claude Code "     1\ttext" or
# "     1→text".  The model's oldString has none of it.
_LINE_NO = re.compile(r"^[ \t]*\d{1,7}(?:\|(?: |$)|: |:$|\t|→)", re.M)
_WRAP = re.compile(r"^[ \t]*</?(?:file|path|type|content|system-reminder)>[^\n]*\n?", re.M)


def known_text(read_result: str) -> str:
    """A read result as the file's text: line numbers and the tool's wrapper lines taken off."""
    return _LINE_NO.sub("", _WRAP.sub("", read_result))


def _loose(s: str) -> str:
    return " ".join(s.split())


def edit_old_state(old: str, known: list[str]) -> str:
    """"exact": `old` is a substring of one of the file's known texts; "loose": only after white space is collapsed (an
    edit tool with fuzzy matching still finds it); "miss": in none of them; "unknown": no text of that file known."""
    if not known:
        return "unknown"
    if any(old in t for t in known):
        return "exact"
    lo = _loose(old)
    if lo and any(lo in _loose(t) for t in known):
        return "loose"
    return "miss"


def _failed(result: str) -> bool:
    low = result[:600].lower()
    return any(m in low for m in FAIL_MARKERS)


# ---------------------------------------------------------------------------------------------------- counters
def counters(messages: list[dict], tools: dict | None = None) -> dict | None:
    """Exact behaviour counters for one request, from its messages.  The turn is what follows the user's last message
    (a bare "continue" does not start it over, as in loop_guard).  None when the request has no tool call in its turn.

      tool_calls, rounds, edits, checks, reads, other      calls of the turn by kind (loop_behaviour.call_kind)
      edits_since_check, reads_since_edit                  the streaks at the request's end (as loop_behaviour)
      max_edits_since_check, max_reads_since_edit          the longest streaks of the turn
      code_edits_since_check                               edit streak without doc files (.md .txt ...) (STRATA_TEST_BEFORE_DONE)
      files_edited                                         distinct files named by the turn's edit and write calls
      edits_unread                                         edit calls (with an oldString) on a file no read result
                                                           in the whole conversation shows and no write created
      edit_old_exact / _loose / _miss / _unknown           the oldString against the file's known texts
      edit_failed                                          edit results that say the text was not found / not unique
      last_round_old_miss, last_round_failed               the same two for the model's last round only
      ends_unchecked                                       1: the request ends with tool results and
                                                           code_edits_since_check > 0 (the model is mid-loop)
    """
    out = dict.fromkeys((
        "tool_calls", "rounds", "edits", "checks", "reads", "other", "edits_since_check", "reads_since_edit",
        "max_edits_since_check", "max_reads_since_edit", "code_edits_since_check", "files_edited", "edits_unread",
        "edit_old_exact", "edit_old_loose", "edit_old_miss", "edit_old_unknown", "edit_failed",
        "last_round_old_miss", "last_round_failed", "ends_unchecked"), 0)
    read_files: set[str] = set()                   # the whole conversation
    known: dict[str, list[str]] = {}
    edited: set[str] = set()
    pending: list[dict] = []
    kinds: dict[str, str] = {}                     # call id -> kind of the pending calls
    ended_with_tool = False
    saw = False
    for m in messages:
        role = m.get("role")
        if role != "tool":
            ended_with_tool = False
        if role == "user" and not LG.go_on(m):
            out.update(dict.fromkeys(out, 0))      # a new turn: the per-turn counts start over (what was read stays)
            edited.clear()
            saw = False
        elif role == "assistant" and m.get("tool_calls"):
            pending = [c for c in m["tool_calls"] if isinstance(c, dict)]
            out["rounds"] += 1
            out["last_round_old_miss"] = out["last_round_failed"] = 0
            saw = True
            for c in pending:
                kind = LB.call_kind(_name(c), _args(c), tools)
                kinds[id(c)] = kind
                out["tool_calls"] += 1
                if kind == LB.EDIT:
                    out["edits"] += 1
                    out["edits_since_check"] += 1
                    out["reads_since_edit"] = 0
                    p = path_of(_args(c))
                    if p:
                        edited.add(p)
                    if not (p and p.lower().endswith(DOC_SUFFIXES)):
                        out["code_edits_since_check"] += 1
                elif kind == LB.CHECK:
                    out["checks"] += 1
                    out["edits_since_check"] = out["code_edits_since_check"] = 0
                elif kind == LB.READ:
                    out["reads"] += 1
                    out["reads_since_edit"] += 1
                else:
                    out["other"] += 1
                out["max_edits_since_check"] = max(out["max_edits_since_check"], out["edits_since_check"])
                out["max_reads_since_edit"] = max(out["max_reads_since_edit"], out["reads_since_edit"])
        elif role == "tool" and pending:
            ended_with_tool = True
            cid = m.get("_call_id")
            i = next((j for j, c in enumerate(pending) if cid is not None and c.get("_call_id") == cid), 0)
            call = pending.pop(i)
            result = LG._text(m.get("content"))
            name = str(_name(call) or "").strip().lower()
            args = _args(call)
            kind = kinds.pop(id(call), LB.OTHER)
            p = path_of(args)
            if kind == LB.READ and name in READ_FILE_TOOLS and p:
                read_files.add(p)
                known.setdefault(p, []).append(known_text(result))
            elif kind == LB.EDIT and p:
                pairs = edit_pairs(args)
                failed = _failed(result)
                if pairs:
                    if p not in read_files and p not in known:
                        out["edits_unread"] += 1
                    if failed:
                        out["edit_failed"] += 1
                        out["last_round_failed"] += 1
                    for old, new in pairs:
                        state = edit_old_state(old, known.get(p, []))
                        out["edit_old_" + state] += 1
                        if state == "miss":
                            out["last_round_old_miss"] += 1
                    if not failed and p in known:      # (a file never read stays "unknown": its other text is not ours)
                        for old, new in pairs:
                            known[p].append(new)
                else:
                    whole = written_text(args)
                    if whole is not None and not failed:
                        known[p] = [whole]         # (the write replaced the file: what was read before is gone)
    out["files_edited"] = len(edited)
    if not saw:
        return None
    out["ends_unchecked"] = int(ended_with_tool and out["code_edits_since_check"] > 0)
    return out


# ---------------------------------------------------------------------------------------------------- notes
FINISH_NOTE = ("[The server, not the user: you changed code in this turn and have not run a build, a test or the "
               "program since. Before you finish, run the check that fits (the tests for what you changed, or the "
               "build) and read what it prints; if none applies, say in one sentence why.]")
FINISH_STEER = "I changed code and have not checked it yet. The check that fits is"


def oldstring_note(c: dict) -> str:
    """"note" mode: after the failed edit result of the model's last round."""
    return ("[The server, not the user: the oldString of your last edit is not in any text of that file that you "
            "have read. Read the lines you want to change again and copy oldString from the output exactly, "
            "without line numbers.]")


def wants_oldstring_note(c: dict | None, mode: str) -> bool:
    return bool(c) and mode == "note" and c["last_round_old_miss"] > 0 and c["last_round_failed"] > 0


# ---------------------------------------------------------------------------------------------------- externalize
class External(NamedTuple):
    messages: list
    count: int                           # results replaced in this request
    new_files: int                       # files written by this request (the others already existed)
    chars_saved: int


def est_tokens(text: str) -> int:
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def excerpt(text: str, path: str, head_tokens: int, tail_tokens: int) -> str:
    """The head and the tail of `text` (cut at line ends where one is near) around a line that says where the whole
    is.  Deterministic: the same text always gives the same string."""
    h, t = head_tokens * CHARS_PER_TOKEN, tail_tokens * CHARS_PER_TOKEN
    head, tail = text[:h], text[len(text) - t:] if t else ""
    cut = head.rfind("\n")
    if cut >= h // 2:
        head = head[:cut + 1]
    cut = tail.find("\n")
    if 0 <= cut < len(tail) - t // 2:
        tail = tail[cut + 1:]
    omitted = len(text) - len(head) - len(tail)
    mark = (f"{EXTERNALIZED} {omitted:,} of {len(text):,} characters (~{est_tokens(text):,} tokens) are left out "
            f"here. The whole output is saved in the file {path} - read it in ranges (offset and limit) or search "
            "it with grep instead of running the command again.]")
    return head + ("" if head.endswith("\n") or not head else "\n") + mark + "\n" + tail


def externalize(messages: list[dict], cfg: Settings) -> External:
    """LOSSY: every tool result of more than cfg.externalize_tokens (estimated: 4 characters a token) is
    written to cfg.externalize_dir/<sha256 prefix>-<tool>.txt and replaced, in the prompt only, by excerpt().  The
    client's own conversation is not touched, and as the excerpt and the path depend on the result alone, every later
    request of the conversation carries the same bytes: the cached prefix stays valid.  Results of the tools in
    cfg.skip_tools (a file read), results with pictures and excerpts already made are left as they are.  A file
    that cannot be written leaves its result as it is."""
    limit = cfg.externalize_tokens
    if not limit or not messages:
        return External(messages, 0, 0, 0)
    out, count, new_files, saved = list(messages), 0, 0, 0
    names: dict[str, str] = {}                       # call id -> tool name
    pending: list[dict] = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            pending = [c for c in m["tool_calls"] if isinstance(c, dict)]
            for c in pending:
                if c.get("_call_id") is not None:
                    names[c["_call_id"]] = str(_name(c) or "")
        elif m.get("role") == "tool":
            cid = m.get("_call_id")
            tool = names.get(cid) if cid is not None else None
            if tool is None and pending:
                tool = str(_name(pending[0]) or "")
            if pending:
                pending = [c for c in pending if c.get("_call_id") != cid] if cid is not None else pending[1:]
            content = m.get("content")
            if not isinstance(content, str) or est_tokens(content) <= limit or content.startswith(EXTERNALIZED):
                continue
            if (tool or "").strip().lower() in cfg.skip_tools:
                continue
            digest = hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()[:20]
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", tool or "tool")[:40]
            path = os.path.join(cfg.externalize_dir, f"{digest}-{safe}.txt")
            try:
                if not (os.path.isfile(path) and os.path.getsize(path) == len(content.encode("utf-8", "replace"))):
                    os.makedirs(cfg.externalize_dir, mode=0o700, exist_ok=True)
                    tmp = f"{path}.{os.getpid()}.tmp"
                    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600), "wb") as f:   # for this user only
                        f.write(content.encode("utf-8", "replace"))
                    os.replace(tmp, path)
                    new_files += 1
            except OSError:
                continue
            short = excerpt(content, path, cfg.head_tokens, cfg.tail_tokens)
            if len(short) >= len(content):
                continue
            nm = dict(m)
            nm["content"] = short
            out[i] = nm
            count += 1
            saved += len(content) - len(short)
    return External(out, count, new_files, saved)


def start_line(cfg: Settings, guard_on: bool) -> str:
    """What is on, for the server window ("" when nothing is)."""
    what = []
    if cfg.counters:
        what.append("STRATA_AGENT_COUNTERS=1: each request's tool-call counters as a line here")
    if cfg.finish_nudge:
        what.append("STRATA_TEST_BEFORE_DONE=1: LOSSY, an answer that would end after unchecked code edits is told once to check"
                    + ("" if guard_on else " (only requests with the loop guard: STRATA_LOOP_GUARD=1)"))
    if cfg.oldstring != "off":
        what.append(f"STRATA_EDIT_OLDSTRING_CHECK={cfg.oldstring}: edits whose old text was never read are "
                    + ("counted, and the model is told when one failed (LOSSY)" if cfg.oldstring == "note" else "counted"))
    if cfg.externalize_tokens:
        what.append(f"STRATA_EXTERNALIZE_TOKENS={cfg.externalize_tokens}: LOSSY, longer tool results go to {cfg.externalize_dir}, "
                    f"the prompt keeps {cfg.head_tokens} + {cfg.tail_tokens} tokens of them")
    return "\n".join("[strata] " + w for w in what)
