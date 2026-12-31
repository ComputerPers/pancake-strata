"""STRATA_STARTUP_WARM (off by default): throw-away prompts through the engine before the server takes requests.

The first long prompt and the first edit after an engine start can be slower than later ones: kernel catalogs, first-touch pages,
graph capture and the expert cache's adaptation are paid by whoever comes first.  With the switch on, the server sends:

  1. a short prompt (64 tokens) with 8 new tokens;
  2. one prompt of STRATA_STARTUP_WARM_TOKENS tokens (default 4096) with 2 new tokens;
  3. (STRATA_STARTUP_WARM=2) an edit-like prompt of about 1,500 tokens with 64 new tokens, sent twice.

The replies are dropped and nothing is stored by the server.  The start takes that much longer.  A failure never stops the start:
it is one log line.  Unset, empty or 0: this module does nothing.
"""
from __future__ import annotations

import os
import threading
import time

DEFAULT_TOKENS = 4096
MAX_TOKENS = 65280          # the engine's largest prompt chunk (engine/src/program/generate.cpp kMaxChunk)
CONTEXT_MARGIN = 16         # tokens of the context left free beside a warm prompt and its reply
SHORT_TOKENS = 64

_FILLER = ("The quick brown fox jumps over the lazy dog while the engine reads a throw-away text that no user will ever send. "
           "Numbers: 3 1 4 1 5 9 2 6 5 3 5 8 9 7 9 3 2 3 8 4 6 2 6 4 3 3 8 3 2 7 9 5. ")


def warm_requested(environ=None) -> bool:
    e = os.environ if environ is None else environ
    v = (e.get("STRATA_STARTUP_WARM") or "").strip()
    return bool(v) and v.lower() not in ("0", "no", "off", "false", "n", "f", "none")


_CODE = (
    "def load_items(path, limit=100):\n"
    "    \"\"\"Read a JSON lines file and return the first `limit` records that have an id.\"\"\"\n"
    "    out = []\n"
    "    with open(path, encoding=\"utf-8\") as f:\n"
    "        for line in f:\n"
    "            rec = json.loads(line)\n"
    "            if \"id\" in rec:\n"
    "                out.append(rec)\n"
    "            if len(out) >= limit:\n"
    "                break\n"
    "    return out\n\n\n"
    "class Counter:\n"
    "    def __init__(self):\n"
    "        self.counts = {}\n\n"
    "    def add(self, key, n=1):\n"
    "        self.counts[key] = self.counts.get(key, 0) + n\n"
    "        return self.counts[key]\n\n"
    "    def top(self, k=3):\n"
    "        return sorted(self.counts.items(), key=lambda kv: -kv[1])[:k]\n\n\n"
)
_EDIT_ASK = "Rename load_items to read_records everywhere, add a type hint to Counter.add, and show only the changed lines. "
EDIT_TOKENS = 1500
EDIT_NEW = 64


def warm_level(environ=None) -> int:
    """1 (any true value) or 2 (the value 2 or higher: adds the edit-like prompts)."""
    e = os.environ if environ is None else environ
    v = (e.get("STRATA_STARTUP_WARM") or "").strip()
    return 2 if v.isdigit() and int(v) >= 2 else 1


def make_edit_ids(tok, n: int = EDIT_TOKENS) -> list[int]:
    """About `n` tokens of source code followed by an edit instruction (the routing of an agent's edit turn)."""
    ids: list[int] = []
    reps = 1
    while len(ids) < n and reps < 1000:
        ids = list(tok.encode(_CODE * reps + _EDIT_ASK))
        if not ids:
            break
        reps = max(reps + 1, int(reps * n / max(1, len(ids)) * 1.02) + 1)
    return ids[-n:] if len(ids) > n else ids


def warm_tokens(environ=None) -> int:
    e = os.environ if environ is None else environ
    try:
        n = int((e.get("STRATA_STARTUP_WARM_TOKENS") or "").strip() or DEFAULT_TOKENS)
    except ValueError:
        n = DEFAULT_TOKENS
    return max(SHORT_TOKENS, min(n, MAX_TOKENS))


def make_ids(tok, n: int, salt: int = 0) -> list[int]:
    """`n` token ids of a fixed filler text (cut to n), a different text per `salt` so that the two requests share no prefix."""
    text = f"[{salt}] " + _FILLER
    ids: list[int] = []
    reps = 1
    while len(ids) < n and reps < 100000:
        ids = list(tok.encode(text * reps))
        if not ids:
            break
        reps = max(reps + 1, int(reps * n / max(1, len(ids)) * 1.02) + 1)
    return ids[:n]


def fit(n: int, new: int, context: int) -> int:
    """`n` prompt tokens cut so that they and `new` reply tokens fit a context of `context` tokens (0: unknown)."""
    return n if context <= 0 else max(8, min(n, context - new - CONTEXT_MARGIN))


def run_warm(engine, tok, tokens: int, say=print, clock=time.monotonic, level: int = 1) -> dict:
    """Runs the two throw-away requests; returns {"short_s", "long_s", "long_tokens", "ok"}.  Never raises."""
    out = {"ok": False, "short_s": None, "long_s": None, "long_tokens": 0, "edit_s": []}
    try:
        plan = [("short", SHORT_TOKENS, 8, 1), ("long", tokens, 2, 2)]
        if level >= 2:
            plan += [("edit", EDIT_TOKENS, EDIT_NEW, 0), ("edit", EDIT_TOKENS, EDIT_NEW, 0)]
        context = int(getattr(engine, "max_context", 0) or 0)
        for name, n, new, salt in plan:
            n = fit(n, new, context)
            ids = make_edit_ids(tok, n) if name == "edit" else make_ids(tok, n, salt)
            if len(ids) < min(n, 8):
                raise RuntimeError("the tokenizer gave no ids for the warm text")
            t0 = clock()
            got = 0
            for t in engine.generate(ids, new, {"temperature": 0.0}, threading.Event()):
                if t is not None:
                    got += 1
            if name == "edit":
                out["edit_s"].append(round(clock() - t0, 2))
            else:
                out[name + "_s"] = round(clock() - t0, 2)
            if name == "long":
                out["long_tokens"] = len(ids)
        out["ok"] = True
    except Exception as e:   # noqa: BLE001 - a warm-up must never stop a start
        say(f"[strata] STRATA_STARTUP_WARM: stopped early ({type(e).__name__}: {e}); the server starts anyway")
    return out


def maybe_warm(engine, tok, lazy: bool = False, environ=None, say=print, skip: str = "") -> dict | None:
    """Called once before the server listens.  None when it is off or skipped (`skip`: why this server cannot warm)."""
    if not warm_requested(environ):
        return None
    e = os.environ if environ is None else environ
    on = f"[strata] STRATA_STARTUP_WARM={e.get('STRATA_STARTUP_WARM', '').strip()}"
    if not skip and (lazy or not hasattr(engine, "generate")):
        skip = "the engine starts on its first request"
    if skip:
        say(f"{on}: skipped ({skip})")
        return None
    n = fit(warm_tokens(environ), 2, int(getattr(engine, "max_context", 0) or 0))
    lvl = warm_level(environ)
    say(f"{on}: on, level {lvl}: reading a {SHORT_TOKENS}-token and a {n}-token throw-away prompt before ready (replies dropped)")
    t0 = time.monotonic()
    res = run_warm(engine, tok, n, say=say, level=lvl)
    say(f"[strata] STRATA_STARTUP_WARM: {'done' if res['ok'] else 'incomplete'} in {time.monotonic() - t0:.1f} s "
        f"(short {res['short_s']} s, long {res['long_tokens']} tokens {res['long_s']} s"
        f"{', edit-like ' + str(res['edit_s']) + ' s' if res['edit_s'] else ''})")
    return res
