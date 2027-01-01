"""STRATA_CONV_ROUTE=shadow|on (off by default): the engine's prompt cache follows the shape of the requests.

Port of serve/conv_router.py of Strata PR #5516 by rwkeyes (e929c26411), MIT.

A request with more than one user turn, with tools, or with a first turn seen before keeps the prompt cache on;
STRATA_CONV_ROUTE_BATCH_AFTER (default 4) single-turn, never seen prompts in a row turn it off (`prompt_cache=0`); one
conversational request turns it on again.  "shadow" only logs what "on" would do.  "on" changes the engine with the TUNE line,
so it needs STRATA_TUNE=1 (serve/tune.py).  STRATA_CONV_ROUTE_CACHE_ON: the prompt_cache value restored (default: the engine's
start value).  The answers do not change: the setting only decides what is kept for the next request.  A wrong "off" costs a
whole prompt read on the next repeat.
"""
from __future__ import annotations

import hashlib
import threading

CHAT = "chat"                               # the prompt cache is on
BATCH = "batch"                             # the prompt cache is off

ROUTE = None                                # set once at start-up by configure(): the Router when shadow or on
ROUTE_MODE = "off"


def _count(env, name: str) -> int | None:
    try:
        n = int((env.get(name) or "").strip())
    except ValueError:
        return None
    return n if n >= 1 else None


def configure(env, tune_on: bool, say=print) -> None:
    global ROUTE, ROUTE_MODE
    mode = (env.get("STRATA_CONV_ROUTE") or "").strip().lower()
    ROUTE, ROUTE_MODE = None, "off"                             # a typo must not turn it on
    if mode not in ("shadow", "on"):
        return
    if mode == "on" and not tune_on:
        say(f"[strata] STRATA_CONV_ROUTE={mode}: no effect: the engine takes the change only with STRATA_TUNE=1")
        return
    ROUTE_MODE = mode
    ROUTE = Router(cache_on=_count(env, "STRATA_CONV_ROUTE_CACHE_ON") or "start",
                   batch_after=_count(env, "STRATA_CONV_ROUTE_BATCH_AFTER") or 4)
    what = "turns the prompt cache off and on" if mode == "on" else "logs when it would turn the prompt cache off or on"
    say(f"[strata] STRATA_CONV_ROUTE={mode}: on: {what} by the shape of the requests "
        f"(off after {ROUTE.batch_after} single-shot prompts in a row)")


class Router:
    """Which way the prompt cache should be: `batch_after` single-shot requests in a row switch it off, one other one on."""

    def __init__(self, cache_on="start", batch_after: int = 4, repeat_window: int = 64):
        self.cache_on, self.batch_after, self.repeat_window = cache_on, batch_after, repeat_window
        self.mode, self.consecutive_single = CHAT, 0
        self.seen: dict[str, int] = {}
        self.engine_run = None               # the engine process the last change went to (Service.conv_route)
        self.lock = threading.Lock()

    @staticmethod
    def prefix_key(messages, chars: int = 1024) -> str:
        """The first user turn, trimmed and hashed: a client appends, so the first turn is what stays the same."""
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                text = m.get("content")
                if isinstance(text, list):
                    text = " ".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
                if not isinstance(text, str):
                    return ""
                return hashlib.blake2b(" ".join(text.split())[:chars].encode("utf-8", "replace"), digest_size=8).hexdigest()
        return ""

    def reset(self) -> None:
        """The engine has its start value again."""
        self.mode, self.consecutive_single = CHAT, 0

    def decide(self, messages, tools=None) -> tuple[str | None, str]:
        """(the mode to change to, or None to leave it; why).  A request with no message list counts as a conversation."""
        messages = messages if isinstance(messages, list) else None
        key = self.prefix_key(messages) if messages else ""
        repeat = bool(key) and key in self.seen
        if key:
            self.seen[key] = 1
            if len(self.seen) > self.repeat_window:
                del self.seen[next(iter(self.seen))]
        turns = sum(1 for m in messages or [] if isinstance(m, dict) and m.get("role") == "user")
        if messages is None or turns > 1 or tools or repeat:
            self.consecutive_single = 0
            why = ("not a chat request" if messages is None else "a repeated first turn" if repeat else
                   "tools" if tools else f"{turns} user turns")
            return self._to(CHAT), why
        self.consecutive_single += 1
        if self.consecutive_single >= self.batch_after:
            return self._to(BATCH), f"{self.consecutive_single} single-shot requests in a row"
        return None, f"single-shot {self.consecutive_single}/{self.batch_after}"

    def _to(self, mode: str) -> str | None:
        if mode == self.mode:
            return None
        self.mode = mode
        return mode

    def revert(self) -> None:
        """The change did not reach the engine: the mode goes back and a later request tries again."""
        self.mode = CHAT if self.mode == BATCH else BATCH
        self.consecutive_single = 0

    def value(self, mode: str):
        return self.cache_on if mode == CHAT else 0
