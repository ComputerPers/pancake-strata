"""STRATA_CLASS_POLICY=1|2 (off by default; idea and first form from TwoAnts/Strata ab6e6edfe8, MIT).

Some clients send one-shot prompts (a daily report, a batch of questions) next to long conversations.  The engine parks each of
them when the next request comes, and a prompt that never returns then costs a copy to RAM and a place in the cache that a
conversation which does return could have had.

With the switch, finished requests are grouped into families by the start of their prompt (the first 64 token ids, tokens that
are only digits, spaces and punctuation left out, so a date in the system prompt does not make a new family).  For each family
the table keeps how much of the prompt the engine already had (a moving average).  Every request goes to the engine with its
family's class: 0 = seen five times or more and almost never reused, 1 = unknown or in between, 2 = reused.  At 1 the engine
does not park a conversation of class 0; at 2 it also gives up the lowest class first when the cache is full.  A family is never
class 0 before its fifth request, and only what is parked changes: a conversation that was not parked is read again.

STRATA_CLASS_PROFILE_MAX=<n> is the number of families kept (128).  STRATA_CLASS_PROFILE_PATH=<file> keeps the table over a
restart; the file holds the families' first token ids, so it says how the prompts begin.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

ALPHA = 0.2                  # weight of the newest request in the moving average
HEAD = 64                    # token ids at the prompt's start that name a family
MIN_COMMON = 24              # two starts are one family when at least this many tokens agree ...
MIN_SHARE = 0.85             # ... and at least this share of the shorter one
FAMILIES = 128               # STRATA_CLASS_PROFILE_MAX
DEAD_N, DEAD_REUSE = 5, 0.05  # class 0: at least this many requests, at most this much reuse
WARM_REUSE = 0.5             # class 2: at least this much reuse
FIRST_SAVE_S, SAVE_EVERY_S = 3600.0, 86400.0
MAX_IDLE_S = 14 * 86400.0    # a saved family unused for longer does not come back

_NOISE = re.compile(r"[\d\s.,/:_+-]+")

LEVEL = 0                    # set once at start-up by configure()
PROFILE: "ClassProfile | None" = None


def configure(env, decode, say=print) -> int:
    global LEVEL, PROFILE
    value = (env.get("STRATA_CLASS_POLICY") or "").strip()
    LEVEL = int(value) if value in ("1", "2") else 0
    PROFILE = None
    if LEVEL:
        try:
            families = int(env.get("STRATA_CLASS_PROFILE_MAX") or FAMILIES)
        except ValueError:
            families = FAMILIES
        PROFILE = ClassProfile(decode, families, (env.get("STRATA_CLASS_PROFILE_PATH") or "").strip())
        say(f"[strata] STRATA_CLASS_POLICY={LEVEL}: on: requests carry the class of their prompt family; the engine does not park "
            f"families that never return{', and gives up the lowest class first' if LEVEL == 2 else ''}")
    return LEVEL


def key(info, prompt) -> str:
    """The class key of a GEN line; "" when the switch is off or the engine did not say that it reads one."""
    if PROFILE is None or str((info or {}).get("conversation_class", "0")) != "1":
        return ""
    return f" cls={PROFILE.classify(prompt)}"


def record(ids, reused) -> None:
    """One finished request: its prompt and how many of its tokens the engine already had."""
    if PROFILE is not None:
        PROFILE.record(ids, reused)


class _Family:
    __slots__ = ("start", "n", "reuse", "seen")

    def __init__(self, start, n, reuse, seen):
        self.start, self.n, self.reuse, self.seen = start, n, reuse, seen

    def worth(self, now):
        return self.reuse + 0.0375 * self.n ** 0.5 - min(0.4, (now - self.seen) / 86400.0 * 0.4)


class ClassProfile:
    def __init__(self, decode, families: int = FAMILIES, path: str = ""):
        self.decode, self.cap, self.path = decode, max(8, int(families)), path
        self.lock = threading.Lock()
        self.families: list[_Family] = []
        self.next_save = time.time() + FIRST_SAVE_S
        if path:
            self._load()

    def start_of(self, ids) -> list[int]:
        """The first HEAD ids, 0 in place of a token that is only digits, spaces or punctuation (0 agrees with any token)."""
        out = []
        for t in ids[:HEAD]:
            try:
                out.append(0 if _NOISE.fullmatch(self.decode([int(t)]) or "") else int(t))
            except Exception:  # noqa: BLE001 - a token the tokenizer cannot show stands for itself
                out.append(int(t))
        return out

    def _find(self, start) -> _Family | None:
        best, best_n = None, 0
        for f in self.families:
            shorter = min(len(start), len(f.start))
            n = 0
            while n < shorter and (start[n] == f.start[n] or start[n] == 0 or f.start[n] == 0):
                n += 1
            if n >= MIN_COMMON and n >= MIN_SHARE * shorter and n > best_n:
                best, best_n = f, n
        return best

    def record(self, ids, reused) -> None:
        if not ids:
            return
        start, share = self.start_of(ids), min(1.0, max(0.0, float(reused or 0) / len(ids)))
        with self.lock:
            now = time.time()
            f = self._find(start)
            if f is None:
                if len(self.families) >= self.cap:
                    self.families.remove(min(self.families, key=lambda x: x.worth(now)))
                self.families.append(_Family(start, 1, share, now))
            else:
                f.n, f.reuse, f.seen = f.n + 1, f.reuse + ALPHA * (share - f.reuse), now
            if self.path and now >= self.next_save:
                self._save(now)

    def classify(self, ids) -> int:
        if not ids:
            return 1
        start = self.start_of(ids)
        with self.lock:
            f = self._find(start)
            if f is None:
                return 1
            if f.n >= DEAD_N and f.reuse < DEAD_REUSE:
                return 0
            return 2 if f.reuse >= WARM_REUSE else 1

    def save(self) -> None:
        with self.lock:
            self._save(time.time())

    def _save(self, now) -> None:
        self.next_save = now + SAVE_EVERY_S
        rows = [{"start": f.start, "n": f.n, "reuse": round(f.reuse, 4), "seen": f.seen} for f in self.families]
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"v": 1, "families": rows}, fh)
            os.replace(tmp, self.path)
        except OSError:
            pass                 # the table is an optimisation: a request never fails for it

    def _load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                rows = json.load(fh)["families"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        now, found = time.time(), []
        for r in rows if isinstance(rows, list) else []:
            try:
                f = _Family([int(t) for t in r["start"]], max(1, int(r["n"])), float(r["reuse"]), float(r["seen"]))
            except (KeyError, TypeError, ValueError):
                continue
            if f.start and now - f.seen <= MAX_IDLE_S:
                found.append(f)
        found.sort(key=lambda f: -f.worth(now))
        self.families = found[:self.cap]
