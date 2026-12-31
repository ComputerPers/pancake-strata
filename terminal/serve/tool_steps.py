"""STRATA_TOOL_STEP_SPLIT=1 (off by default; idea and first form from DevDock-AI/Speedy).

Some clients keep one assistant message per user turn and send every tool call of the turn in it, followed by all the results.
The model wrote them step by step (calls, results, calls, results).  The merged form moves each new call in front of the earlier
results, so every request of the turn differs from the last one right after the user's message and the conversation is read again
from there.

With the switch, each response marks its tool call ids ("call_<16 hex>_<n>"), and a merged message of Chat Completions whose ids
show several responses is put back into those steps: one assistant message per response, each followed by its results.  No text
is left out: the message's own text stays with the first step while the turn is running and becomes the closing assistant message
once the conversation went on; its reasoning goes with the last step.  Anything unexpected (an id of another form, a response's
calls not adjacent, a repeated id, a call without exactly one result) leaves the message as it was sent.
"""
from __future__ import annotations

import re
import uuid

ON = False                      # set once at start-up by configure()

_STEP_ID = re.compile(r"call_([0-9a-f]{16})_\d+\Z")


def configure(env, say=print) -> bool:
    global ON
    value = (env.get("STRATA_TOOL_STEP_SPLIT") or "").strip()
    ON = value == "1"
    if ON:
        say(f"[strata] STRATA_TOOL_STEP_SPLIT={value}: on: tool turns a client merged into one message are split back into their steps")
    return ON


class Step:
    """The tool call ids of one response."""

    def __init__(self):
        self.mark = uuid.uuid4().hex[:16]
        self.issued: set[str] = set()

    def stamp(self, events):
        """Give each call these events announce or deliver an id of this response.  The call object is changed, so a streamed
        call's last event carries the id its first one had."""
        for ev in events:
            if ev.kind in ("tool_start", "tool_call") and ev.call is not None and ev.call.id not in self.issued:
                ev.call.id = f"call_{self.mark}_{len(self.issued)}"
                self.issued.add(ev.call.id)
        return events


def new_step() -> Step | None:
    return Step() if ON else None


def _steps_of(calls: list[dict]) -> list[list[dict]] | None:
    """The calls grouped by the response that issued them, or None when the ids do not say so clearly."""
    steps, marks, ids = [], [], set()
    for c in calls:
        cid = c.get("id") if isinstance(c, dict) else None
        found = _STEP_ID.match(cid) if isinstance(cid, str) else None
        if found is None or cid in ids:
            return None
        ids.add(cid)
        if marks and marks[-1] == found.group(1):
            steps[-1].append(c)
        elif found.group(1) in marks:
            return None
        else:
            marks.append(found.group(1))
            steps.append([c])
    return steps if len(steps) > 1 else None


def split(messages: list[dict]) -> list[dict]:
    """Chat Completions messages with merged tool turns put back into steps.  Off: `messages` itself."""
    if not ON:
        return messages
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        i += 1
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        steps = _steps_of(calls) if isinstance(calls, list) else None
        if steps is None:
            out.append(m)
            continue
        j = i
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        owner = {c["id"]: n for n, cs in enumerate(steps) for c in cs}
        answered = [r.get("tool_call_id") for r in messages[i:j]]
        if not all(isinstance(cid, str) for cid in answered) or sorted(answered) != sorted(owner):
            out.append(m)
            continue
        went_on = j < len(messages)
        for n, cs in enumerate(steps):
            step = {**m, "tool_calls": cs, "content": m.get("content") if n == 0 and not went_on else None}
            if n != len(steps) - 1:
                step.pop("reasoning_content", None)
            out.append(step)
            out.extend(r for r in messages[i:j] if owner[r["tool_call_id"]] == n)
        if went_on and m.get("content"):
            out.append({"role": "assistant", "content": m["content"]})
        i = j
    return out
