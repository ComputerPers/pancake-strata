"""STRATA_TOOL_SNIP=N (off by default; LOSSY: the model reads less than the client sent).

A tool result longer than N characters keeps its first and last lines and every line that looks like a diagnosis (error,
exception, traceback, failure, assertion, warning, a file:line reference); each run of left-out lines becomes one marker line
that says how many there were.  The idea follows the paper "ContextSniper" (filtering tool output before it enters the
context); its learned selector is not used, this is a fixed rule.

The same result gives the same text in every later request, so the cached start of the conversation stays the same.  Only
text is filtered; pictures in a result are kept.  A result of the web app's own MCP calls is read whole in the turn that
made it and filtered from the next request on.

STRATA_TOOL_SNIP_HEAD (40) and STRATA_TOOL_SNIP_TAIL (40): lines kept at the start and the end; STRATA_TOOL_SNIP_KEEP
(200): the most diagnosis lines kept from the middle.
"""
from __future__ import annotations

import re

CFG = (0, 40, 40, 200)          # (threshold, head, tail, keep), set once at start-up by configure(); threshold 0: off

_DIAG = re.compile(r"error|exception|traceback|fail|assert|warning|panic|fatal|denied|not found|\b[\w./\\-]+\.\w+:\d+",
                   re.IGNORECASE)


def _count(env, name: str, default: int) -> int:
    try:
        return max(0, int((env.get(name) or "").strip() or default))
    except ValueError:
        return default


def configure(env, say=print) -> bool:
    global CFG
    CFG = (_count(env, "STRATA_TOOL_SNIP", 0), _count(env, "STRATA_TOOL_SNIP_HEAD", 40),
           _count(env, "STRATA_TOOL_SNIP_TAIL", 40), _count(env, "STRATA_TOOL_SNIP_KEEP", 200))
    threshold, head, tail, keep = CFG
    if threshold > 0:
        say(f"[strata] STRATA_TOOL_SNIP={threshold}: on, LOSSY for the prompt text: a tool result longer than {threshold} "
            f"characters keeps {head} first and {tail} last lines and up to {keep} diagnosis lines")
    return threshold > 0


def snip_text(text: str, threshold: int, head: int, tail: int, keep: int) -> str:
    """The filtered text, or `text` itself when it is not longer than `threshold` or nothing would be left out."""
    if threshold <= 0 or len(text) <= threshold:
        return text
    lines = text.split("\n")
    n = len(lines)
    if n <= head + tail:
        return text
    kept = set(range(head)) | set(range(n - tail, n))
    kept.update([i for i in range(head, n - tail) if _DIAG.search(lines[i])][:keep])
    if len(kept) >= n:
        return text
    out, gap = [], 0
    for i in range(n):
        if i not in kept:
            gap += 1
            continue
        if gap:
            out.append(f"[... {gap} lines omitted (STRATA_TOOL_SNIP) ...]")
            gap = 0
        out.append(lines[i])
    if gap:
        out.append(f"[... {gap} lines omitted (STRATA_TOOL_SNIP) ...]")
    return "\n".join(out)


def snip_tool_results(messages: list[dict]) -> None:
    """Filter the content of every "tool" message of a converted request (a string, or a list whose text items are filtered one
    by one).  The message dicts are this request's own; the content's items may be the client's, so they are copied."""
    if CFG[0] <= 0:
        return
    for m in messages:
        if m.get("role") != "tool":
            continue
        content = m.get("content")
        if isinstance(content, str):
            m["content"] = snip_text(content, *CFG)
        elif isinstance(content, list):
            m["content"] = [{**p, "text": snip_text(p["text"], *CFG)}
                            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) else p
                            for p in content]
