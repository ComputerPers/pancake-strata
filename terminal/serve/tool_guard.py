"""serve/tool_guard.py - STRATA_TOOL_GUARD=1 (default off): tool calls held to the request's tools by the engine itself.

The masks of serve/constrain.py free the turn once a tool call has opened.  Here the server turns the tools into a short
text, `tool_guard=` on GEN, and the engine follows each call with it (program/tool_guard.hpp has the format): a token that
leaves it is drawn again from those that stay.  Held: the tool's name, the parameters' names (each once), the required ones.
A tool that lists `properties` and says nothing about others takes only those; with `additionalProperties` other than false,
or arguments that are not one plain object, only its name is held.
"""
from __future__ import annotations

import os
import re
from typing import NamedTuple

from serve import constrain
from serve.frontend import CALL_START, OutputParser

KEY = "_strata_tool_guard"          # the sampling dict's key (a Spec: a client's own value under it is never one)
MAX_PARAMETERS = 256
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_WIDER = ("$ref", "anyOf", "oneOf", "allOf", "patternProperties")


class Spec(str):
    """The text of one pass's guard."""


def _function(name: str, params) -> str:
    """One tool: its name and parameters, or its name and `*`."""
    props = params.get("properties") if isinstance(params, dict) else None
    if (not isinstance(props, dict) or len(props) > MAX_PARAMETERS or not all(_NAME.fullmatch(p) for p in props)
            or params.get("additionalProperties") not in (None, False) or any(k in params for k in _WIDER)):
        return name + "*"
    required = params.get("required")
    return name + "".join(f",{p}:r" if isinstance(required, list) and p in required else f",{p}" for p in props)


def functions(tools, called=()) -> str | None:
    """The request's tools as the engine reads them.  `called`: names the parser takes beside them (called earlier in the
    conversation, #4663), with any arguments.  None: a tool with an odd name."""
    out = {}
    for t in [*(tools or []), *({"name": n} for n in called)]:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            return None
        out.setdefault(name, _function(name, fn.get("parameters")))
    return ";".join(out.values()) or None


class Guard(NamedTuple):
    """One request's guard; pass_key() is what one engine pass of it carries."""
    call: int
    think_end: int | None
    text: str

    def pass_key(self, parser) -> Spec | None:
        """None where the engine cannot tell where the reply stands: inside a call, or in a thinking whose end is not one token."""
        thinking = parser.state == "reasoning"
        if (thinking and self.think_end is None) or (not thinking and (parser.state != "content" or parser.buf)):
            return None
        return Spec(f"{self.call}:{self.think_end if thinking else -1}!{self.text}")


def for_request(svc, sampling, tools, declared, forced, any_name) -> Guard | None:
    """The request's guard.  None: switched off, no XML calls, a forced call (open in the prompt), any name goes, or a mask holds it."""
    if os.environ.get("STRATA_TOOL_GUARD") != "1" or not tools or forced or any_name:
        return None
    if str((getattr(svc.engine, "info", None) or {}).get("tool_guard")) != "1":
        return constrain.note_once("STRATA_TOOL_GUARD=1: this engine has no tool guard (INFO tool_guard=1); calls are not checked")
    mask = (sampling or {}).get(constrain.KEY)
    if svc.family not in (None, "qwen4") or svc.parser_cls is not OutputParser or (mask and (mask.name_enum or mask.custom_calls)):
        return None

    def one(text):
        ids = svc.tok.encode(text, parse_special=True)
        return int(ids[0]) if len(ids) == 1 else None
    call, text = one(CALL_START), functions(tools, declared)
    return Guard(call, one(svc.think_end), text) if call is not None and text else None


def engine_key(sampling) -> str:
    spec = (sampling or {}).get(KEY)
    return f" tool_guard={spec}" if isinstance(spec, Spec) else ""
