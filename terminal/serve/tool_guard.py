"""serve/tool_guard.py - STRATA_TOOL_GUARD=1 (default off): tool calls held to the request's tools by the engine itself.

The masks of serve/constrain.py free the turn once a tool call has opened.  Here the server turns the tools into a short
text, `tool_guard=` on GEN, and the engine follows each call with it (program/tool_guard.hpp has the format): a token that
leaves it is drawn again from those that stay.  Held: the tool's name, the parameters' names (each once), the required ones,
and the values of the types integer, number, boolean and null and of enum / const; any other value is free.
A tool that lists `properties` and says nothing about others takes only those; with `additionalProperties` other than false,
or arguments that are not one plain object, only its name is held.
"""
from __future__ import annotations

import json
import os
import re
from typing import NamedTuple
from urllib.parse import quote, unquote

from serve import constrain
from serve.frontend import CALL_START, OutputParser

KEY = "_strata_tool_guard"          # the sampling dict's key (a Spec: a client's own value under it is never one)
MAX_PARAMETERS, MAX_WORDS, MAX_DEPTH = 256, 256, 4
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,100}")
_WIDER = ("$ref", "anyOf", "oneOf", "allOf", "patternProperties")


class Spec(str):
    """The text of one pass's guard."""


def _words(values) -> list[str] | None:
    """An enum's values as a call's tags write them; None: one they cannot write so that it is read back as itself."""
    out = []
    for v in values if isinstance(values, list) and 0 < len(values) <= MAX_WORDS else [""]:
        if v is None or isinstance(v, bool):
            out += [json.dumps(v), str(v)]                  # the parser reads the Python spelling too
        elif isinstance(v, int) or (isinstance(v, str) and v and v == v.strip() and "<" not in v):
            out.append(str(v))
        else:
            return None
    return out


def _value(schema, root, depth=0) -> tuple[set, list[str]] | None:
    """A parameter's schema -> (kinds, words) as the engine reads them; None: a free value.  `root` holds what a $ref names."""
    if not isinstance(schema, dict) or depth > MAX_DEPTH or "allOf" in schema or "not" in schema:
        return None
    if "$ref" in schema:                                    # its target alone; what stands beside it only narrows
        at = root
        for part in str(schema["$ref"]).split("/")[1:]:
            at = at.get(unquote(part).replace("~1", "/").replace("~0", "~")) if isinstance(at, dict) else None
        return _value(at, root, depth + 1) if str(schema["$ref"]).startswith("#/") else None
    if "const" in schema or "enum" in schema:
        words = _words([schema["const"]] if "const" in schema else schema["enum"])
        return None if words is None else (set(), words)
    kinds, words, types = set(), [], schema.get("type")
    parts = schema.get("anyOf") or schema.get("oneOf")
    if types is None and isinstance(parts, list):           # an optional value: any of them
        for part in parts:
            found = _value(part, root, depth + 1)
            if found is None:
                return None
            kinds, words = kinds | found[0], words + found[1]
        return kinds, words
    for t in types if isinstance(types, list) and types else [types]:
        if t in ("integer", "number"):
            kinds.add(t[0])
        elif t in ("boolean", "null"):
            words += _words([True, False] if t == "boolean" else [None])
        else:
            return None
    return kinds, words


def _parameter(name: str, schema, root, required: bool) -> str:
    kinds, words = _value(schema, root) or (set(), [])
    if kinds and any(w[0] in "-0123456789" for w in words):  # a word that begins like a number: the engine tells them by that
        kinds, words = set(), []
    text = "r" * required + "".join(sorted(kinds)) + "w" * bool(words)
    return f",{name}" + (f":{text}" if text else "") + (":" + "|".join(quote(w, safe="") for w in words) if words else "")


def _function(name: str, params) -> str:
    """One tool: its name and parameters, or its name and `*`."""
    props = params.get("properties") if isinstance(params, dict) else None
    if (not isinstance(props, dict) or len(props) > MAX_PARAMETERS or not all(_NAME.fullmatch(p) for p in props)
            or params.get("additionalProperties") not in (None, False) or any(k in params for k in _WIDER)):
        return name + "*"
    required = params.get("required")
    required = required if isinstance(required, list) else []
    return name + "".join(_parameter(p, schema, params, p in required) for p, schema in props.items())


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

    def pass_key(self, parser, prompt) -> Spec | None:
        """`prompt`: the pass's ids.  A call that is open at their end (a forced tool_choice, a pass that goes on inside one) is
        read by the engine first.  None: a thinking whose end is not one token, or a reply that stands elsewhere."""
        thinking, at = parser.state == "reasoning", ""
        if (parser.state == "call" or (parser.state == "content" and CALL_START in parser.buf)) and self.call in prompt:
            at = f":{prompt[::-1].index(self.call) + 1}"
        elif (thinking and self.think_end is None) or (not thinking and (parser.state != "content" or parser.buf)):
            return None
        return Spec(f"{self.call}:{self.think_end if thinking else -1}{at}!{self.text}")


def for_request(svc, sampling, tools, declared, any_name) -> Guard | None:
    """The request's guard.  None: switched off, no XML calls, any name goes, or a mask holds the call."""
    if os.environ.get("STRATA_TOOL_GUARD") != "1" or not tools or any_name:
        return None
    if str((getattr(svc.engine, "info", None) or {}).get("tool_guard")) != "1":
        return constrain.note_once("STRATA_TOOL_GUARD=1: this engine has no tool guard (INFO tool_guard=1); calls are not checked")
    mask = (sampling or {}).get(constrain.KEY)
    if svc.family not in (None, "qwen4") or svc.parser_cls is not OutputParser or (mask and (mask.name_enum or mask.custom_calls)):
        return None

    def one(text):
        ids = svc.tok.encode(text, parse_special=True)
        return int(ids[0]) if len(ids) == 1 else None
    try:
        call, text = one(CALL_START), functions(tools, declared)
    except Exception as e:                                  # noqa: BLE001 - a schema nobody thought of: this request runs unguarded
        return constrain.note_once(f"STRATA_TOOL_GUARD: off for a request: {str(e)[:200]}")
    return Guard(call, one(svc.think_end), text) if call is not None and text else None


def engine_key(sampling) -> str:
    spec = (sampling or {}).get(KEY)
    return f" tool_guard={spec}" if isinstance(spec, Spec) else ""
