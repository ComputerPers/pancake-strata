"""STRATA_TUNE=1 (off by default): POST /v1/tune changes settings of the running engine.

Port of the /v1/tune half of Strata PR #5516 by rwkeyes (e929c26411; the endpoint and the engine's TUNE line), MIT.

POST /v1/tune {"settings": {...}} changes settings of the RUNNING engine between requests, with no restart and no reload.
Without the switch there is no such endpoint (404) and the engine does not take the line.  The server's usual rules apply: the
API key, or, without one, a JSON request from an allowed page.  Only the names in SETTINGS are passed on; the engine checks each
range (engine/include/strata/program/tune_line.hpp) and applies all of a request or none of it.  "start" as a value restores
what the engine started with.  An engine that starts again (crash, idle unload) starts with its own values.
"""
from __future__ import annotations

import math

SETTINGS = ("adapt_every", "adapt_swaps", "adapt_decay", "adapt_min_gain", "spec_min_p", "pcie_frac", "prompt_cache",
            "prompt_cache_every", "short_read")
OTHER_ENGINES = ("hy4_engine", "inkling_engine", "ling32_engine", "nemochonk_engine", "muse_engine", "dsv41_engine",
                 "split_engine")            # programs of their own: none of them reads a TUNE line
TUNE_ON = False                             # set once at start-up by configure()


def configure(env, say=print) -> bool:
    global TUNE_ON
    value = (env.get("STRATA_TUNE") or "").strip()
    TUNE_ON = value == "1"
    if TUNE_ON:
        say(f"[strata] STRATA_TUNE={value}: on: POST /v1/tune may change {', '.join(SETTINGS)}")
    return TUNE_ON


def tune_line(settings) -> str:
    """The engine line for `settings`; ValueError for anything but the listed names with a finite number or "start"."""
    if not isinstance(settings, dict) or not settings:
        raise ValueError('settings: an object of name: value, e.g. {"spec_min_p": 0.4}')
    parts = []
    for name, value in settings.items():
        if name not in SETTINGS:
            raise ValueError(f"settings: unknown name {str(name)[:40]!r}; the settings are {', '.join(SETTINGS)}")
        if value != "start" and (isinstance(value, bool) or not isinstance(value, (int, float))
                                 or not -1e12 <= value <= 1e12 or not math.isfinite(value)):
            raise ValueError(f'settings: {name} takes a number or "start"')
        parts.append(f"{name}={value if value == 'start' else repr(value)}")
    return "TUNE " + " ".join(parts)


def parse_tuned(line: str) -> dict:
    """'TUNED k=v ...' -> {k: v}."""
    applied: dict = {}
    for word in line.split()[1:]:
        name, _, value = word.partition("=")
        if name not in SETTINGS or not value:
            continue
        try:
            applied[name] = int(value) if value.lstrip("-").isdigit() else float(value)
        except ValueError:
            continue
    return applied
