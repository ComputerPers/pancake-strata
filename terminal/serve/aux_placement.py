"""STRATA_SERVER_CPUS (off by default, Linux only): the CPUs the server process runs on, away from the engine's decode threads.

The engine pins one pool worker to each physical core, plus its host thread, and they spin.  The server's own threads (HTTP, the
engine's reader, the status page, log followers) have no placement, so the scheduler may put one on a worker's CPU.

    unset / off     nothing changes
    auto            the SMT siblings of the lowest allowed CPU's core (where the engine's host thread is by default), never a
                    core of a pool worker; nothing is moved when there is none
    24,26-27        these CPUs, as far as this process may use them

Only the server process moves.  Every program it starts (engine, image reader, MCP servers) gets back the CPUs the server had
before (serve/lifeline.py), so the engine builds its pool from the same set as without the switch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_engine_cpus: set[int] | None = None        # what this process was allowed before apply() moved it (None: not moved)


def engine_cpus() -> set[int] | None:
    return _engine_cpus


def give_back(then=None):
    """A preexec_fn for a child process: the CPUs this server had before it moved, then `then`.  `then` itself when not moved."""
    cpus = _engine_cpus
    if not cpus:
        return then

    def run():
        os.sched_setaffinity(0, cpus)
        if then is not None:
            then()
    return run


def parse_cpu_list(text: str) -> set[int]:
    """'24,26-27' -> {24, 26, 27}.  ValueError on anything else."""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        a = int(lo)
        b = int(hi) if sep else a
        if a < 0 or b < a:
            raise ValueError(f"bad CPU range {part!r}")
        out.update(range(a, b + 1))
    return out


def host_siblings(allowed: set[int], sys_root: Path = Path("/sys")) -> set[int]:
    """The SMT siblings of the core the engine's host thread takes (the lowest allowed CPU's core), minus that CPU."""
    if not allowed:
        return set()
    cores: dict[tuple[int, int], list[int]] = {}
    for cpu in sorted(allowed):
        topo = sys_root / "devices/system/cpu" / f"cpu{cpu}" / "topology"
        try:
            key = (int((topo / "physical_package_id").read_text()), int((topo / "core_id").read_text()))
        except (OSError, ValueError):
            return set()                         # no topology: do nothing rather than guess
        cores.setdefault(key, []).append(cpu)
    host = min(allowed)
    for cpus in cores.values():
        if host in cpus:
            return {c for c in cpus if c != host}
    return set()


def plan(spec: str | None, allowed: set[int], sys_root: Path = Path("/sys")) -> tuple[set[int], str]:
    """(the CPUs for the server, why).  An empty set means: change nothing."""
    s = (spec or "").strip().lower()
    if s in ("", "0", "off", "no", "false"):
        return set(), "off"
    if s in ("auto", "1", "on", "yes", "true"):
        got = host_siblings(allowed, sys_root)
        return got, ("auto: the SMT siblings of the host core" if got else "auto: no spare SMT sibling of the host core, nothing moved")
    try:
        want = parse_cpu_list(s)
    except ValueError as error:
        return set(), f"ignored ({error})"
    use = want & allowed
    if not use:
        return set(), "ignored (none of the listed CPUs is allowed for this process)"
    return use, "list"


def _tids() -> list[int]:
    try:
        return [int(t) for t in os.listdir("/proc/self/task") if t.isdigit()]
    except OSError:
        return [0]


def apply(env: dict | None = None, say=None) -> set[int]:
    """Move every thread of this process onto the planned CPUs.  Returns the set used (empty: nothing moved).  New threads inherit
    it from the thread that creates them."""
    global _engine_cpus
    spec = ((env if env is not None else os.environ).get("STRATA_SERVER_CPUS") or "").strip()
    if spec.lower() in ("", "0", "off", "no", "false"):
        return set()
    say = say or (lambda m: print(m, flush=True))
    on = f"[strata] STRATA_SERVER_CPUS={spec}: on"
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        say(f"{on}: ignored (Linux only)")
        return set()
    allowed = set(os.sched_getaffinity(0))
    use, why = plan(spec, allowed)
    moved = 0
    for tid in _tids() if use else []:
        try:
            os.sched_setaffinity(tid, use)
            moved += 1
        except OSError:
            pass
    if moved:
        _engine_cpus = allowed
        say(f"{on}: {why}; the server runs on CPUs {sorted(use)}")
        return use
    say(f"{on}: {why}; nothing moved")
    return set()
