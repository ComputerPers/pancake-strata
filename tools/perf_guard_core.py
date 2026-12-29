"""The logic of tools/perf_guard.py that needs no GPU: the case set, the noise band, the comparison and the feature ledger.

Everything here takes plain dicts, so tools/test_perf_guard.py checks it on a CPU. bench/guard/README.md explains the rules.
Only the standard library is used.
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "bench" / "guard"
CASES = GUARD / "cases.json"
LEDGER = GUARD / "ledger.json"
FEATURE_IDS = GUARD / "feature-ids.txt"
BASELINES = GUARD / "baselines"

SCHEMA = 1
PASS, FAIL, NO_VERDICT = 0, 1, 2                 # the exit codes

# metric -> (True when higher is better, unit).  A "points" metric is compared by its difference, not by its ratio.
METRICS = {
    "decode_tps": (True, "tok/s"),
    "prompt_tps": (True, "tok/s"),
    "ttft_s": (False, "s"),
    "reused_pct": (True, "points"),
    "vram_mib": (False, "MiB"),
    "ram_mib": (False, "MiB"),
}
RUN_METRICS = ("vram_mib", "ram_mib")            # one value per engine start, not per case

# facts of the machine that change the numbers and that a port does not touch; the key is also the kind that --accept-flag takes
ENVIRONMENT = {"gpu_driver": "GPU driver", "rocm": "ROCm", "cuda": "CUDA", "os": "OS", "governor": "CPU governor", "ram_gib": "RAM in GiB",
               "gpu_power_limit_w": "GPU power limit in W", "gpu_perf_level": "GPU performance level", "vram_source": "VRAM reading"}

SAME_SESSION_H = 12                              # starts within this many hours of each other count as measured on the same day
REPLY_STARTS, REPLY_CELLS = 3, 2                 # a changed reply fails a port from this many baseline starts and changed replies on

# Student's t, one-sided 99 %, by degrees of freedom (30 and more: the last entry)
T99 = (31.821, 6.965, 4.541, 3.747, 3.365, 3.143, 2.998, 2.896, 2.821, 2.764, 2.718, 2.681, 2.650, 2.624, 2.602, 2.583, 2.567, 2.552, 2.539,
       2.528, 2.518, 2.508, 2.500, 2.492, 2.485, 2.479, 2.473, 2.467, 2.462, 2.457)


def t99(df: float) -> float:
    return T99[min(max(int(df), 1), len(T99)) - 1]


def load_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_sha(path: Path) -> str:
    """SHA-256 of a text file with LF line ends, so a Windows checkout gives the same one."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def dump_json(path, doc) -> None:
    Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------ the case set
def case_set_id(cases: dict, root: Path = ROOT) -> str:
    """The identity of what is sent: the cases, the number of measured passes and the text of the corpus files. A result is
    only comparable with one of the same id."""
    h = hashlib.sha256(json.dumps([cases["passes"], cases["corpus"], cases["cases"]], sort_keys=True).encode())
    for name in sorted({p["file"] for c in cases["cases"] for p in _parts(c) if isinstance(p, dict)}):
        h.update((root / cases["corpus"] / name).read_bytes().replace(b"\r\n", b"\n"))      # as prompt_text reads it
    return h.hexdigest()[:16]


def _parts(case: dict):
    for m in case.get("turns") or [case]:
        yield from m["prompt"]
    if case.get("interleave"):
        yield from case["interleave"]["prompt"]


def prompt_text(parts: list, cases: dict, tag: str, root: Path = ROOT) -> str:
    """One prompt: its strings and corpus excerpts in order, after a tag that names the case and the pass. The tag keeps the
    conversation cache out of the cold cases and is the same in every run, so replies can be compared by hash."""
    out = [f"[{tag}]\n"] if tag else []
    for p in parts:
        if isinstance(p, str):
            out.append(p)
        else:
            text = (root / cases["corpus"] / p["file"]).read_text(encoding="utf-8")
            start = p.get("start", 0)
            piece = text[start:start + p["chars"]]
            if len(piece) != p["chars"]:
                raise ValueError(f"{p['file']} has no {p['chars']} characters from {start}")
            out.append(piece)
    return "".join(out)


def gated_metrics(cases: dict) -> list[tuple[str, str]]:
    return [(c["id"], m) for c in cases["cases"] for m in c["metrics"]] + [("run", m) for m in RUN_METRICS]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ noise band and verdict per metric
def start_values(doc: dict, case: str, metric: str) -> list[float]:
    """One value per engine start: the mean of its measured passes. The start is the unit, because the passes of one start share
    its memory layout and its expert placement, so they are not independent. A start that misses a value is left out."""
    out = []
    for s in doc["starts"]:
        vals = [s.get(metric)] if case == "run" else [(p["cases"].get(case) or {}).get(metric) for p in s["passes"]]
        if vals and all(isinstance(v, (int, float)) for v in vals):
            out.append(statistics.fmean(vals))
    return out


def noise_band(base: list[float], n_cand: int, metric: str, noise: dict) -> dict | None:
    """How far a candidate's mean may be on the wrong side before it counts as a loss, in percent of the baseline (or in points).

    The spread is that of the baseline's own starts. Two to four starts say little about a spread, so it is combined with a prior
    (`prior_sd`, worth `prior_df` starts; a moderated t-test): with few starts the prior decides, with more the measurement does. The band
    is the one-sided 99 % limit of the difference of two means, and never below `min_band`, the smallest loss worth stopping a port for."""
    if not base or n_cand < 1:
        return None
    mean = statistics.fmean(base)
    points = METRICS[metric][1] == "points"
    if not points and mean <= 0:
        return None
    scale = 1.0 if points else 100.0 / mean
    measured = statistics.stdev(base) * scale if len(base) > 1 else None
    df0, sd0 = noise["prior_df"], noise["prior_sd"][metric]
    df = df0 + len(base) - 1
    sd = math.sqrt((df0 * sd0 ** 2 + (len(base) - 1) * (measured or 0.0) ** 2) / df)
    band = t99(df) * sd * math.sqrt(1 / len(base) + 1 / n_cand)
    floor = max(noise["min_band"].get(metric, 0.0), noise.get("min_band_abs", {}).get(metric, 0.0) * scale)
    band = max(band, floor)
    day = 2.33 * math.sqrt(2) * noise.get("day_sd", {}).get(metric, 0.0)
    return {"mean": mean, "n": len(base), "sd_measured": measured, "sd": sd, "band": band, "day_band": math.hypot(band, day), "points": points}


def judge(base: list[float], cand: list[float], metric: str, noise: dict, *, other_day: bool = False) -> dict | None:
    """-> {status, change, band, ...}; `change` is positive when the candidate is better.
    REGRESSION: worse than the band and every candidate start worse than every baseline start. NOISY: the mean is beyond the band but the
    starts overlap, so the run does not decide. DAY: beyond the band, but another day (a warmer room, a fuller memory) can do that too: only
    given with `other_day`, when the two sides were not measured together. BETTER: the same rule as REGRESSION on the good side."""
    b = noise_band(base, len(cand), metric, noise)
    if b is None or not cand:
        return None
    up = METRICS[metric][0]
    c = statistics.fmean(cand)
    change = c - b["mean"] if b["points"] else (c / b["mean"] - 1) * 100
    change = change if up else -change
    worse = max(cand) < min(base) if up else min(cand) > max(base)
    better = min(cand) > max(base) if up else max(cand) < min(base)
    status = "ok"
    if change < -b["band"]:
        status = "NOISY" if not worse else "DAY" if other_day and change >= -b["day_band"] else "REGRESSION"
    elif change > b["band"] and better:
        status = "BETTER"
    return {"status": status, "change": change, "band": b["band"], "day_band": b["day_band"], "base": b["mean"], "cand": c, "n_base": b["n"], "n_cand": len(cand),
            "weak": b["band"] > noise["weak_band"]}


# ------------------------------------------------------------------------------------------------ output and prompt checks
def _cells(doc: dict, field: str) -> dict:
    out: dict = {}
    for s in doc["starts"]:
        for p in s["passes"]:
            for case, r in p["cases"].items():
                out.setdefault((case, p["pass"]), []).append(r.get(field))
    return out


def output_check(base: dict, cand: dict) -> dict:
    """Greedy replies by hash, per case and pass.
    same, changed (no candidate start gives the baseline's reply), unsteady (only some do); unstable: the baseline does not agree with itself.
    verdict: "", "fail" or "undecided", with the reason in `why`.

    Some models round differently from start to start, so the same binary gives other replies. A cell where two to four baseline starts agree
    is no proof that it always gives that reply. So one cell never decides: the baseline as a whole says whether this model repeats itself.
    It does (every cell the same in every start): a changed reply counts. It fails when there is enough to exclude chance: REPLY_STARTS
    baseline starts, REPLY_CELLS changed replies, and candidate starts that all agree with each other. Less than that is undecided.
    It does not: single cells say nothing. Undecided when every candidate start is further from every baseline start than any two baseline
    starts are from each other. With n and m starts of the same engine that happens in at most 1 of C(n+m, m) comparisons."""
    b, c = _cells(base, "hash"), _cells(cand, "hash")
    out = {"same": [], "changed": [], "unsteady": [], "unstable": [], "verdict": "", "why": ""}
    for cell in sorted(b):
        want, got = b[cell], c.get(cell) or []
        if len(want) < 2 or None in want or len(set(want)) > 1 or not got:
            out["unstable"].append(cell)
        elif all(g == want[0] for g in got):
            out["same"].append(cell)
        elif want[0] in got:
            out["unsteady"].append(cell)
        else:
            out["changed"].append(cell)
    names = ", ".join(f"{case} pass {n}" for case, n in out["changed"] + out["unsteady"])
    if len(base["starts"]) < 2:
        return out
    if not out["unstable"]:
        agree = all(len(set(got)) == 1 for got in c.values())
        if len(out["changed"]) >= REPLY_CELLS and agree and len(base["starts"]) >= REPLY_STARTS:
            out.update(verdict="fail", why=f"the greedy reply changed: {names}")
        elif names:
            out.update(verdict="undecided", why=f"the greedy reply differs from the baseline: {names}. It never did between the {len(base['starts'])} starts of the baseline, "
                                                "but this is too little to exclude chance: run more starts, or add starts to the baseline")
        return out
    sides = [[{cell: r[i] for cell, r in cells.items() if i < len(r)} for i in range(len(doc["starts"]))] for cells, doc in ((b, base), (c, cand))]

    def alike(x: dict, y: dict) -> float:
        return sum(x[k] == y.get(k) for k in x) / len(x)
    inside = min(alike(x, y) for i, x in enumerate(sides[0]) for y in sides[0][i + 1:])
    across = max(alike(x, y) for x in sides[0] for y in sides[1])
    if across < inside:
        out.update(verdict="undecided", why=f"at most {across:.0%} of the greedy replies match a start of the baseline, whose own starts match each other in at least {inside:.0%}: "
                                            "run more starts; if it stays so, the port changed the replies and quality has to be looked at")
    return out


def prompt_check(base: dict, cand: dict, cases: dict) -> list[str]:
    """The same text must become the same number of tokens. Conversation cases carry the model's own reply and are left out."""
    fixed = {c["id"] for c in cases["cases"] if not c.get("turns")}
    b, c = _cells(base, "prompt_tokens"), _cells(cand, "prompt_tokens")
    return [f"{case} pass {n}: {want[0]} prompt tokens in the baseline, {other[0]} now (tokenizer or chat template changed)"
            for (case, n), want in sorted(b.items()) if case in fixed and want[0] is not None
            for other in [[g for g in c.get((case, n)) or [] if g not in (None, want[0])]] if other]


# ------------------------------------------------------------------------------------------------ comparison of two documents
def merge(docs: list[dict]) -> dict:
    """Results of the same binary and config as one, their starts pooled."""
    first = json.loads(json.dumps(docs[0]))
    for d in docs[1:]:
        for k in ("model", "case_set"):
            if d.get(k) != first.get(k):
                raise ValueError(f"cannot pool results with a different {k}: {first.get(k)} and {d.get(k)}")
        if d["build"].get("exe_sha256") != first["build"].get("exe_sha256") or d.get("config") != first.get("config") \
                or hardware_key(d) != hardware_key(first):
            raise ValueError("cannot pool results of different binaries, configs or machines")
        if environment_changes(first, d):
            raise ValueError("cannot pool results of a machine that changed in between: " + "; ".join(environment_changes(first, d).values()))
        first["starts"] += d["starts"]
        first["flags"] = first.get("flags", []) + d.get("flags", [])
    return first


def hardware_key(doc: dict) -> str:
    m = doc["machine"]
    return f"{' + '.join(m.get('gpu') or ['no GPU'])} / {m.get('cpu') or 'CPU not read'}"


def environment_changes(base: dict, cand: dict) -> dict:
    """{kind: text} for everything in ENVIRONMENT that is not the same. RAM may differ by 2 %: the kernel does not always keep the same share."""
    out, bm, cm = {}, base["machine"], cand["machine"]
    for k, name in ENVIRONMENT.items():
        b, c = bm.get(k), cm.get(k)
        if b != c and not (k == "ram_gib" and b and c and abs(b - c) <= 0.02 * b):
            out[k] = f"{name}: {b if b is not None else 'not read'} -> {c if c is not None else 'not read'}"
    return out


def other_day(base: dict, cand: dict) -> bool:
    """False when every candidate start ran within SAME_SESSION_H of a start of the baseline side."""
    try:
        b, c = ([datetime.datetime.fromisoformat(s["at"]) for s in d["starts"]] for d in (base, cand))
        return not all(min(abs((x - y).total_seconds()) for y in b) <= SAME_SESSION_H * 3600 for x in c)
    except (KeyError, TypeError, ValueError):
        return True


def config_changes(base: dict, cand: dict) -> list[str]:
    """What differs between the two configs, one line per setting: a switch that a port dropped from the config shows here."""
    out = []
    bc, cc = base.get("config") or {}, cand.get("config") or {}
    be, ce = bc.get("env") or {}, cc.get("env") or {}
    for k in sorted(set(be) | set(ce)):
        if be.get(k) != ce.get(k):
            out.append(f"env {k}: {be.get(k, 'not set')} -> {ce.get(k, 'not set')}")
    ba, ca = arg_map(bc.get("args") or []), arg_map(cc.get("args") or [])
    for k in sorted(set(ba) | set(ca)):
        if ba.get(k) != ca.get(k):
            out.append(f"arg {k}: {ba.get(k, 'not set')} -> {ca.get(k, 'not set')}")
    for k in sorted((set(bc) | set(cc)) - {"env", "args", "exe", "port", "host"}):
        if bc.get(k) != cc.get(k):
            out.append(f"{k}: {bc.get(k, 'not set')} -> {cc.get(k, 'not set')}")
    return out


def arg_map(args: list) -> dict:
    """--flag value pairs of an argument list; a flag without a value maps to True."""
    out, i = {}, 0
    args = [str(a) for a in args]
    while i < len(args):
        if args[i].startswith("--"):
            if "=" in args[i]:
                k, v = args[i].split("=", 1)
                out[k] = v
            elif i + 1 < len(args) and not args[i + 1].startswith("--"):
                out[args[i]] = args[i + 1]
                i += 1
            else:
                out[args[i]] = True
        i += 1
    return out


def feature_losses(base: dict, cand: dict) -> list[str]:
    """Features the engine reported in its log in the baseline and does not report now. A default-on list (the gfx11 tables) is
    compared by name; a name that the config sets itself is not lost, the engine only lists what it added."""
    def seen(doc):
        out: dict = {}
        for s in doc["starts"]:
            for fid, names in (s.get("features") or {}).items():
                out.setdefault(fid, set()).update(names if isinstance(names, list) else [])
        return out
    b, c = seen(base), seen(cand)
    env = {k.removeprefix("STRATA_") for k in ((cand.get("config") or {}).get("env") or {})}
    out = []
    for fid in sorted(b):
        if fid not in c:
            out.append(f"{fid}: the engine reported it in the baseline and does not report it now")
        else:
            gone = sorted(b[fid] - c[fid] - env)
            if gone:
                out.append(f"{fid}: no longer on: {' '.join(gone)}")
    return out


def compare(base: dict, cand: dict, cases: dict, *, accept: tuple = ()) -> dict:
    """The verdict of a candidate against a baseline: {code, verdict, rows, fail, undecided, notes, output}."""
    fail, undecided, notes, rows = [], [], [], []
    noise = cases["noise"]
    want_set = case_set_id(cases)
    refuse = []
    if cand["model"] != base["model"]:
        refuse.append(f"another model: {base['model']} and {cand['model']}")
    if hardware_key(base) != hardware_key(cand):
        refuse.append(f"other hardware: {hardware_key(base)} and {hardware_key(cand)}")
    for name, d in (("baseline", base), ("candidate", cand)):
        if d.get("case_set") != want_set:
            refuse.append(f"the {name} was measured with another case set ({d.get('case_set')}, now {want_set}): record it again")
    if refuse:
        return {"code": NO_VERDICT, "verdict": "NOT COMPARABLE", "rows": [], "fail": [], "undecided": refuse, "notes": [], "output": None}

    changed = {k: t for k, t in environment_changes(base, cand).items() if k not in accept}
    out = output_check(base, cand)
    if out["verdict"] and "replies" in accept:
        notes.append("accepted by --accept-flag: replies: " + out["why"])
    elif out["verdict"]:                         # another driver or ROCm compiles other kernels: then a changed reply is not the port's yet
        (fail if out["verdict"] == "fail" and not changed else undecided).append(out["why"])
    fail += prompt_check(base, cand, cases)
    fail += ["feature lost: " + x for x in feature_losses(base, cand)]
    fail += ["feature lost: " + x for s in cand["starts"] for x in s.get("lost") or []]

    slower, day = [], other_day(base, cand)
    for case, metric in gated_metrics(cases):
        b, c = start_values(base, case, metric), start_values(cand, case, metric)
        if not b and not c and metric in RUN_METRICS:
            notes.append(f"{case} {metric}: not read on this machine, so it is not checked")
            continue
        for name, v, d in (("baseline", b, base), ("candidate", c, cand)):
            if len(v) < len(d["starts"]):
                undecided.append(f"{case} {metric}: no value in {len(d['starts']) - len(v)} of {len(d['starts'])} starts of the {name}")
        r = judge(b, c, metric, noise, other_day=day)
        if r is None:
            continue
        rows.append({"case": case, "metric": metric, **r})
        text = f"{case} {metric}: {_change(r, metric)}"
        if r["status"] == "REGRESSION":
            slower.append(f"{text}, limit {r['day_band' if day else 'band']:.1f}{_clock(base, cand, case)}")
        elif r["status"] == "DAY":
            undecided.append(f"{text} is beyond the limit of {r['band']:.1f}, but up to {r['day_band']:.1f} another day can do it too{_clock(base, cand, case)}. "
                             "Run the baseline's engine again today and compare with that: compare RESULT --against ITS_RESULT")
        elif r["status"] == "NOISY":
            undecided.append(f"{text} is beyond the limit but its starts overlap the baseline's: run more starts")
    for name, d in (("baseline", base), ("candidate", cand)):
        if len(d["starts"]) < cases["min_starts"]:
            undecided.append(f"{len(d['starts'])} engine start(s) in the {name}; a verdict needs {cases['min_starts']}")
    if base.get("kind") == "result":             # --against a plain result: a baseline was looked at when it was recorded
        undecided += [f"the run to compare with was disturbed: {f['kind']}: {f['detail']}" for f in base.get("flags") or [] if f["kind"] not in accept]
    drift = [t for _, t in _drift(base, cand, cases)]
    flags = [f"{f['kind']}: {f['detail']}" for f in cand.get("flags") or [] if f["kind"] not in accept]
    flags += [f"{k}: the machine is not the one of the baseline any more, {t}. Run the baseline's engine on it and record that first" for k, t in changed.items()]
    if flags:                                   # the machine was not in order: a loss is not the port's fault yet, and a pass is not proven
        undecided += flags + ["not counted, the machine was not in order: " + x for x in slower + drift]
    else:
        fail += ["slower or larger: " + x for x in slower]
        undecided += drift
    notes += [f"accepted by --accept-flag: {f['kind']}: {f['detail']}" for f in cand.get("flags") or [] if f["kind"] in accept]
    notes += [f"accepted by --accept-flag: {k}: {t}" for k, t in environment_changes(base, cand).items() if k in accept]
    notes += ["config: " + x for x in config_changes(base, cand)]
    better = [f"{r['case']} {r['metric']}" for r in rows if r["status"] == "BETTER"]
    if better:
        notes.append("faster than the baseline: " + ", ".join(better) + ". Record a new baseline, or the next port may lose it unseen")
    weak = [f"{r['case']} {r['metric']} ({r['band']:.0f})" for r in rows if r["weak"]]
    if weak:
        notes.append("these limits are wide, a smaller loss is not seen here; more baseline starts narrow them: " + ", ".join(weak))
    if out["unstable"] and (out["changed"] or out["unsteady"]) and not out["verdict"]:
        notes.append(f"replies: {len(out['changed'])} changed and {len(out['unsteady'])} unsteady, which is no more than this model does between two starts of the baseline")
    if not out["same"] and not out["changed"] and not out["unsteady"]:
        notes.append("no reply could be checked: the baseline's own starts disagree, or it has one start")
    code = FAIL if fail else NO_VERDICT if undecided else PASS
    return {"code": code, "verdict": {FAIL: "FAIL", NO_VERDICT: "NO VERDICT", PASS: "PASS"}[code], "rows": rows, "fail": fail,
            "undecided": undecided, "notes": notes, "output": out}


def _change(r: dict, metric: str) -> str:
    return f"{r['change']:+.1f} points" if METRICS[metric][1] == "points" else f"{r['change']:+.1f} %"


def _clock(base: dict, cand: dict, case: str) -> str:
    """The GPU clock of both sides, for the reader: a card that ran slower is a reason to look at the machine. It is no reason to drop a loss,
    because a port can lower the clock itself."""
    b, c = ([v for s in d["starts"] if (v := (((s.get("monitor") or {}).get("per_case") or {}).get(case) or {}).get("gpu_mhz"))] for d in (base, cand))
    return f" (GPU clock {statistics.fmean(b):.0f} -> {statistics.fmean(c):.0f} MHz)" if b and c else ""


def _drift(base: dict, cand: dict, cases: dict) -> list[tuple[str, str]]:
    """Against the best value any earlier baseline had: several small losses, each inside its limit, would otherwise pass one by one.
    Only baselines of the same cases and environment count, and only those since the last loss of that metric that was accepted. -> [(key, text)]"""
    out, history = [], base.get("history") or []
    accepted = [set(h.get("accepted") or []) for h in history] + [set((base.get("accepted") or {}).get("metrics") or [])]
    for case, metric in gated_metrics(cases):
        key = f"{case} {metric}"
        up, unit = METRICS[metric]
        since = max((i for i, keys in enumerate(accepted) if key in keys), default=0)
        old = [(h["means"][key], h) for h in history[since:] if key in h.get("means", {}) and h.get("case_set") == base.get("case_set")
               and not environment_changes({"machine": h.get("environment") or {}}, base)]
        now, b = start_values(cand, case, metric), start_values(base, case, metric)
        band = noise_band(b, len(now), metric, cases["noise"])
        if not old or not now or not band:
            continue
        best, h = (max if up else min)(old, key=lambda x: x[0])
        c = statistics.fmean(now)
        change = (c - best if band["points"] else (c / best - 1) * 100) * (1 if up else -1)
        if change < -band["day_band"]:                                # the old baselines are from other days
            out.append((key, f"{key} is {change:+.1f}{'' if band['points'] else ' %'} against the best earlier baseline ({h.get('date')}, {h.get('commit')}: {h.get('why')}): "
                             "small losses have added up over several baselines"))
    return out


def render(res: dict) -> str:
    L = []
    if res["rows"]:
        L.append(f"{'case':14s} {'metric':11s} {'baseline':>11s} {'now':>11s} {'change':>9s} {'limit':>8s}")
        for r in res["rows"]:
            unit = "pt" if METRICS[r["metric"]][1] == "points" else "% "
            L.append(f"{r['case']:14s} {r['metric']:11s} {r['base']:11.2f} {r['cand']:11.2f} {r['change']:+7.1f}{unit} {r['band']:6.1f}{unit}  "
                     f"{'' if r['status'] == 'ok' else r['status']}".rstrip())
        L.append("change: + is better. limit: a loss up to this size is inside the measured noise. DAY: a loss that another day can cause too.")
    if res["output"]:
        o = res["output"]
        L.append(f"greedy replies: {len(o['same'])} same, {len(o['changed'])} changed, {len(o['unsteady'])} unsteady, "
                 f"{len(o['unstable'])} not checkable (the baseline's own starts disagree)")
    for title, items in (("FAIL", res["fail"]), ("UNDECIDED", res["undecided"]), ("note", res["notes"])):
        L += [f"{title}: {x}" for x in items]
    L.append(f"verdict: {res['verdict']} (exit {res['code']})")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ baselines
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-") or "unknown"


def baseline_path(doc: dict, folder: Path = BASELINES) -> Path:
    m = doc["machine"]
    gpu = slug(re.sub(r"(?i)\b(nvidia|geforce|amd|radeon|intel|graphics|corporation)\b", " ", " ".join(m.get("gpu") or ["cpu"])))
    cpu = slug(re.sub(r"(?i)\(r\)|\(tm\)|\b(amd|intel|core|processor|cpu|\d+-core)\b|@.*", " ", m.get("cpu") or "cpu"))
    return folder / f"{slug(doc['model'])}--{gpu}--{cpu}.json"


def means(doc: dict, cases: dict) -> dict:
    out = {}
    for case, metric in gated_metrics(cases):
        v = start_values(doc, case, metric)
        if v:
            out[f"{case} {metric}"] = round(statistics.fmean(v), 3)
    return out


def noise_table(doc: dict, cases: dict) -> dict:
    """What a reader wants to see in the baseline file: the mean, the measured spread and the limit that a two-start candidate gets."""
    out = {}
    for case, metric in gated_metrics(cases):
        b = noise_band(start_values(doc, case, metric), cases["min_starts"], metric, cases["noise"])
        if b:
            out[f"{case} {metric}"] = {"mean": round(b["mean"], 3), "starts": b["n"], "spread_sd": None if b["sd_measured"] is None else round(b["sd_measured"], 3),
                                       "limit": round(b["band"], 2)}
    return out


def make_baseline(result: dict, cases: dict, why: str, old: dict | None = None, *, add: bool = False, accept: tuple = (), accept_loss: bool = False) -> dict:
    """A baseline from a result. `add` puts the starts into the old one (the same binary: the noise is known better). Otherwise the old one is
    replaced and its means, commit and reason go to `history`, so a slow decline over several baselines stays visible.
    A result that does not pass against the old baseline is refused, or a loss would become the new normal. `accept_loss` takes it all the
    same and writes what was accepted into the file. The old engine itself, measured again after a change of the machine or the cases, needs no
    acceptance: that is how the comparison goes on."""
    if not why.strip():
        raise ValueError("say why the baseline changes (--why)")
    if result.get("case_set") != case_set_id(cases):
        raise ValueError("the result was measured with another case set: run it again")
    bad = [f for f in result.get("flags") or [] if f["kind"] not in accept]
    if bad:
        raise ValueError("the machine was not in order during the run: " + "; ".join(f"{f['kind']}: {f['detail']}" for f in bad))
    lost = [x for s in result["starts"] for x in s.get("lost") or []]
    if lost:
        raise ValueError("a feature of the config was not on: " + "; ".join(lost))
    doc = merge([old, result]) if add and old else json.loads(json.dumps(result))
    if len(doc["starts"]) < cases["min_starts"]:
        raise ValueError(f"a baseline needs {cases['min_starts']} engine starts, this has {len(doc['starts'])}")
    missing = [f"{c} {m}" for c, m in gated_metrics(cases) for v in [start_values(doc, c, m)] if len(v) < len(doc["starts"]) and (v or m not in RUN_METRICS)]
    if missing:
        raise ValueError("no value in every start for: " + ", ".join(missing))
    history, accepted = list((old or {}).get("history") or []), (old or {}).get("accepted") if add else None
    if old and not add:
        res = compare(old, result, cases, accept=accept)
        moved = res["verdict"] == "NOT COMPARABLE" or any(k not in accept for k in environment_changes(old, result))
        same_engine = bool(result["build"].get("exe_sha256")) and result["build"].get("exe_sha256") == old["build"].get("exe_sha256")
        if res["code"] != PASS and not (moved and same_engine and not res["fail"]):
            if not accept_loss:
                raise ValueError("it does not pass against the present baseline: " + "; ".join(res["fail"] + res["undecided"]) + ". "
                                 + ("Run the baseline's own engine on the changed setup and record that first" if moved else "Find the cause")
                                 + ", or accept it with --accept-loss and say in --why who accepted it and why")
            accepted = {"metrics": sorted({f"{r['case']} {r['metric']}" for r in res["rows"] if r["status"] in ("REGRESSION", "NOISY", "DAY")}
                                          | {k for k, _ in (_drift(old, result, cases) if res["rows"] else [])}), "what": res["fail"] + res["undecided"]}
        history.append({"date": old["date"], "commit": old["build"].get("commit"), "engine_version": old["build"].get("engine_version"),
                        "why": old.get("why"), "case_set": old.get("case_set"), "environment": {k: old["machine"].get(k) for k in ENVIRONMENT},
                        "accepted": (old.get("accepted") or {}).get("metrics") or [], "means": means(old, cases)})
    doc.update({"kind": "baseline", "why": why.strip() if not (add and old) else f"{old.get('why')} | {why.strip()}", "history": history,
                "noise": noise_table(doc, cases)})
    doc.pop("accepted", None)
    if accepted:
        doc["accepted"] = accepted
    return doc


LOCAL_PATH = re.compile(r'(?:(?<![\w./])/(?:home|mnt|media|opt|root|srv|tmp|run|data|Users|Volumes)/|\b[A-Za-z]:\\\\)[^"\s]*')


def private_words(doc, words: list[str]) -> list[str]:
    """Names of this machine (home folder, user, host) and absolute paths that are still in a document that is about to be committed."""
    text = json.dumps(doc, ensure_ascii=False)
    return [w for w in words if w and len(w) >= 3 and re.search(r"(?<![a-z0-9])" + re.escape(w.lower()) + r"(?![a-z0-9])", text.lower())] \
        + LOCAL_PATH.findall(text)


# ------------------------------------------------------------------------------------------------ the feature ledger
STATUSES = ("carried", "missing", "dropped")
KINDS = ("speed", "fix")
ORIGINS = ("fork", "upstream")
SERVER_SETTINGS = ("qwen4_mtp_spec",)            # settings of a profile that are neither an environment variable nor an engine argument


def _tool(tree: Path):
    """tools/settings_register.py of the tree that is checked (it scans the tree that it lies in)."""
    spec = importlib.util.spec_from_file_location("settings_register_of_tree", tree / "tools" / "settings_register.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scan_tree(tree: Path = ROOT) -> dict:
    """{reads: name -> the backends that read it, register: name -> status} of a source tree."""
    mod = _tool(tree)
    reads, _ = mod.scan_engine()
    register = {e["name"]: e.get("status", "") for e in load_json(mod.REGISTER)["settings"]}
    return {"reads": {n: {s["backend"] for s in sites if not s["file"].endswith(("_test.cpp", "_parity.cpp"))} for n, sites in reads.items()},
            "register": register}


def check_ledger(ledger: dict, cases: dict, tree: Path = ROOT, scan: dict | None = None, ids: list[str] | None = None) -> tuple[list[str], list[str]]:
    """-> (problems, notes). Everything here is read from the source tree; no engine is started. `ids`: feature_ids(), every entry the
    ledger ever had."""
    scan = scan or scan_tree(tree)
    problems, notes = [], []
    case_ids = {c["id"] for c in cases["cases"]} | {"run"}
    seen = set()
    for f in ledger["features"]:
        fid = f.get("id") or "?"
        say = lambda text, fid=fid: problems.append(f"{fid}: {text}")       # noqa: E731
        if fid in seen:
            say("listed twice")
        seen.add(fid)
        for field in ("id", "what", "status", "kind", "origin"):
            if not f.get(field):
                say(f"no {field}")
        for field, allowed in (("status", STATUSES), ("kind", KINDS), ("origin", ORIGINS)):
            if f.get(field) and f[field] not in allowed:
                say(f"{field} {f[field]!r} is not one of {', '.join(allowed)}")
        if not any(f.get(k) for k in ("env", "args", "where", "files", "settings")):
            say("nothing to check: give env, args, where, files or settings")
        here, gone = _evidence(f, tree, scan, ledger.get("backends") or [])
        status = f.get("status")
        if status == "carried":
            for g in gone:
                say(f"LOST: {g}")
            if f.get("kind") == "speed" and "gain" not in f:
                say("no gain (use null with a gain_note where it was never measured alone)")
            if f.get("gain") is None and f.get("kind") == "speed" and not f.get("gain_note"):
                say("no measured gain and no gain_note")
            for g in f.get("gain") or []:
                missing = [k for k in ("text", "evidence", "base") if not g.get(k)]
                if missing:
                    say(f"a gain without {', '.join(missing)}")
            guards = f.get("protected_by") or []
            if not guards and not f.get("unprotected"):
                say("no case protects it: name one in protected_by, or say why not in unprotected")
            for c in guards:
                if c.split(" ")[0] not in case_ids or (" " in c and c.split(" ")[1] not in METRICS):
                    say(f"protected_by {c!r} is not a case or a case and a metric")
            if f.get("log_proof"):
                _regex(f["log_proof"], say)
        elif status in ("missing", "dropped"):
            if not f.get("reason"):
                say(f"status {status} needs a reason")
            if here and not gone:
                say(f"the tree has it again ({', '.join(here)}): change its status to carried")
            elif status == "missing":
                notes.append(f"{fid}: known to be missing here: {f.get('reason')}")
    for fid in sorted(set(ids or ()) - seen):
        problems.append(f"{fid}: its entry was taken out of the ledger. Put it back; a feature that is given up stays as dropped")
    for fid in sorted(seen - set(ids)) if ids is not None else ():
        problems.append(f"{fid}: add it to {FEATURE_IDS.name}, which keeps an entry from getting lost in a merge")
    listed = {n for f in ledger["features"] for n in f.get("env") or {}} | set(ledger.get("not_speed") or {})
    listed_args = {a for f in ledger["features"] for a in f.get("args") or {}}
    recorded: dict = {}
    for f in ledger["features"]:
        for rel, sections in (f.get("settings") or {}).items():
            recorded.setdefault(rel, {}).update(sections)
    for rel in ledger.get("profiles") or []:
        now = profile_settings(tree / rel)
        if now is None:
            problems.append(f"{rel}: the speed profile cannot be read")
            continue
        names = {n for section in now.values() for n in section}
        for n in sorted(names):
            if n.startswith("--") and n not in listed_args:
                problems.append(f"{rel} passes {n}, which no ledger entry has")
            elif n.startswith("STRATA_") and n not in listed:
                problems.append(f"{rel} sets {n}, which no ledger entry has")
        if rel not in recorded:
            problems.append(f"{rel}: no entry records its settings, so a switch that is taken out would not be noticed (perf_guard.py ledger --settings prints them)")
            continue
        new = [f"{n}={v} ({section})" for section, have in now.items() for n, v in have.items() if n not in recorded[rel].get(section, {})]
        if new:
            problems.append(f"{rel} has settings that its ledger entry does not record: {', '.join(new)}")
    for rel in sorted(set(recorded) - set(ledger.get("profiles") or [])):
        problems.append(f"{rel}: an entry records its settings, but it is not in `profiles` of the ledger")
    return problems, notes


def feature_ids(path: Path = FEATURE_IDS) -> list[str]:
    """Every id the ledger ever had, one a line. The file only grows, and git joins both sides of a merge (merge=union in .gitattributes)."""
    return [x.strip() for x in _read(path).splitlines() if x.strip() and not x.startswith("#")]


def _regex(text: str, say) -> None:
    try:
        re.compile(text)
    except re.error as e:
        say(f"log_proof is not a regular expression: {e}")


def _evidence(f: dict, tree: Path, scan: dict, backends: list[str]) -> tuple[list[str], list[str]]:
    """What the tree still has of a feature and what it does not."""
    here, gone = [], []
    for name in f.get("env") or {}:
        if name not in scan["reads"]:
            gone.append(f"{name} is not read by the engine any more")
        elif not scan["reads"][name] or (backends and not scan["reads"][name] & set(backends)):
            gone.append(f"{name} is read only for {', '.join(sorted(scan['reads'][name])) or 'tests'}, not for {' or '.join(backends)}")
        elif not scan["register"].get(name):
            gone.append(f"{name} is not in the settings register")
        elif scan["register"][name] == "retired":
            gone.append(f"{name} is retired in the settings register")
        else:
            here.append(name)
    for flag in f.get("args") or {}:
        text = _read(tree / "engine" / "src" / "program" / "generate.cpp")
        (here if f'"{flag}"' in text else gone).append(flag if f'"{flag}"' in text else f"{flag} is not an engine argument any more")
    for rel, texts in (f.get("where") or {}).items():
        body = _read(tree / rel)
        for t in texts if isinstance(texts, list) else [texts]:
            (here if t in body else gone).append(rel if t in body else f"{rel} does not contain {t!r}")
    for rel, sha in (f.get("files") or {}).items():
        p = tree / rel
        if not p.is_file():
            gone.append(f"{rel} is not there")
        elif sha and file_sha(p) != sha:
            gone.append(f"{rel} is another file (sha256 differs)")
        else:
            here.append(rel)
    for rel, sections in (f.get("settings") or {}).items():
        now = profile_settings(tree / rel) or {}
        for section, want in sections.items():
            for name, value in want.items():
                have = now.get(section, {}).get(name)
                if have == value:
                    here.append(name)
                else:
                    gone.append(f"{rel} ({section}) " + (f"does not set {name}={value} any more" if have is None else f"sets {name}={have}, the ledger records {value}"))
    return here, gone


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def profile_settings(path: Path) -> dict | None:
    """What a shipped speed profile sets: {section: {name: value}}. A section is the place in the file ("base" for the top), a name an
    environment variable, an engine argument or a server setting. A file that a profile hands over in a variable counts by its name. None: not readable."""
    try:
        doc = load_json(path)
    except (OSError, ValueError):
        return None
    out: dict = {}

    def walk(x, place):
        if isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, [*place, str(i)])
        if not isinstance(x, dict):
            return
        own = {}
        for k, v in x.items():
            if k == "env" and isinstance(v, dict):
                own.update(v)
            elif k == "args":
                own.update(v if isinstance(v, dict) else arg_map(v))
            elif k == "files" and isinstance(v, list):
                own.update({f["env"]: f.get("path") for f in v if isinstance(f, dict) and f.get("env")})
            elif k in SERVER_SETTINGS:
                own[k] = v
        if own:
            out["/".join(place) or "base"] = {n: re.split(r"[\\/]", str(v))[-1] for n, v in own.items()}
        for k, v in x.items():
            if k not in ("env", "args", "files"):
                walk(v, [*place, k])
    walk(doc, [])
    return out


def fork_only(ledger: dict, tree: Path, ref: str, scan: dict) -> tuple[list[str], str | None]:
    """Switches that this tree reads, that the engine source of upstream at `ref` does not name and that the ledger does not list. Local git
    objects only (a partial clone would otherwise fetch them). -> (problems, why it was skipped)."""
    r = subprocess.run(["git", "-C", str(tree), "grep", "-hoE", "STRATA_[A-Z0-9_]+", ref, "--", "engine"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})
    if r.returncode:
        return [], f"upstream {ref} is not in this clone"
    listed = {n for f in ledger["features"] for n in f.get("env") or {}} | set(ledger.get("not_speed") or {})
    new = sorted(set(scan["reads"]) - set(r.stdout.split()) - listed)
    if len(new) > 40:
        return [f"{len(new)} switches are not in upstream {ref}: set upstream_base of the ledger to the upstream commit that this tree is based on"], None
    return [f"{n} is ours (upstream {ref} does not have it) and no ledger entry has it" for n in new], None


# ------------------------------------------------------------------------------------------------ the ledger at run time
def features_in_log(ledger: dict, cfg: dict, log: str) -> tuple[dict, list[str]]:
    """What the engine said about the ledger's features: ({feature: names or []}, [features the config asks for and the log does not
    confirm]). Only features with a `log_proof` can be confirmed."""
    env, args = cfg.get("env") or {}, arg_map(cfg.get("args") or [])
    on, lost = {}, []
    for f in ledger["features"]:
        if f.get("status") != "carried" or not f.get("log_proof"):
            continue
        m = re.search(f["log_proof"], log, re.M)
        if m:
            on[f["id"]] = m.group(1).split() if m.groups() and f.get("proof_lists_names") else []
        elif asked_for(f, env, args):
            lost.append(f"{f['id']}: the config turns it on and the engine log does not confirm it")
    return on, lost


def asked_for(f: dict, env: dict, args: dict) -> bool:
    """True when the config sets the feature's first switch to the value that turns it on: null is any value but empty, 0 and off; a path
    counts by its file name."""
    for have, want in ((env, f.get("env") or {}), (args, f.get("args") or {})):
        for name, value in list(want.items())[:1]:
            got = have.get(name)
            if got is None:
                return False
            got = re.split(r"[\\/]", str(got))[-1]
            return got not in ("", "0", "off") if value is None else got == str(value)
    return False


def blind_spots(ledger: dict, cases: dict, baselines: list[dict]) -> list[str]:
    """What the guard cannot see today: models with features and no baseline, and gains that are smaller than the limit of their case."""
    out, uncovered = [], {}
    for f in ledger["features"]:
        if f["status"] != "carried" or not f.get("protected_by"):
            continue
        for model in f.get("models") or []:
            own = [b for b in baselines if slug(b["model"]).startswith(slug(model))]
            if not own:
                uncovered.setdefault(model, []).append(f["id"])
            for b in own:
                for g in f.get("gain") or []:
                    limit = (b.get("noise") or {}).get(g.get("case") or "", {}).get("limit")
                    if limit is not None and g.get("pct") is not None and abs(g["pct"]) <= limit:
                        out.append(f"{f['id']}: its gain on {g['case']} ({g['pct']} %) is inside the limit of {b['model']} ({limit}): a loss is not seen by this case")
    return [f"no baseline for {m} yet: its {len(ids)} ledger features have only this static check" for m, ids in sorted(uncovered.items())] + out


def ledger_table(ledger: dict) -> str:
    L = [f"{'feature':24s} {'status':8s} {'from':9s} {'protected by':34s} gain"]
    for f in ledger["features"]:
        gain = "; ".join(g["text"] for g in f.get("gain") or []) or f.get("gain_note") or f.get("reason") or "-"
        L.append(f"{f['id']:24s} {f['status']:8s} {f['origin']:9s} {', '.join(f.get('protected_by') or []) or 'static check only':34s} {gain}")
    return "\n".join(L)
