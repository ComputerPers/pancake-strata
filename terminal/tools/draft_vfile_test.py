#!/usr/bin/env python3
"""STRATA_DRAFT_VFILE and STRATA_SUFFIX_V3 test: what a coding agent's conversation gains from a better source for the prompt lookup.

    python3 tools/draft_vfile_test.py strata-<model>.json [--arms off,v3,file,v3file] [--rounds 2] [--dense 0]
                                      [--xargs=--deterministic] [--trace]

Each conversation reads a file of this repository (with line numbers, as agents' read tools return it), edits it four times
(--dense N: one line in N instead), and then asks for one of these:
  copy      the whole file as it is now, through the write tool (text the prompt holds only in its old form)
  edit      one more edit, whose old text spans an edit made before
  explain   three paragraphs about the file (the control: nothing to copy)
Arms: off (neither switch), v3 (STRATA_SUFFIX_V3=1: line numbers taken off the copies in the prompt), file (STRATA_DRAFT_VFILE=1: the files as
they are now), v3file (both).  --arms names two or more, the first is the base.

Greedy, no thinking.  The server starts once per arm and round, in the order given, then in reverse, ...  Each start answers every
request twice: the first pass warms the engine up and is thrown away, the second is measured.  With two rounds (the default)
each arm has 2 runs.

The model checks every draft, so the replies of all arms must be the same text.  Where the engine's own arithmetic moves with
the width of a window or with the expert cache (docs/DETERMINISM.md), an arm can differ from itself: that is said apart, and
--xargs=--deterministic repeats the test without it (its lookup windows are shorter, so take the speed from a run without).
--trace counts the accepted drafts per source from the engine's window trace ("file": from the files' current text,
"line_sh": from the prompt without its line numbers).  An arm with v3 whose trace shows no "line_sh" proved nothing about it.

Exit 0: the same text in every run.  2: the arms differ, and each agrees with itself.  3: an arm differs from itself, so the
arms cannot be compared.  1: an error, or an engine without the switch.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_engine import wait_ready  # noqa: E402

FILES = ("serve/lastrun.py", "serve/keepawake.py")
ACTIVE = "STRATA_DRAFT_VFILE=1 active"
ARMS = {"off": ("0", "0"), "v3": ("1", "0"), "file": ("0", "1"), "v3file": ("1", "1")}      # STRATA_SUFFIX_V3, STRATA_DRAFT_VFILE
WINDOW = re.compile(r"spec_trace: .* sfx=(\d) acc=(\d+) .* src=(\w+) ")
SYSTEM = "You are a coding agent. You read and change files with the tools below. Do exactly what is asked, with one tool call."


def tool(name, about, **fields):
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in fields.items()}, "required": list(fields)}}}


TOOLS = [tool("read", "Read a file. Every line comes with its number.", file_path="the file"),
         tool("edit", "Replace a text of a file with another one.", file_path="the file", old_string="the exact text, without line numbers",
              new_string="the text to put there"),
         tool("write", "Write a whole file.", file_path="the file", content="its text")]


def conversation(path: str, dense: int = 0) -> tuple[list[dict], str]:
    """The messages up to the request, and the name of an edited function."""
    lines = (ROOT / path).read_text(encoding="utf-8").split("\n")
    heads = [s for s in lines if re.match(r"(?:def|    def) \w+\(.*:$", s) and lines.count(s) == 1]
    heads = heads[::max(1, len(heads) // 4)][:4]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Read {path}. Then mark its functions as I tell you."}]

    def call(name, args, result):
        cid = f"call_{len(messages)}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps({"file_path": path, **args})}}]})
        messages.append({"role": "tool", "tool_call_id": cid, "content": result})
    call("read", {}, "\n".join(f"{i:6d}→{s}" for i, s in enumerate(lines, 1)))
    if dense > 0:           # one line in `dense` gets a remark: each edit carries the line before and the line after
        now = list(lines)
        for i in range(dense // 2, len(lines) - 1, dense):
            old = "\n".join(now[i - 1:i + 2]) if i else "\n".join(now[:2])
            if not now[i].strip() or now[i].rstrip().endswith("\\") or "\n".join(now).count(old) != 1:
                continue
            new = old.replace(now[i], f"{now[i]}  # seen {i}", 1)
            now[i] += f"  # seen {i}"
            call("edit", {"old_string": old, "new_string": new}, f"{path} was updated.")
        return messages, re.search(r"def (\w+)", heads[1 % len(heads)])[1]
    for i, head in enumerate(heads, 1):
        indent = " " * (len(head) - len(head.lstrip()) + 4)
        call("edit", {"old_string": head, "new_string": f"{head}\n{indent}# step {i} of the cleanup: checked by hand"}, f"{path} was updated.")
    return messages, re.search(r"def (\w+)", heads[1 % len(heads)])[1]


def requests(dense: int = 0) -> list[tuple[str, list[dict], int]]:
    out = []
    for path in FILES:
        messages, name = conversation(path, dense)
        name_of = Path(path).stem
        for case, ask, most in (
                ("copy", f"Save a copy of {path} exactly as it is now, with the marks, as {path}.copy. Use the write tool with the whole text.", 3000),
                ("edit", f"In {path}, give the function {name} one more comment line, `# done`, right under its step mark. Use the edit tool; "
                         "old_string is the whole function as it is now.", 1500),
                ("explain", f"Without a tool: explain in three paragraphs what {path} is for.", 500)):
            out.append((f"{case}.{name_of}", messages + [{"role": "user", "content": ask}], most))
    return out


def post(port: int, messages: list[dict], max_tokens: int) -> dict:
    body = {"messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def drafts(port: int) -> tuple[int, int]:
    """(offered, accepted) since the server started."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        totals = json.loads(r.read())["totals"]
    return totals["drafts_offered"], totals["drafts_accepted"]


def reply(answer: dict) -> str:
    m = answer["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
    return json.dumps([m.get("content") or "", calls], ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--exe", help="the engine to test (default: the config's)")
    ap.add_argument("--xargs", default="", help="more engine arguments for both arms, ';' between two")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arms", default="off,v3,file,v3file")
    ap.add_argument("--dense", type=int, default=0, help="edit one line in N before the requests (0: four edits)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--out", default="draft_vfile_test.jsonl", help="one line per measured request, with its reply")
    a = ap.parse_args()
    base = json.loads(Path(a.config).read_text(encoding="utf-8"))
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if len(arms) < 2 or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        ap.error(f"--arms takes two or more of {', '.join(ARMS)}")
    work = requests(max(0, a.dense))
    rows, sources = [], {arm: {} for arm in arms}
    with tempfile.TemporaryDirectory(prefix="draft_vfile_") as tmp, open(a.out, "a", encoding="utf-8") as out:
        for rnd in range(a.rounds):
            for arm in (arms if rnd % 2 == 0 else arms[::-1]):
                log = Path(tmp) / f"{arm}{rnd}.log"
                log.touch()
                v3, vfile = ARMS[arm]
                env = {**(base.get("env") or {}), "STRATA_SUFFIX_V3": v3, "STRATA_DRAFT_VFILE": vfile}
                if a.trace:
                    env["STRATA_SPEC_TRACE"] = "1"
                cfg = {**base, "env": env, "port": a.port, "log": str(log), "args": list(base["args"]) + [x for x in a.xargs.split(";") if x]}
                if a.exe:
                    cfg["exe"] = a.exe
                cpath = Path(tmp) / "config.json"
                cpath.write_text(json.dumps(cfg), encoding="utf-8")
                proc = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cpath),
                                         "--port", str(a.port)], cwd=str(ROOT), env=dict(os.environ), stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                try:
                    wait_ready(a.port, proc)
                    if (ACTIVE in log.read_text(encoding="utf-8", errors="replace")) != (vfile == "1"):
                        print(f"arm {arm}: the engine's log does not show the switch as set: is this engine built from a tree with it?")
                        return 1
                    for _, messages, most in work:              # the warm-up pass
                        post(a.port, messages, most)
                    seen = len(log.read_bytes())
                    for tag, messages, most in work:
                        before = drafts(a.port)
                        r = post(a.port, messages, most)
                        after = drafts(a.port)
                        t = r.get("timings") or {}
                        row = {"round": rnd, "arm": arm, "request": tag, "tok_s": t.get("predicted_per_second"),
                               "n": (r.get("usage") or {}).get("completion_tokens"), "offered": after[0] - before[0],
                               "accepted": after[1] - before[1], "reply": reply(r)}
                        rows.append(row)
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                        print(f"round {rnd} {arm:6s} {tag:18s} {row['tok_s'] or 0:7.1f} tok/s  {row['n']} tokens, "
                              f"{row['accepted']} of {row['offered']} drafts accepted", flush=True)
                    for sfx, acc, src in WINDOW.findall(log.read_bytes()[seen:].decode("utf-8", "replace")):
                        if sfx == "1":
                            sources[arm][src] = sources[arm].get(src, 0) + int(acc)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    time.sleep(5)

    first = arms[0]
    print(f"\n{'request':18s} " + " ".join(f"{arm + ' tok/s':>24s}" for arm in arms) + f"   the replies  (in brackets: against {first})")
    unstable = differ = False
    for tag, _, _ in work:
        speed, texts = {}, {}
        for arm in arms:
            mine = [r for r in rows if r["arm"] == arm and r["request"] == tag]
            speed[arm] = [r["tok_s"] or 0.0 for r in mine]
            texts[arm] = {r["reply"] for r in mine}
        said = "the same text"
        if any(len(t) > 1 for t in texts.values()):
            unstable, said = True, "an arm differs from itself"
        elif any(texts[arm] != texts[first] for arm in arms):
            differ, said = True, "THE ARMS DIFFER"
        base_s = statistics.mean(speed[first])
        cells = [" ".join(f"{x:.1f}" for x in speed[arm]) + (f" ({100 * (statistics.mean(speed[arm]) / base_s - 1):+.1f}%)" if base_s and arm != first else "")
                 for arm in arms]
        print(f"{tag:18s} " + " ".join(f"{c:>24s}" for c in cells) + f"   {said}")
    if a.trace:
        for arm, got in sources.items():
            print(f"lookup drafts accepted, {arm}: " + (", ".join(f"{k} {v}" for k, v in sorted(got.items())) or "none"))
    return 2 if differ else 3 if unstable else 0


if __name__ == "__main__":
    sys.exit(main())
