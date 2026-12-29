#!/usr/bin/env python3
"""E6a: does the prompt path gain from the CPU on short prompts? STRATA_PREFILL_CPU_SHARE=auto with _MAX=1024 against 0.

    python3 pancake-docs/scripts/e6a_prefill_cpu_share.py run ENGINE.json IDS.txt OUTDIR
    python3 pancake-docs/scripts/e6a_prefill_cpu_share.py report OUTDIR

ENGINE.json   the engine's own flags, as terminal/tools/force_check.py reads them: exe, cwd, args, env, lib_dirs, profile_src.
              Use the tuned Qwen4 configuration unchanged; the arms below replace only the variables they name.
IDS.txt       one long text as token ids (comma or space separated), at least 90,000 of them, from real code and agent text:
              which experts a prompt needs depends on the text, so random ids give a wrong answer.

What it does. Order of engine starts: A B B A. In each start every request is made twice, on different pieces of the text: the first
pass is thrown away (cold caches), the second counts. So every arm has 2 counted runs, and both arms read the same pieces.

    A share0      STRATA_PREFILL_CPU_SHARE=0
    B auto1024    STRATA_PREFILL_CPU_SHARE=auto  STRATA_PREFILL_CPU_SHARE_MAX=1024
    --with-3072 adds C: auto with _MAX=3072, the engine's own limit when _MAX is not set (order A B C C B A).

Requests: prompts of 512, 1000, 4096 and 32768 tokens, then two agent turns on the 32768-token conversation (600 and 2000 new tokens,
as after a tool result; the rest is reused). It is 1000 and not 1024 because the share takes chunks BELOW the limit.
4096 and 32768 are read in chunks above the limit: they should not move, and they are here to show that.

What it prints per request: time to the first token (measured here, from the send), the engine's prompt time and the experts streamed over
PCIe. Fewer streamed experts in B than in A is the proof that the share acted; the report says so when it did not.

Before the run: nothing else on the GPU and an idle CPU (the share uses the pool's threads). The script starts and stops only its
own engine. With STRATA_RDNA23=1 the CPU takes experts of up to 384 tokens of a chunk; elsewhere up to 8 (STRATA_PREFILL_CPU_SHARE_NT).
A configuration with --batch needs STRATA_PREFILL_CPU_SHARE_BATCH=1 in both arms (--env), else the share stays off there.

The share changes the arithmetic of the experts it takes (CPU kernels), so if B wins, the quality gate comes before it is switched on.
Its prompts must be shorter than the limit too, or the share takes no part:
    terminal/tools/force_check.py cut IDS.txt CORPUS.jsonl --sizes 600,900
    terminal/tools/force_check.py gen-neutral SET.json --corpus CORPUS.jsonl --writer LLAMA_SERVER --writer-model MODEL.gguf
    terminal/tools/force_check.py gate ENGINE.json SET.json OUT --cand-env STRATA_PREFILL_CPU_SHARE=auto \\
        --cand-env STRATA_PREFILL_CPU_SHARE_MAX=1024
"""
import argparse, json, os, pathlib, re, statistics, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))

SIZES = (512, 1000, 4096, 32768)
TURNS = (600, 2000)
NEW = 8            # tokens generated per request: enough for the first token and a short window
ARMS = {
    "share0": {"STRATA_PREFILL_CPU_SHARE": "0"},
    "auto1024": {"STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_PREFILL_CPU_SHARE_MAX": "1024"},
    "auto3072": {"STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_PREFILL_CPU_SHARE_MAX": "3072"},
}


def request(engine, ids, new):
    """one GEN request -> (tokens, row)"""
    t0 = time.perf_counter()
    engine.p.stdin.write("GEN %d %s\n" % (new, ",".join(map(str, ids))))
    engine.p.stdin.flush()
    toks, first = [], None
    for line in engine.p.stdout:
        if line.startswith("T "):
            if first is None:
                first = (time.perf_counter() - t0) * 1e3
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            f = line.split()   # DONE generated prompt prompt_ms decode_ms finish accepted offered reused ... (generate.cpp)
            m = re.search(r"experts_streamed=(\d+)", line)
            return toks, {"prompt": int(f[2]), "reused": int(f[8]), "prompt_ms": float(f[3]), "first_token_ms": first,
                          "streamed": int(m.group(1)) if m else None, "first_token": toks[0] if toks else None}
        elif line.startswith("ERR"):
            raise SystemExit("engine: " + line.strip())
    raise SystemExit("the engine closed its output (see its log)")


def one_pass(engine, ids, at):
    """every request once, from position `at` of the text -> (rows, the next position)"""
    rows = []
    for size in SIZES:
        conv = ids[at:at + size]
        at += size
        toks, row = request(engine, conv, NEW)
        rows.append(dict(row, req=str(size), new=size))
        conv = conv + toks
    for turn in TURNS:   # on the last (longest) conversation
        conv = conv + ids[at:at + turn]
        at += turn
        toks, row = request(engine, conv, NEW)
        rows.append(dict(row, req="+%d" % turn, new=turn))
        conv = conv + toks
    return rows, at


def run(a):
    import force_check
    cfg = json.loads(pathlib.Path(a.config).read_text())
    ids = [int(t) for t in re.findall(r"\d+", pathlib.Path(a.ids).read_text())]
    need = 2 * (sum(SIZES) + sum(TURNS))
    if len(ids) < need:
        raise SystemExit("%s has %d token ids, the run needs %d" % (a.ids, len(ids), need))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "runs.jsonl").exists():
        raise SystemExit("%s has results already: give a new folder" % out)
    names = ["share0", "auto1024"] + (["auto3072"] if a.with_3072 else [])
    extra = dict(kv.split("=", 1) for kv in a.env)
    with open(out / "runs.jsonl", "w") as log:
        for i, name in enumerate(names + names[::-1]):
            tag = str(out / ("%d-%s" % (i, name)))
            args = force_check.fresh_profile(cfg, list(cfg["args"]), tag)
            engine = force_check.Engine(cfg, args, dict(extra, **ARMS[name]), tag + ".log")
            try:
                if not engine.ready():
                    raise SystemExit("the engine did not start: %s.log" % tag)
                at = 0
                for counted in (False, True):
                    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
                    rows, at = one_pass(engine, ids, at)
                    for r in rows:
                        log.write(json.dumps(dict(r, start=i, arm=name, counted=counted, load=load)) + "\n")
                    log.flush()
                    print("start %d %-9s %s  %s" % (i, name, "counted" if counted else "warm-up",
                                                    "  ".join("%s %.0f ms" % (r["req"], r["first_token_ms"] or -1) for r in rows)), flush=True)
            finally:
                engine.close()
            time.sleep(a.pause)
    report(a)


def report(a):
    rows = [json.loads(l) for l in open(pathlib.Path(a.out) / "runs.jsonl")]
    rows = [r for r in rows if r["counted"]]
    arms = [n for n in ARMS if any(r["arm"] == n for r in rows)]
    print("\ncounted runs, ms (the change against share0 in brackets)")
    acted = True
    for req in dict.fromkeys(r["req"] for r in rows):
        base = None
        for arm in arms:
            sel = [r for r in rows if r["req"] == req and r["arm"] == arm]
            first = [r["first_token_ms"] for r in sel if r["first_token_ms"] is not None]
            if not first:
                print("%7s %-9s no first token" % (req, arm))
                continue
            mean = statistics.mean(first)
            base = mean if base is None else base
            read = sorted({r["prompt"] - r["reused"] for r in sel})
            print("%7s %-9s first token %s mean %7.0f (%+5.1f%%)  prompt %s  streamed %s  read %s"
                  % (req, arm, " ".join("%7.0f" % v for v in first), mean, 100 * (mean / base - 1),
                     " ".join("%7.0f" % r["prompt_ms"] for r in sel), " ".join(str(r["streamed"]) for r in sel), read))
            if arm == "share0":
                stock = [r["streamed"] for r in sel]
            elif arm == "auto1024" and req in ("512", "1000", "+600"):
                if None not in stock and None not in [r["streamed"] for r in sel] and min(stock) > 0:
                    if statistics.mean([r["streamed"] for r in sel]) >= statistics.mean(stock):
                        acted = False
                        print("        ^ not fewer streamed experts than share0: the share did NOT act here")
    if not acted:
        print("\nNo result: look in the engine logs why the share is off (the pool, --batch, the free RAM) before reading the times.")
    print("\nTwo runs per arm: read a difference as real only when both runs of one arm are on the same side of both runs of the other.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("ids")
    r.add_argument("out")
    r.add_argument("--with-3072", action="store_true", help="a third arm: auto with the engine's own limit")
    r.add_argument("--env", action="append", default=[], metavar="K=V", help="set in every arm")
    r.add_argument("--pause", type=float, default=10.0, help="seconds between two engine starts")
    p = sub.add_parser("report")
    p.add_argument("out")
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
