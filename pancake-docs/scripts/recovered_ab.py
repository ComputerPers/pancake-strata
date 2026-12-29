#!/usr/bin/env python3
"""GPU tests of the switches brought back from older pancake trees, and of upstream switches that were never measured on this base.

    PY=a Python with the server's packages (numpy for kl)
    $PY pancake-docs/scripts/recovered_ab.py unit      BUILD_DIR                              kernel parity (ctest)
    $PY pancake-docs/scripts/recovered_ab.py speed     ITEM CONFIG.json OUTDIR --exe ENGINE
    $PY pancake-docs/scripts/recovered_ab.py kl        ITEM CONFIG.json OUTDIR --exe ENGINE
    $PY pancake-docs/scripts/recovered_ab.py inkparity MODEL.strata OUTDIR --exe strata-inkling
    $PY pancake-docs/scripts/recovered_ab.py inkspeed  MODEL.strata OUTDIR --exe strata-inkling
    $PY pancake-docs/scripts/recovered_ab.py report    OUTDIR

ITEM        arms                                            CONFIG.json is a server configuration of
  tiles     off, small tiles, packed Q8_0, both             Qwen4-35B-A3B on a gfx11 card, STRATA_Q8_INPLACE=1, STRATA_PF_GEMM not turned off
  guard     off, cost guard 1, cost guard 2, 8 swaps        Flash-Next IQ3_S with the experts resident in RAM, not in the page-locked arena
  turns     off, STRATA_CACHE_MESSAGE_BOUNDARY=1            any model: an agent that ends each request with a note it drops from the next one
  tail      off, STRATA_ROUTE_TAIL_SKIP=7, =4 (lossy)       Flash-Next IQ2_XS
  inklook   off, STRATA_INK_LOOKUP=4                        Inkling-2-Mini (exe strata-inkling)

speed   every arm is started twice, in the order A B C .. C B A.  A start answers the item's requests twice; the first pass is thrown away, the second
        counts: 2 counted runs an arm.  Temperature 0, thinking off.  The text of each arm is compared with the first off start; two off starts can
        differ too, so the second off start is the noise.
kl      next-token logits after 24 prompts of 300 to 6,000 tokens (STRATA_LOGITS_DUMP): KL against the first off start, for the second off start
        (the noise) and for each arm.
inkparity   the hashes that STRATA_INK_HASH=1 prints for every layer: off twice, then STRATA_INK_DEC_FUSE=1, 2, 4, 8, 16, 31.  All must be equal.
inkspeed    --bench at 4,096 and 32,768 tokens, off and 31, one run thrown away, then 2 counted runs an arm in the order A B B A.

An arm whose proof line is not in the engine log is reported as NO PROOF, and its numbers mean nothing.  Nothing else may run on the GPU or the CPU.
The script starts and stops only its own server.
"""
import argparse, json, os, pathlib, re, shutil, statistics, subprocess, sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
TERMINAL = ROOT / "terminal"
T, Q, G, M, S, L = ("STRATA_PF_BK64_SMALL_TILES", "STRATA_PF_DIRECT_Q", "STRATA_ADAPT_COST_GUARD", "STRATA_CACHE_MESSAGE_BOUNDARY",
                    "STRATA_ROUTE_TAIL_SKIP", "STRATA_INK_LOOKUP")
ITEMS = {
    "tiles": {"off": {}, "tiles": {T: "1"}, "directq": {Q: "1"}, "both": {T: "1", Q: "1"}},
    "guard": {"off": {}, "guard1": {G: "1"}, "guard2": {G: "2"}, "swaps8": {"args": {"--adapt-swaps": "8"}}},
    "turns": {"off": {}, "boundary": {M: "1", "STRATA_TRACE": "1"}},
    "tail": {"off": {}, "tail7": {S: "7"}, "tail4": {S: "4"}},
    "inklook": {"off": {}, "lookup4": {L: "4"}},
}
PROOF = {
    T: r"STRATA_PF_BK64_SMALL_TILES=1: prompt FP16 GEMMs",
    Q: r"STRATA_PF_DIRECT_Q: in use",
    G: r"STRATA_ADAPT_COST_GUARD: adaptive tier: budget",
    M: r"message boundary checkpoint: \d+ tokens",
    S: r"STRATA_ROUTE_TAIL_SKIP=\d+ is ON",
    L: r"\[ink-lookup\] steps \d+, paused \d+, lookup windows [1-9]",
}
UNIT = "^(hip_prefill_pf_tiles_parity|hip_prefill_wmma_gemm_parity|ink_hip_decfuse_test|ink_lookup_test|adapt_cost_guard_test)$"
REQUESTS = {"tiles": "read edit", "guard": "code edit explain", "tail": "code edit explain", "inklook": "edit code", "turns": "turns"}


def corpus():
    return "".join(p.read_text(errors="replace") for p in sorted((ROOT / "docs").glob("*.md")))


def requests(item, turn):
    """[(name, messages, tokens to write)]; `turn` goes in front, so that the second pass finds nothing of the first in the prompt cache"""
    text = corpus()
    src = (TERMINAL / "tools" / "force_check.py").read_text(encoding="utf-8")
    cut = src[src.index("def check(stock"):src.index("def cmd_check")]
    user = lambda t: [{"role": "user", "content": t}]
    out = []
    for kind in REQUESTS[item].split():
        if kind == "read":   # about 4 characters a token
            for name, chars, off in (("read-4k", 16000, 0), ("read-16k", 64000, 20000), ("read-32k", 128000, 90000)):
                out.append((name, user("[%d %s] " % (turn, name) + text[off:off + chars] + "\n\nSummarize in one sentence."), 16))
        elif kind == "edit":
            out.append(("edit", user("Here is a Python file. Return the whole file unchanged except that the function binom_tail_ge must be renamed to "
                                     "binomial_tail.\n\n```python\n" + cut + "\n```"), 600))
        elif kind == "code":
            out.append(("code", user("Write a Python class implementing an LRU cache with TTL expiry, with type hints, docstrings and unit tests."), 600))
        elif kind == "explain":
            out.append(("explain", user("Explain step by step how a B-tree insert with node splitting works, with an example."), 600))
        elif kind == "turns":
            hist = [{"role": "system", "content": "You are coding agent %d.\n" % turn + text[:36000]}]
            for i in range(6):
                off = 40000 + i * 6000
                hist = hist + [{"role": "user", "content": "Tool result %d:\n" % i + text[off:off + 6000] + "\nName the main topic in one line."}]
                note = [{"role": "user", "content": "<reminder>turn %d: %s</reminder>" % (i, text[200000 + i * 4000:204000 + i * 4000])}]
                out.append(("turn-%d" % i, hist + note, 24))
                hist = hist + [{"role": "assistant", "content": "Topic %d noted." % i}]
    return out


class Server:
    def __init__(self, a, arm, tag):
        self.a, self.url = a, "http://127.0.0.1:%d" % a.port
        try:
            urllib.request.urlopen(self.url + "/v1/models", timeout=2)
            raise SystemExit("port %d answers already: another server runs there" % a.port)
        except (urllib.error.URLError, OSError):
            pass
        out = pathlib.Path(a.out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in arm.items() if k != "args"}
        cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8-sig"))
        cfg["exe"] = str(pathlib.Path(a.exe).resolve())
        cfg["cwd"] = str(TERMINAL)
        self.log = out / (tag + ".engine.log")
        self.log.unlink(missing_ok=True)
        cfg["log"] = str(self.log)
        args = list(cfg["args"])
        if "--expert-profile" in args:   # the engine may write it: every start begins from the same one
            i = args.index("--expert-profile") + 1
            shutil.copyfile(args[i], out / (tag + ".profile.bin"))
            args[i] = str(out / (tag + ".profile.bin"))
        for k, v in arm.get("args", {}).items():
            if k in args:
                args[args.index(k) + 1] = v
            else:
                args += [k, v]
        cfg["args"] = args
        cfg["env"] = dict(cfg.get("env", {}), **dict(kv.split("=", 1) for kv in a.env), **env)
        (out / (tag + ".cfg.json")).write_text(json.dumps(cfg, indent=1))
        senv = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
        senv.update({"PYTHONDONTWRITEBYTECODE": "1", "STRATA_NO_AUTO_CONVERSATION_CACHE": "1"})
        senv.update(kv.split("=", 1) for kv in a.server_env)
        if cfg.get("lib_dirs"):
            senv["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [senv.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        self.slog = open(out / (tag + ".server.log"), "w")
        self.p = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config",
                                   str(out / (tag + ".cfg.json")), "--port", str(a.port)], cwd=TERMINAL, env=senv, stdout=self.slog,
                                  stderr=subprocess.STDOUT)

    def __enter__(self):
        end = time.time() + self.a.start_timeout
        while time.time() < end:
            if self.p.poll() is not None:
                break
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=3)
                return self
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        self.__exit__()
        raise SystemExit("the server did not come up, see %s" % self.slog.name)

    def post(self, path, body):
        return json.load(urllib.request.urlopen(urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                                                       {"Content-Type": "application/json"}), timeout=1800))

    def ask(self, messages, n):
        r = self.post("/v1/chat/completions", {"messages": messages, "temperature": 0, "max_tokens": n,
                                               "chat_template_kwargs": {"enable_thinking": False}})
        return r["choices"][0]["message"].get("content") or "", r.get("timings") or {}

    def __exit__(self, *_):
        if self.p.poll() is None:
            self.p.terminate()   # the server ends its engine, which prints its last lines
            try:
                self.p.wait(180)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.slog.close()

    def missing_proof(self, arm):
        text = self.log.read_text(errors="replace") if self.log.exists() else ""
        text += pathlib.Path(self.slog.name).read_text(errors="replace")
        return [k for k in arm if k in PROOF and not re.search(PROOF[k], text)]


def speed(a):
    arms, out = ITEMS[a.item], pathlib.Path(a.out)
    names = [n for n in arms if not a.arms or n in a.arms.split(",") or n == "off"]
    for i, name in enumerate(names + names[::-1]):
        tag = "%s-%02d-%s" % (a.item, i, name)
        with Server(a, arms[name], tag) as srv:
            for counted in (False, True):
                rows = {}
                for req, messages, n in requests(a.item, int(counted)):
                    text, t = srv.ask(messages, n)
                    rows[req] = {"prompt_tps": t.get("prompt_per_second"), "prompt_ms": t.get("prompt_ms"), "read": t.get("prompt_n"),
                                 "decode_tps": t.get("predicted_per_second"), "written": t.get("predicted_n"), "text": text}
        row = {"item": a.item, "arm": name, "start": i, "missing_proof": srv.missing_proof(arms[name]), "rows": rows}
        with open(out / "speed.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(tag, "NO PROOF of %s" % row["missing_proof"] if row["missing_proof"] else "ok", flush=True)
    report(a)


def report(a):
    rows = [json.loads(l) for l in open(pathlib.Path(a.out) / "speed.jsonl")]
    for item in dict.fromkeys(r["item"] for r in rows):
        rs = [r for r in rows if r["item"] == item]
        base = [r for r in rs if r["arm"] == "off"]
        if not base:
            continue
        print("\n%s: mean of the counted runs, change against off, equal texts" % item)
        for arm in dict.fromkeys(r["arm"] for r in rs):
            mine = [r for r in rs if r["arm"] == arm]
            print(" %-9s n=%d%s" % (arm, len(mine), "  NO PROOF" if any(r["missing_proof"] for r in mine) else ""))
            for req in base[0]["rows"]:
                key = "prompt_ms" if req.startswith("turn") else "prompt_tps" if req.startswith("read") else "decode_tps"
                v = [r["rows"][req][key] for r in mine if r["rows"][req][key]]
                b = [r["rows"][req][key] for r in base if r["rows"][req][key]]
                if not v or not b:
                    continue
                same = sum(r["rows"][req]["text"] == base[0]["rows"][req]["text"] for r in mine)
                spread = 100 * (max(b) - min(b)) / statistics.mean(b)
                print("   %-9s %-10s %9.1f  %+6.1f %%  (off starts differ by %.1f %%)  tokens read %s  texts %d of %d equal" % (
                    req, key, statistics.mean(v), 100 * (statistics.mean(v) / statistics.mean(b) - 1), spread,
                    sorted({r["rows"][req]["read"] for r in mine}), same, len(mine)))


def last_logits(path, start, pos):
    import struct
    import numpy as np
    got = None
    with open(path, "rb") as f:
        f.seek(start)
        while True:
            h = f.read(24)
            if len(h) < 24:
                return got
            magic, rows, vocab, _, at = struct.unpack("<4iq", h)
            if magic != 0x53474F4C:
                raise SystemExit("%s: not a logits dump" % path)
            data = np.frombuffer(f.read(rows * vocab * 4), np.float32)
            if at == pos:
                got = data[:vocab].astype(np.float64)


def kl(a):
    import numpy as np
    text, arms = corpus(), ITEMS[a.item]
    prompts = [text[i * 30000:i * 30000 + 1200 + i * 1000] for i in range(24)]
    prompts = [p for p in prompts if len(p) > 1000]
    order = ["off", "off-again"] + [n for n in arms if n != "off"]
    ref = None
    for name in order:
        dump = pathlib.Path(a.dump_dir) / ("recovered-%d.bin" % os.getpid())
        arm = dict(arms["off" if name.startswith("off") else name], STRATA_LOGITS_DUMP=str(dump))
        rows = []
        try:
            with Server(a, arm, "%s-kl-%s" % (a.item, name)) as srv:
                for p in prompts:
                    start = dump.stat().st_size if dump.exists() else 0
                    r = srv.post("/v1/completions", {"prompt": p, "max_tokens": 1, "temperature": 0})
                    x = last_logits(dump, start, r["usage"]["prompt_tokens"] - 1)
                    if x is None:
                        raise SystemExit("no logits for the last prompt token in %s" % dump)
                    x -= x.max()
                    rows.append(x - np.log(np.exp(x).sum()))
        finally:
            dump.unlink(missing_ok=True)
        if ref is None:
            ref = rows
            continue
        k = np.array([float((np.exp(p) * (p - q)).sum()) for p, q in zip(ref, rows)])
        top = sum(int(p.argmax() == q.argmax()) for p, q in zip(ref, rows))
        missing = srv.missing_proof(arm)
        line = "%s %-9s KL mean %.6f median %.6f max %.6f, same first token %d of %d, bit-equal %d%s" % (
            a.item, name, k.mean(), np.median(k), k.max(), top, len(k), sum(np.array_equal(p, q) for p, q in zip(ref, rows)),
            "  NO PROOF of %s" % missing if missing else "")
        print(line, flush=True)
        with open(pathlib.Path(a.out) / "kl.txt", "a") as f:
            f.write(line + "\n")


def ink_run(a, tag, env, extra):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    e = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    p = subprocess.run([a.exe, "--native", a.config, "--draft", "off"] + extra, env=dict(e, **env), capture_output=True, text=True, timeout=3600)
    text = p.stdout + p.stderr
    (out / (tag + ".log")).write_text(text)
    if p.returncode:
        raise SystemExit("%s ended with %d, see %s" % (a.exe, p.returncode, out / (tag + ".log")))
    return p.stdout, text


def inkparity(a):
    ref, bad = {}, 0
    for i, bits in enumerate(("0", "0", "1", "2", "4", "8", "16", "31")):
        env = {"STRATA_INK_DEC_FUSE": bits, "STRATA_INK_HASH": "1"}
        for probe, extra in (("generate", ["--max-context", "8192", "--gen", "64", "--temp", "0"]),
                             ("context", ["--bench", "--max-context", "8192", "--prompt-len", "3000", "--gen", "24"])):
            out, text = ink_run(a, "parity-%d-%s-%s" % (i, bits, probe), env, extra)
            got = (re.findall(r"^\[HASH\].*$", text, re.M), out if probe == "generate" else None)
            if not got[0]:
                raise SystemExit("the engine printed no [HASH] line")
            if i == 0:
                ref[probe] = got
                continue
            proof = bits == "0" or "STRATA_INK_DEC_FUSE=%s:" % bits in text
            ok = got == ref[probe] and proof
            bad += not ok
            print("bits %-2s %-8s %s (%d hashes)%s" % (bits, probe, "same bits" if got == ref[probe] else "DIFFERENT", len(got[0]), "" if proof else "  NO PROOF"), flush=True)
    print("parity: %s" % ("ok" if not bad else "%d probes FAILED" % bad))
    sys.exit(bad != 0)


def inkspeed(a):
    for n in (4096, 32768):
        res = {"0": [], "31": []}
        for i, bits in enumerate(("0", "0", "31", "31", "0")):
            _, text = ink_run(a, "speed-%d-%d-%s" % (n, i, bits), {"STRATA_INK_DEC_FUSE": bits}, ["--bench", "--prompt-len", str(n), "--gen", "256"])
            m = re.search(r"prefill=([\d.]+).*?decode=([\d.]+)", text)
            if i:   # the first run fills the page cache
                res[bits].append((float(m[1]), float(m[2])))
        mean = {b: [statistics.mean(x) for x in zip(*v)] for b, v in res.items()}
        print("%6d tokens: decode off %s, fused %s: %+.1f %%; prompt %+.1f %%" % (
            n, [d for _, d in res["0"]], [d for _, d in res["31"]], 100 * (mean["31"][1] / mean["0"][1] - 1), 100 * (mean["31"][0] / mean["0"][0] - 1)), flush=True)


def unit(a):
    sys.exit(subprocess.run(["ctest", "--test-dir", a.config, "-R", UNIT, "--output-on-failure"]).returncode)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("speed", speed), ("kl", kl), ("inkparity", inkparity), ("inkspeed", inkspeed), ("unit", unit), ("report", report)):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        if name in ("speed", "kl"):
            s.add_argument("item", choices=sorted(ITEMS))
        if name != "report":
            s.add_argument("config")
        if name != "unit":
            s.add_argument("out")
        if name not in ("unit", "report"):
            s.add_argument("--exe", required=True)
        s.add_argument("--port", type=int, default=11440)
        s.add_argument("--arms", default="", help="speed: only these arms (and off)")
        s.add_argument("--env", action="append", default=[], help="NAME=value for the engine of every arm")
        s.add_argument("--server-env", action="append", default=[], help="NAME=value for the server process")
        s.add_argument("--start-timeout", type=int, default=1800)
        s.add_argument("--dump-dir", default="/dev/shm", help="kl: where the logits are written; about 25 MB a prompt")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
