#!/usr/bin/env python3
"""E3 / E5: the CPU expert deferral, the draft-row cap and the CPU pool's small-call switches against the plain engine.

    PY=a Python with the server's packages
    $PY pancake-docs/scripts/e3_e5_ab.py smoke  CONFIG.json OUTDIR --exe ENGINE        first: does it run, are the values finite
    $PY pancake-docs/scripts/e3_e5_ab.py speed  CONFIG.json OUTDIR --exe ENGINE --group defer|pool
    $PY pancake-docs/scripts/e3_e5_ab.py report OUTDIR
    $PY pancake-docs/scripts/e3_e5_ab.py ids    TOKENIZER_DIR OUT.txt FILE...          token ids of real text, for e6a_prefill_cpu_share.py

CONFIG.json is a server configuration (exe, args, env, lib_dirs, tokenizer ...) of a model with experts on the CPU and the MTP drafter
(--mtp, --spec): the deferral declines the DFlash 2 drafter.  --exe replaces its engine; the server is the one of this checkout.

smoke   four starts: the check mode, the deferral, the deferral with the cap, all with STRATA_VERIFY_DEFER_CHECK=1, and both pool switches.
        Each must answer three prompts, log its proof line and no non-finite value.  Exit 1 when one does not.
speed   every arm is started twice, in the order A B C .. C B A.  A start answers the four prompts twice: the first pass is thrown away,
        the second counts, so an arm has 2 counted runs of each prompt.  Temperature 0, thinking off, 600 tokens.
        The expert profile is copied for each start, so that every start begins from the same one.

Proof lines (the report says NO PROOF when one is missing, and then the arm's times mean nothing):
    deferral   "capturing the N-token window ..., deferred"
    cap        "STRATA_VERIFY_ECAP: N draft-only CPU experts skipped"
    small calls, one batch for Q2_0 down rows: the counters of STRATA_DIAG_POOL=1 (small_calls, phases per call); the pool group sets it in
    every arm, the base too.

The deferral and the cap change the answers.  A gain there counts only after the quality gate (terminal/tools/force_check.py).
The pool switches do not change the bits of a CPU expert, so they need no gate.
Nothing else may run on the GPU or the CPU.  The script starts and stops only its own server.
"""
import argparse, json, os, pathlib, re, shutil, statistics, subprocess, sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
TERMINAL = ROOT / "terminal"

D, C, F = "STRATA_VERIFY_DEFER_CPU", "STRATA_VERIFY_ECAP", "STRATA_VERIFY_DEFER_CHECK"
GROUPS = {
    "defer": {
        "base": {},
        "defer": {D: "1"},
        "defer-top2": {D: "1", D + "_TOP": "2", D + "_FOLD": "1"},
        "ecap1": {C: "1"},
        "defer+ecap1": {D: "1", C: "1"},
    },
    "pool": {
        "base": {},
        "small1": {"STRATA_POOL_SMALL_N": "1"},
        "small2": {"STRATA_POOL_SMALL_N": "2"},
        "depq2": {"STRATA_POOL_DEP_Q2": "1"},
        "small2+depq2": {"STRATA_POOL_SMALL_N": "2", "STRATA_POOL_DEP_Q2": "1"},
    },
}
SMOKE = {
    "check": {D: "check", F: "1"},
    "defer": {D: "1", F: "1"},
    "defer+ecap1": {D: "1", F: "1", C: "1"},
    "small2+depq2": {"STRATA_POOL_SMALL_N": "2", "STRATA_POOL_DEP_Q2": "1", "STRATA_DIAG_POOL": "1"},
}
NON_FINITE = re.compile(r"NON-FINITE in the late fold|non-finite logits")   # the finite check's line, the engine's own guard


def prompts():
    src = (TERMINAL / "tools" / "force_check.py").read_text(encoding="utf-8")
    cut = src[src.index("def check(stock"):src.index("def cmd_check")]
    return {
        "edit": "Here is a Python file. Return the whole file unchanged except that the function binom_tail_ge must be renamed to "
                "binomial_tail.\n\n```python\n" + cut + "\n```",
        "code": "Write a Python class implementing an LRU cache with TTL expiry, with type hints, docstrings and unit tests.",
        "explain": "Explain step by step how a B-tree insert with node splitting works, with an example.",
        "list": "List 60 common Linux commands, each with one line saying what it does.",
    }


class Server:
    def __init__(self, a, env, tag):
        self.a, self.url = a, "http://127.0.0.1:%d" % a.port
        try:
            urllib.request.urlopen(self.url + "/v1/models", timeout=2)
            raise SystemExit("port %d answers already: another server runs there" % a.port)
        except (urllib.error.URLError, OSError):
            pass
        out = pathlib.Path(a.out).resolve()
        cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8-sig"))
        cfg["exe"] = str(pathlib.Path(a.exe).resolve()) if a.exe else cfg["exe"]
        cfg["cwd"] = str(TERMINAL)
        self.log = out / (tag + ".engine.log")
        cfg["log"] = str(self.log)
        args = list(cfg["args"])
        if "--expert-profile" in args:
            i = args.index("--expert-profile") + 1
            shutil.copyfile(args[i], out / (tag + ".profile.bin"))
            args[i] = str(out / (tag + ".profile.bin"))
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

    def wait(self):
        end = time.time() + self.a.start_timeout
        while time.time() < end:
            if self.p.poll() is not None:
                raise RuntimeError("the server ended, see %s" % self.slog.name)
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=3)
                return
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        raise RuntimeError("no answer after %d s, see %s" % (self.a.start_timeout, self.slog.name))

    def ask(self, text, n):
        body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": n,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                   {"Content-Type": "application/json"}), timeout=1800))
        return r["choices"][0]["message"].get("content") or "", r.get("timings") or {}

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()   # the server ends its engine, which prints its last counters
            try:
                self.p.wait(180)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.slog.close()


def proof(log, env):
    """what the engine log says about the switches of this start -> (dict, [what is missing])"""
    text = log.read_text(errors="replace") if log.exists() else ""
    got, missing = {}, []
    got["non_finite"] = len(NON_FINITE.findall(text))
    if env.get(D) in ("1", "check"):
        want = "deferral check" if env[D] == "check" else "deferred"
        got["windows"] = sorted({int(m) for m in re.findall(r"capturing the (\d+)-token window[^\n]*, %s" % want, text)})
        got["declined"] = re.findall(r"window runs without deferral \(([^\n]*)\)", text)
        if not got["windows"]:
            missing.append("no window was captured with the deferral")
    if C in env:
        m = re.findall(r"STRATA_VERIFY_ECAP: (\d+) draft-only CPU experts skipped", text)
        got["ecap_skipped"] = int(m[-1]) if m else 0
        if not m:
            missing.append("the cap skipped nothing")
    m = re.findall(r"diag-pool \((?:end|running)\): calls (\d+) batches \d+ phases (\d+) experts (\d+) .*?quant_ms ([\d.]+) worker_busy_ms ([\d.]+) "
                   r"worker_wake_ms ([\d.]+) .*?small_calls (\d+)", text)
    if m:
        calls, phases, experts, quant, busy, wake, small = m[-1]
        got["pool"] = {"calls": int(calls), "phases_per_call": round(int(phases) / max(1, int(calls)), 3),
                       "experts_per_call": round(int(experts) / max(1, int(calls)), 2), "quant_ms": float(quant), "busy_ms": float(busy),
                       "wake_ms": float(wake), "small_calls": int(small)}
    if "STRATA_POOL_SMALL_N" in env:
        if re.search(r"STRATA_POOL_SMALL_N off", text):
            missing.append("STRATA_POOL_SMALL_N is off (see the log)")
        elif m and got["pool"]["small_calls"] == 0:
            missing.append("no small call")
    if env.get("STRATA_DIAG_POOL") == "1" and not m:
        missing.append("no diag-pool line")
    return got, missing


def smoke(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P, bad = prompts(), 0
    for name, env in SMOKE.items():
        s, why = Server(a, env, "smoke-" + name), []
        try:
            s.wait()
            for k in ("code", "edit", "list"):
                text, t = s.ask(P[k], 300)
                (out / ("smoke-%s-%s.txt" % (name, k))).write_text(text)
                if len(text) < 200 or len(set(text.split())) < 20:
                    why.append("%s: a short or repeating answer (%d characters)" % (k, len(text)))
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            why.append(str(e)[:300])
        finally:
            s.close()
        got, missing = proof(s.log, env)
        why += missing
        if got["non_finite"]:
            why.append("%d non-finite reports" % got["non_finite"])
        bad += bool(why)
        print("%-13s %s  %s" % (name, "ok" if not why else "FAIL: " + "; ".join(why), json.dumps(got)), flush=True)
        time.sleep(a.pause)
    print("Read the smoke-*.txt answers too: they must be sensible text.")
    return 1 if bad else 0


def speed(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = out / ("speed-%s.jsonl" % a.group)
    if runs.exists():
        raise SystemExit("%s exists already: give a new folder" % runs)
    arms = GROUPS[a.group]
    if a.arms:
        arms = {k: arms[k] for k in a.arms.split(",")}
    P, order = prompts(), list(arms)
    with open(runs, "w") as sink:
        for i, name in enumerate(order + order[::-1]):
            env = dict(arms[name], **({"STRATA_DIAG_POOL": "1"} if a.group == "pool" else {}))
            tag, rows, error = "%s-%d-%s" % (a.group, i, name), [], None
            s = Server(a, env, tag)
            try:
                s.wait()
                for counted in (False, True):
                    for k, p in P.items():
                        text, t = s.ask(p, a.tokens)
                        rows.append({"prompt": k, "counted": counted, "tok_s": t.get("predicted_per_second"), "n": t.get("predicted_n"),
                                     "drafted": t.get("draft_n"), "accepted": t.get("draft_n_accepted")})
                        (out / ("%s-%s-%d.txt" % (tag, k, counted))).write_text(text)
            except (RuntimeError, OSError, KeyError, ValueError) as e:
                error = str(e)[:300]
            finally:
                s.close()
            got, missing = proof(s.log, env)
            sink.write(json.dumps({"group": a.group, "start": i, "arm": name, "env": env, "rows": rows, "proof": got, "missing": missing,
                                   "error": error, "load": os.getloadavg()[0]}) + "\n")
            sink.flush()
            print("start %d %-13s %s" % (i, name, error or "  ".join("%s %.1f" % (r["prompt"], r["tok_s"] or 0) for r in rows if r["counted"])),
                  flush=True)
            time.sleep(a.pause)
    return report(a)


def report(a):
    out, rc = pathlib.Path(a.out), 0
    for runs in sorted(out.glob("speed-*.jsonl")):
        starts = [json.loads(l) for l in open(runs)]
        arms = list(dict.fromkeys(s["arm"] for s in starts))
        names = list(prompts())
        val = {(s["arm"], r["prompt"]): [] for s in starts for r in s["rows"]}
        acc = {}
        for s in starts:
            for r in s["rows"]:
                if r["counted"] and r["tok_s"]:
                    val[s["arm"], r["prompt"]].append(r["tok_s"])
                    if r.get("drafted"):
                        acc.setdefault(s["arm"], []).append((r["accepted"] or 0, r["drafted"]))
        print("\n%s: decode tok/s, the two counted runs (mean against base)" % runs.stem)
        for arm in arms:
            cells, ratios = [], []
            for k in names:
                v, b = val.get((arm, k), []), val.get(("base", k), [])
                if not v:
                    cells.append("%s -" % k)
                    continue
                r = statistics.mean(v) / statistics.mean(b) if b else None
                ratios += [r] if r else []
                clear = b and (min(v) > max(b) or max(v) < min(b))
                cells.append("%s %s (%s%s)" % (k, "/".join("%.1f" % x for x in v), "%+.1f%%" % (100 * (r - 1)) if r else "?", "" if clear or arm == "base" else " ~"))
            geo = 100 * (statistics.geometric_mean(ratios) - 1) if ratios else 0
            ac = acc.get(arm)
            print("  %-13s all %+5.1f%%  %s%s" % (arm, geo, "  ".join(cells),
                                                "  drafts accepted %.0f%%" % (100 * sum(x for x, _ in ac) / sum(y for _, y in ac)) if ac else ""))
        for s in starts:
            if s["error"] or s["missing"] or s["proof"].get("non_finite"):
                rc = 1
                print("  start %d %s: %s" % (s["start"], s["arm"], "ERROR " + s["error"] if s["error"] else
                                            "NO PROOF: " + "; ".join(s["missing"]) if s["missing"] else "NON-FINITE values"))
            print("  start %d %-13s %s" % (s["start"], s["arm"], json.dumps(s["proof"])))
    print("\n~ = the two runs of the arm and of the base overlap: no difference shown.")
    return rc


def ids(a):
    sys.path.insert(0, str(TERMINAL / "tools"))
    from strata_tokenizer import Tokenizer
    d = pathlib.Path(a.tokenizer)   # a pack's tokenizer folder, as strata_tokenizer.extract_dir writes it
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tok = Tokenizer(sorted(vocab, key=vocab.get), (d / "merges.txt").read_text(encoding="utf-8").split("\n"),
                    json.loads((d / "token_type.json").read_text()), json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))["pre"])
    got = []
    for f in a.files:
        got += tok.encode(pathlib.Path(f).read_text(encoding="utf-8", errors="replace"))
        if len(got) >= a.max:
            break
    pathlib.Path(a.out).write_text(",".join(map(str, got[:a.max])) + "\n")
    print("%d token ids in %s" % (min(len(got), a.max), a.out))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "speed"):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.add_argument("out")
        p.add_argument("--exe", help="the engine to test (default: the configuration's)")
        p.add_argument("--port", type=int, default=11440)
        p.add_argument("--env", action="append", default=[], metavar="K=V", help="an engine variable for every arm")
        p.add_argument("--server-env", action="append", default=[], metavar="K=V", help="a variable of the server process")
        p.add_argument("--start-timeout", type=int, default=900)
        p.add_argument("--pause", type=float, default=10.0, help="seconds between two starts")
        if name == "speed":
            p.add_argument("--group", choices=list(GROUPS), required=True)
            p.add_argument("--arms", help="only these, comma separated, base first")
            p.add_argument("--tokens", type=int, default=600)
    p = sub.add_parser("report")
    p.add_argument("out")
    p = sub.add_parser("ids")
    p.add_argument("tokenizer")
    p.add_argument("out")
    p.add_argument("files", nargs="+")
    p.add_argument("--max", type=int, default=100000)
    a = ap.parse_args()
    return {"smoke": smoke, "speed": speed, "report": report, "ids": ids}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
