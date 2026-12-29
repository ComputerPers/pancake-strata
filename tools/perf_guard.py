#!/usr/bin/env python3
"""The performance guard: does this build still have the speed, the memory use and the replies of the last accepted one?

    python tools/perf_guard.py check                                 # no GPU: every feature of the ledger is still in the tree
    python tools/perf_guard.py run --model NAME --exe build/strata   # check, measure, compare with the baseline; also for another checkout's engine
    python tools/perf_guard.py compare RESULT [RESULT ...]           # compare again; several results of one binary are pooled
    python tools/perf_guard.py baseline RESULT --why "port 0.2.45"   # accept a result as the new baseline
    python tools/perf_guard.py ledger                                # the features, their gains and the cases that protect them

Exit code: 0 pass; 1 a loss, a changed reply or a lost feature; 2 no verdict (no baseline, another machine or driver, a busy machine,
starts that disagree). A port is merged on 0 only. NAME comes from bench/guard/local.json, which is not tracked (bench/guard/local.example.json).
The cases, the limits and the ledger are in bench/guard/; bench/guard/README.md says how to keep them.

Reuses terminal/tools/strata_bench.py (requests, timings, machine facts) and tools/settings_register.py (what the engine reads).
Only the standard library is used; the server needs the Python environment of terminal/setup.py (`python` in local.json).
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_guard_core as core                                      # noqa: E402

ROOT = core.ROOT
TERMINAL = ROOT / "terminal"
LOCAL = core.GUARD / "local.json"
RESULTS = core.GUARD / "results"


class Stop(Exception):
    """The run cannot go on: (exit code, text)."""


def bench():
    """terminal/tools/strata_bench.py, imported when a run needs it."""
    for p in (TERMINAL, TERMINAL / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import strata_bench
    return strata_bench


# ------------------------------------------------------------------------------------------------ what the machine does during a run
class Machine:
    """Readings from /proc and /sys (Linux). Anything that cannot be read is None and is reported as not read."""

    def __init__(self, proc: str = "/proc", sys_: str = "/sys", gpu=None):
        self.proc, self.sys, self.gpu = Path(proc), Path(sys_), gpu
        self.max_mhz = max(filter(None, (self._int(p) for p in self.sys.glob("devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq"))), default=0) / 1000 or None
        self.clock_files = {int(p.parent.parent.name[3:]): p for p in self.sys.glob("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")}
        self.gpu_dev = Path(gpu.dev) if getattr(gpu, "dev", None) else None      # amdgpu's folder of the card; None for any other driver
        self.gpu_pdev = os.path.basename(os.path.realpath(self.gpu_dev)) if self.gpu_dev else None
        self.kfd_id = self._kfd_id() if self.gpu_dev else None
        self.cpu_temp = next((h / "temp1_input" for h in sorted(self.sys.glob("class/hwmon/hwmon*")) if self._text(h / "name") in ("k10temp", "coretemp", "zenpower")), None)

    @staticmethod
    def _text(p) -> str | None:
        try:
            return Path(p).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None

    def _int(self, p) -> int | None:
        try:
            return int(self._text(p) or "")
        except ValueError:
            return None

    def governor(self) -> str | None:
        return self._text(self.sys / "devices/system/cpu/cpu0/cpufreq/scaling_governor")

    def cpu_times(self) -> dict:
        """cpu number (or "all") -> (busy, total) in clock ticks."""
        out = {}
        for line in (self._text(self.proc / "stat") or "").splitlines():
            f = line.split()
            if f and f[0].startswith("cpu"):
                v = [int(x) for x in f[1:9]]                         # user nice system idle iowait irq softirq steal
                out["all" if f[0] == "cpu" else int(f[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
        return out

    def clocks(self) -> dict:
        """cpu number -> MHz now. An idle core reports the CPU's lowest clock, so the caller looks at busy cores only."""
        out = {}
        for cpu, p in self.clock_files.items():
            v = self._int(p)
            if v:
                out[cpu] = v / 1000
        return out

    def tree(self, roots) -> tuple[int, int, set]:
        """(CPU ticks, private and shared memory in MiB, process ids) of these processes and everything they started."""
        parent, ticks = {}, {}
        for d in self.proc.iterdir():
            if d.name.isdigit():
                s = self._text(d / "stat")
                if s:
                    f = s[s.rfind(")") + 2:].split()
                    parent[int(d.name)], ticks[int(d.name)] = int(f[1]), int(f[11]) + int(f[12])
        own, grew = set(roots), True
        while grew:
            more = {p for p, pp in parent.items() if pp in own} - own
            own |= more
            grew = bool(more)
        kib = 0
        for p in own:
            for line in (self._text(self.proc / str(p) / "status") or "").splitlines():
                if line.startswith(("RssAnon:", "RssShmem:")):       # not RssFile: how much of the pack is cached is the kernel's choice
                    kib += int(line.split()[1])
        return sum(ticks.get(p, 0) for p in own), kib // 1024, own

    def swapped_pages(self) -> int:
        return sum(int(x.split()[1]) for x in (self._text(self.proc / "vmstat") or "").splitlines() if x.startswith(("pswpin ", "pswpout ")))

    def gpu_now(self) -> dict:
        try:
            r = self.gpu.read() if self.gpu is not None and self.gpu.ok() else {}
        except Exception:                                            # noqa: BLE001 - a reading must not end a run
            r = {}
        used = r.get("mem_used")
        return {"vram_mib": None if used is None else used >> 20, "gpu_pct": r.get("util"), "gpu_temp": r.get("temp"), "gpu_w": r.get("power"),
                "gpu_cap_w": r.get("power_limit"), "gpu_mhz": self._gpu_mhz()}

    def _gpu_mhz(self) -> float | None:
        v = next((self._int(p) for p in sorted(self.gpu_dev.glob("hwmon/hwmon*/freq1_input"))), None) if self.gpu_dev else None
        return v / 1e6 if v else None                                # 0: the card is asleep between two kernels

    def gpu_perf_level(self) -> str | None:
        return self._text(self.gpu_dev / "power_dpm_force_performance_level") if self.gpu_dev else None

    def _kfd_id(self) -> str | None:
        """The number under which the compute driver lists this card (/sys/class/kfd/kfd/proc/PID/vram_NUMBER)."""
        minor = re.search(r"renderD(\d+)", str(self.gpu_dev))
        for node in self.sys.glob("class/kfd/kfd/topology/nodes/*"):
            if minor and re.search(rf"^drm_render_minor {minor[1]}$", self._text(node / "properties") or "", re.M):
                return self._text(node / "gpu_id")
        return None

    def gpu_clients(self, own: set) -> tuple[float | None, dict]:
        """(VRAM in MiB of our own processes, {client: ns of work on the card} of all others). Only with amdgpu, from /proc/PID/fdinfo and the
        compute driver's list. The work of other users' programs cannot be read; their memory still shows in the total of the card."""
        if not self.gpu_pdev:
            return None, {}
        mine, others = {}, {}
        for d in self.proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                fds = [f for f in os.listdir(d / "fd") if os.readlink(d / "fd" / f).startswith("/dev/dri/")]
            except OSError:                                          # another user's process, or one that has just ended
                continue
            for f in fds:
                info = dict(x.split(":", 1) for x in (self._text(d / "fdinfo" / f) or "").splitlines() if ":" in x)
                if (info.get("drm-pdev") or "").strip() != self.gpu_pdev:
                    continue
                client = (info.get("drm-client-id") or "").strip()
                if int(d.name) in own:
                    mine[client] = int((info.get("drm-memory-vram") or "0").split()[0]) / 1024
                else:
                    others[client] = sum(int(v.split()[0]) for k, v in info.items() if k.startswith("drm-engine-") and v.strip().endswith("ns"))
        kfd = [v for p in own if (v := self._int(self.sys / "class/kfd/kfd/proc" / str(p) / f"vram_{self.kfd_id}")) is not None]
        vram = max(sum(mine.values()), sum(kfd) / 2 ** 20)
        return vram or None, {c: v for c, v in others.items() if c not in mine}

    def cpu_busy_pct(self, seconds: float = 2.0) -> float | None:
        a = self.cpu_times().get("all")
        time.sleep(seconds)
        b = self.cpu_times().get("all")
        return None if not a or not b or b[1] <= a[1] else 100 * (b[0] - a[0]) / (b[1] - a[1])


class Monitor(threading.Thread):
    """Samples the machine about once a second; `label` names the case that runs."""

    def __init__(self, machine: Machine, pid: int, policy: dict, period: float = 1.0):
        super().__init__(daemon=True)
        self.m, self.roots, self.policy, self.period = machine, (pid, os.getpid()), policy, period
        self.label, self.samples, self._end = None, [], threading.Event()

    def run(self):
        cpu, (own, _, pids) = self.m.cpu_times(), self.m.tree(self.roots)
        work, t = self.m.gpu_clients(pids)[1], time.monotonic()
        while not self._end.is_set():
            label, clocks = self.label, {}
            for _ in range(4):                                       # the highest of four readings: a core that sleeps for a moment reads as the lowest clock
                if self._end.wait(self.period / 4):
                    break
                for c, mhz in self.m.clocks().items():
                    clocks[c] = max(mhz, clocks.get(c, 0))
            cpu2, (own2, ram, pids) = self.m.cpu_times(), self.m.tree(self.roots)
            gpu, (own_vram, work2), t2 = self.m.gpu_now(), self.m.gpu_clients(pids), time.monotonic()
            self.samples.append({"label": label if label == self.label else None, "ram_mib": ram, **self._cpu(cpu, cpu2, own, own2, clocks), **gpu,
                                 "own_vram_mib": own_vram, "foreign_vram_mib": None if None in (own_vram, gpu["vram_mib"]) else gpu["vram_mib"] - own_vram,
                                 "foreign_gpu_pct": sum(max(0, v - work.get(c, v)) for c, v in work2.items()) / 1e7 / (t2 - t) if self.m.gpu_pdev else None,
                                 "cpu_temp": (self.m._int(self.m.cpu_temp) or 0) / 1000 or None if self.m.cpu_temp else None})
            cpu, own, work, t = cpu2, own2, work2, t2

    def _cpu(self, a: dict, b: dict, own_a: int, own_b: int, clocks: dict) -> dict:
        share = {c: (b[c][0] - a[c][0]) / (b[c][1] - a[c][1]) for c in b if c in a and b[c][1] > a[c][1]}
        cores = [c for c in share if c != "all"]
        busy = [clocks[c] for c in cores if share[c] * 100 >= self.policy["busy_core_pct"] and c in clocks]
        ticks = (b["all"][1] - a["all"][1]) / len(cores) if cores and "all" in a and "all" in b else 0
        foreign = (b["all"][0] - a["all"][0] - max(0, own_b - own_a)) / ticks if ticks > 0 else None
        return {"busy_cores": len(busy), "clock_mhz": statistics.median(busy) if busy else None,
                "foreign_cores": None if foreign is None else max(0.0, foreign)}

    def stop(self):
        self._end.set()
        self.join(10)


def summarize(samples: list[dict], cases: list[str]) -> dict:
    """The samples of the measured passes: peaks of the start, and the clock per case."""
    def col(rows, k):
        return [r[k] for r in rows if r.get(k) is not None]
    inside = [s for s in samples if s["label"]]
    out = {"samples": len(inside), "per_case": {}}
    for k, name in (("vram_mib", "vram_peak_mib"), ("own_vram_mib", "own_vram_peak_mib"), ("ram_mib", "ram_peak_mib"), ("gpu_temp", "gpu_temp_max"), ("gpu_w", "gpu_w_max"), ("cpu_temp", "cpu_temp_max")):
        v = col(inside, k)
        out[name] = round(max(v), 1) if v else None
    f = col(inside, "foreign_cores")
    out["foreign_cores"] = round(statistics.median(f), 2) if f else None
    v, w, caps = col(inside, "foreign_vram_mib"), col(inside, "foreign_gpu_pct"), col(inside, "gpu_cap_w")
    # the second highest: the card and our processes are not read at the same instant, so one sample can be off while the engine allocates
    out["foreign_vram_mib"] = [round(min(v)), round(sorted(v)[-2])] if len(v) > 1 else None
    out["foreign_gpu_pct"] = round(statistics.fmean(w), 1) if w else None
    out["gpu_cap_w"] = [min(caps), max(caps)] if caps else None
    for c in cases:
        rows = [s for s in inside if s["label"] == c]
        clock = col(rows, "clock_mhz")
        gpu, mhz = col(rows, "gpu_pct"), col(rows, "gpu_mhz")
        out["per_case"][c] = {"clock_mhz": round(statistics.median(clock)) if clock else None, "clock_samples": len(clock),
                              "busy_cores": max(col(rows, "busy_cores"), default=0), "gpu_pct": round(statistics.median(gpu)) if gpu else None,
                              "gpu_mhz": round(statistics.median(mhz)) if mhz else None}
    return out


def machine_flags(summary: dict, policy: dict, max_mhz: float | None, swap_mib: float, start: int, vram_before: float | None = None, cap_w: float | None = None) -> list[dict]:
    """`vram_before`: VRAM in use before the engine started; `cap_w`: the power limit of the card at the beginning of the run."""
    flags = []
    gpu = []
    if summary["foreign_vram_mib"]:
        low, high = summary["foreign_vram_mib"]
        if high - low > policy["foreign_vram_mib"]:
            gpu.append(f"the VRAM of other programs grew from {low} to {high} MiB")
        elif vram_before is not None and high - vram_before > policy["foreign_vram_start_mib"]:
            gpu.append(f"other programs had {vram_before:.0f} MiB of VRAM before the start and {high} MiB during the run")
    if summary["foreign_gpu_pct"] is not None and summary["foreign_gpu_pct"] > policy["foreign_gpu_pct"]:
        gpu.append(f"other programs kept the card busy for {summary['foreign_gpu_pct']} % of the time")
    if gpu:
        flags.append({"kind": "foreign-gpu", "detail": f"start {start}: " + "; ".join(gpu)})
    if summary["gpu_cap_w"] and set(summary["gpu_cap_w"]) != {cap_w if cap_w is not None else summary["gpu_cap_w"][0]}:
        flags.append({"kind": "gpu-power-limit", "detail": f"start {start}: the power limit of the card changed during the run ({cap_w} W at the beginning, then {summary['gpu_cap_w']})"})
    if max_mhz:
        low = {c: v for c, v in summary["per_case"].items()
               if v["clock_mhz"] and v["clock_samples"] >= 2 and v["clock_mhz"] < max_mhz * policy["low_clock_pct"] / 100}
        if low:
            flags.append({"kind": "low-clock", "detail": f"start {start}: the busy cores ran at " + ", ".join(
                f"{v['clock_mhz']} MHz in {c} ({v['busy_cores']} busy)" for c, v in low.items()) + f" of {max_mhz:.0f} MHz: check power limit, cooling and governor"})
    if summary["foreign_cores"] is not None and summary["foreign_cores"] > policy["foreign_cores"]:
        flags.append({"kind": "foreign-cpu", "detail": f"start {start}: other programs used {summary['foreign_cores']} cores"})
    if swap_mib > policy["swap_mib"]:
        flags.append({"kind": "swap", "detail": f"start {start}: {swap_mib:.0f} MiB were swapped"})
    return flags


def not_quiet(machine: Machine, policy: dict) -> list[str]:
    """Why a measurement should not start now."""
    out, cpu, g = [], machine.cpu_busy_pct(), machine.gpu_now()
    if g["vram_mib"] is not None and g["vram_mib"] > policy["gpu_before_mib"]:
        out.append(f"{g['vram_mib']} MiB of VRAM are in use (limit {policy['gpu_before_mib']}): another engine or program is on the GPU")
    if g["gpu_pct"] is not None and g["gpu_pct"] > policy["gpu_before_pct"]:
        out.append(f"the GPU is {g['gpu_pct']} % busy")
    if cpu is not None and cpu > policy["cpu_before_pct"]:
        out.append(f"the CPU is {cpu:.0f} % busy")
    return out


# ------------------------------------------------------------------------------------------------ one pass over the cases
def run_pass(ask, cases: dict, n: int, label=lambda c: None) -> dict:
    """Every case once, in the fixed order. `ask(messages, max_tokens)` -> (digest, text)."""
    out = {}
    for c in cases["cases"]:
        label(c["id"])
        if c.get("turns"):
            out[c["id"]] = run_conversation(ask, cases, c, n)
        else:
            d, text = ask([{"role": "user", "content": core.prompt_text(c["prompt"], cases, f"{c['id']} {n}")}], c["max_tokens"])
            out[c["id"]] = record(c["id"], d, [text])
    label(None)
    return out


def run_conversation(ask, cases: dict, c: dict, n: int) -> dict:
    """A conversation whose last turn is measured. Before it another conversation uses the engine, as the title request or a second agent
    does, so the first one must come back from the conversation cache."""
    messages, texts, d = [], [], None
    for i, turn in enumerate(c["turns"]):
        last = i == len(c["turns"]) - 1
        if last and c.get("interleave"):
            other = c["interleave"]
            record(c["id"], ask([{"role": "user", "content": core.prompt_text(other["prompt"], cases, f"{c['id']} side {n}")}], other["max_tokens"])[0], [])
        messages.append({"role": "user", "content": core.prompt_text(turn["prompt"], cases, "" if i else f"{c['id']} {n}")})
        d, text = ask(messages, turn["max_tokens"])
        record(c["id"], d, [])
        texts.append(text)
        messages.append({"role": "assistant", "content": text})
    return record(c["id"], d, texts)


def record(case: str, d: dict, texts: list[str]) -> dict:
    if not d["ok"]:
        raise Stop(core.FAIL, f"{case}: the request failed: {d['err'] or 'no token came'}")
    n, reused = d["prompt_tokens"], d["reused_tokens"]
    return {"decode_tps": d["decode_tps"], "prompt_tps": d["prompt_tps"], "ttft_s": d["ttft_s"], "reused_pct": round(100 * (reused or 0) / n, 2) if n else None,
            "prompt_tokens": n, "reused_tokens": reused, "generated_tokens": d["generated_tokens"], "drafts_offered": d["drafts_offered"],
            "drafts_accepted": d["drafts_accepted"], "hash": core.text_hash("\0".join(texts))}


def cached_flags(passes: list[dict], cases: dict, limit: int, start: int) -> list[dict]:
    """A cold case that was answered from the conversation cache measures nothing."""
    cold = [c["id"] for c in cases["cases"] if not c.get("turns")]
    bad = [f"{c} pass {p['pass']} ({p['cases'][c]['reused_tokens']} tokens)" for p in passes for c in cold if (p["cases"][c]["reused_tokens"] or 0) > limit]
    return [{"kind": "cached", "detail": f"start {start}: a cold case came from the conversation cache: " + ", ".join(bad)}] if bad else []


# ------------------------------------------------------------------------------------------------ the engine under test
def local_config(path: Path, model: str | None, config: str | None) -> tuple[dict, str, Path]:
    local = core.load_json(path) if path.is_file() else {}
    if config:
        return local, model or core.slug(Path(config).stem), Path(config).expanduser().resolve()
    models = local.get("models") or {}
    if not models:
        raise Stop(core.NO_VERDICT, f"no model is set up: copy bench/guard/local.example.json to {path.name} beside it and fill it in, or give --config FILE")
    if model is None and len(models) == 1:
        model = next(iter(models))
    if model not in models:
        raise Stop(core.NO_VERDICT, f"--model must be one of: {', '.join(models)}")
    entry = models[model]
    return {**local, "env": {**(local.get("env") or {}), **(entry.get("env") or {})}, "exe": entry.get("exe")}, model, Path(entry["config"]).expanduser().resolve()


def edit_config(cfg: dict, exe: str | None, sets: list[str], unsets: list[str], log: Path, port: int) -> dict:
    """The config of the run: a copy with the binary, the log and the port of this run, and the --set / --unset changes. A name that begins
    with -- is an engine argument, any other an environment variable."""
    cfg = json.loads(json.dumps(cfg))
    args, env = [str(a) for a in cfg.get("args") or []], dict(cfg.get("env") or {})

    def drop(flag):
        while flag in args:
            i = args.index(flag)
            del args[i:i + (2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1)]
    for s in sets:
        name, eq, value = s.partition("=")
        if name.startswith("--"):
            drop(name)
            args += [name, value] if eq else [name]
        elif eq:
            env[name] = value
        else:
            raise Stop(core.NO_VERDICT, f"--set {s}: write NAME=VALUE")
    for name in unsets:
        drop(name)
        env.pop(name, None)
    drop("--expert-profile-save")                                    # the short prompts of a benchmark must not replace the calibrated profile
    cfg.update({"args": args, "env": env, "log": str(log), "port": port, "host": "127.0.0.1"})
    if exe:
        cfg["exe"] = str(Path(exe).expanduser().resolve())
    if not Path(cfg.get("exe") or "").is_file():
        raise Stop(core.NO_VERDICT, f"there is no engine at {cfg.get('exe')}")
    return cfg


def server_env(local: dict) -> dict:
    """The environment of the server: STRATA_* names left over in the shell would change the engine unseen, so only the config and local.json set them."""
    return {**{k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}, **(local.get("env") or {}), "PYTHONDONTWRITEBYTECODE": "1"}


def built_from(exe: str) -> Path | None:
    """The source tree of an engine: what its CMake build folder says, else the checkout that the file lies in."""
    exe = Path(exe).expanduser().resolve()
    for d in exe.parents:
        m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", Machine._text(d / "CMakeCache.txt") or "", re.M)
        if m:
            return Path(m[1]).resolve().parent                       # the project is TREE/engine
    return next((d for d in exe.parents if (d / "terminal" / "serve" / "server.py").is_file()), None)


def tree_under_test(exe: str, given: str | None) -> Path:
    """The checkout that is checked, whose server is started and whose commit is recorded. It must be the one of the engine: the guard often
    runs from another checkout than the port."""
    built = built_from(exe)
    if given:
        tree = Path(given).expanduser().resolve()
        if built and built != tree and built.is_dir():
            raise Stop(core.NO_VERDICT, f"--tree is {tree}, but the engine was built from {built}")
    elif not built:
        raise Stop(core.NO_VERDICT, f"cannot tell which source tree {exe} was built from: give it with --tree")
    else:
        tree = built
    if not (tree / "terminal" / "serve" / "server.py").is_file():
        raise Stop(core.NO_VERDICT, f"there is no terminal/serve/server.py in {tree}, the source tree of the engine: give another one with --tree")
    return tree


def start(tree: Path, cfg_path: Path, local: dict, port: int, log_path: Path):
    cmd = [local.get("python") or sys.executable, str(tree / "terminal" / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--port", str(port)]
    if local.get("no_swap") and shutil.which("systemd-run"):         # as bench/pancake/compare.py: the engine must not be swapped out
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0", *cmd]
    with open(log_path, "w", encoding="utf-8", errors="replace") as f:
        return subprocess.Popen(cmd, cwd=tree / "terminal", stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=server_env(local))


def stop(proc) -> None:
    """Ends the server that this run started (its own process group, nothing else)."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(30)


def file_sha(path, limit: int | None = None) -> str | None:
    p = Path(path)
    try:
        if limit and p.stat().st_size > limit:
            return None
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def no_paths(v):
    """Paths cut to file names, at any depth: a result can be committed as a baseline."""
    if isinstance(v, dict):
        return {k: no_paths(x) for k, x in v.items()}
    if isinstance(v, list):
        return [no_paths(x) for x in v]
    return bench().base_if_path(v)


def config_facts(cfg: dict, local: dict) -> dict:
    view = no_paths(bench().config_view(cfg))
    for k in ("port", "host", "exe"):
        view.pop(k, None)
    view["files"] = {k: sha[:16] for k, v in (cfg.get("env") or {}).items() if "/" in str(v) and (sha := file_sha(v, 1 << 26))}
    view["launch_env"] = {k: bench().base_if_path(str(v)) for k, v in (local.get("env") or {}).items() if k.startswith("STRATA_")}
    return view


def rocm_version(cfg: dict) -> str | None:
    for d in cfg.get("lib_dirs") or []:
        v = Machine._text(Path(d).parent / ".info" / "version")
        if v:
            return v
    return None


def git(tree: Path, *args) -> str | None:
    r = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


# ------------------------------------------------------------------------------------------------ run
def measure(a, tree: Path, cases: dict, ledger: dict, say) -> tuple[dict, Path]:
    B = bench()
    local, model, cfg_path = local_config(a.local, a.model, a.config)
    port = a.port or local.get("port") or 11460
    base_cfg = core.load_json(cfg_path)
    out = B.unique_dir(Path(a.out or local.get("results") or RESULTS).expanduser(), f"{datetime.datetime.now():%Y-%m-%d-%H%M%S}-{model}")
    cfg = edit_config(base_cfg, a.exe or local.get("exe"), a.set, a.unset, out / "engine.log", port)
    key, url = B.usable_key(cfg.get("api_key")), f"http://127.0.0.1:{port}"
    from serve.telemetry import gpu_reader
    machine = Machine(gpu=gpu_reader((B.gpu_selection(cfg) or [0])[0], amd=cfg.get("backend") == "hip"))
    policy = cases["machine"]
    ids = [c["id"] for c in cases["cases"]]
    say(f"{model}: {a.starts} engine starts, each one discarded pass and {cases['passes']} measured passes over {', '.join(ids)}")
    say(f"source tree of the engine: {tree} at {git(tree, 'rev-parse', '--short=10', 'HEAD')}")
    if a.dry_run:
        for line in core.config_changes({"config": B.config_view(base_cfg)}, {"config": B.config_view(cfg)}):
            say("  " + line)
        for line in not_quiet(machine, policy):
            say("  not quiet now: " + line)
        raise Stop(core.NO_VERDICT, "dry run: nothing was started")
    if B.try_json(url, "/health", key, 3) is not None:
        raise Stop(core.NO_VERDICT, f"port {port} already answers: stop that server or give --port")
    busy = not_quiet(machine, policy)
    if busy and not a.allow_busy:
        raise Stop(core.NO_VERDICT, "the machine is not quiet: " + "; ".join(busy) + ". Free it, or --allow-busy for a try-out (it cannot give a verdict)")

    out.mkdir(parents=True)
    doc = {"schema": core.SCHEMA, "kind": "result", "model": model, "date": datetime.date.today().isoformat(), "case_set": core.case_set_id(cases),
           "machine": {}, "build": {}, "config": config_facts(cfg, local), "starts": [], "flags": [{"kind": "busy", "detail": b} for b in busy]}
    result, cap = out / "result.json", machine.gpu_now()["gpu_cap_w"]

    def ask(messages, max_tokens):
        r = B.chat(url, key, messages, max_tokens)
        return B.digest(r), r["text"]

    for n in range(1, a.starts + 1):
        cfg["log"] = str(out / f"engine-{n}.log")
        core.dump_json(out / "config.json", cfg)
        if n > 1:
            doc["flags"] += [{"kind": "busy", "detail": f"before start {n}: {b}"} for b in not_quiet(machine, policy)]
        before, t0, at = machine.gpu_now()["vram_mib"], time.monotonic(), datetime.datetime.now(datetime.timezone.utc)
        proc = start(tree, out / "config.json", local, port, out / f"server-{n}.log")
        mon = None
        try:
            if not B.wait_ready(url, key, proc, a.ready_timeout, say):
                raise Stop(core.FAIL, f"the engine did not get ready: see {out / f'server-{n}.log'} and {cfg['log']}")
            load_s = time.monotonic() - t0
            say(f"start {n}: ready after {load_s:.0f} s")
            run_pass(ask, cases, 0)                                  # the first pass after a start is not measured
            swapped = machine.swapped_pages()
            mon = Monitor(machine, proc.pid, policy)
            mon.start()
            passes = []
            for p in range(1, cases["passes"] + 1):
                passes.append({"pass": p, "cases": run_pass(ask, cases, p, lambda c: setattr(mon, "label", c))})
                say(f"start {n} pass {p}: " + "  ".join(f"{c} {_short(cases, c, r)}" for c, r in passes[-1]["cases"].items()))
            mon.stop()
            swap_mib = (machine.swapped_pages() - swapped) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
            if n == 1:
                doc["machine"], doc["build"] = facts(B.collect_machine(url, key, cfg), machine, cfg, tree)
        finally:
            if mon is not None and mon.is_alive():
                mon.stop()
            stop(proc)
        log = Path(cfg["log"]).read_text(encoding="utf-8", errors="replace") if Path(cfg["log"]).is_file() else ""
        summary = summarize(mon.samples, ids)
        on, lost = core.features_in_log(ledger, cfg, log)
        # the engine's own VRAM where the driver tells it, else what the card has more than before the start; never one and then the other
        peak, own = summary["vram_peak_mib"], summary["own_vram_peak_mib"]
        source = doc["machine"].setdefault("vram_source", "engine" if own is not None else "card")
        vram = own if source == "engine" else None if peak is None else peak - (before or 0)
        doc["starts"].append({"start": n, "at": at.isoformat(timespec="seconds"), "load_s": round(load_s, 1), "vram_mib": vram, "ram_mib": summary["ram_peak_mib"],
                              "features": on, "lost": lost, "monitor": summary, "passes": passes})
        doc["flags"] += machine_flags(summary, policy, machine.max_mhz, swap_mib, n, before, cap) + cached_flags(passes, cases, policy["cached_tokens"], n)
        core.dump_json(result, doc)
        settle(machine, before)
    return doc, result


def _short(cases: dict, case: str, r: dict) -> str:
    metric = next(c for c in cases["cases"] if c["id"] == case)["metrics"][-1]
    return f"{r[metric]} {core.METRICS[metric][1]}"


def facts(m: dict, machine: Machine, cfg: dict, tree: Path) -> tuple[dict, dict]:
    keep = {k: m.get(k) for k in ("gpu", "gpu_vram_mib", "gpu_driver", "cuda", "cpu", "cpu_cores", "cpu_threads", "ram_gib", "os")}
    version = re.search(r"project\(strata VERSION ([\d.]+)", Machine._text(tree / "engine" / "CMakeLists.txt") or "")
    build = {"exe": Path(cfg["exe"]).name, "exe_sha256": file_sha(cfg["exe"]), "commit": git(tree, "rev-parse", "--short=10", "HEAD"),
             "uncommitted": bool(git(tree, "status", "--porcelain", "--untracked-files=no")), "engine_version": m.get("engine_version"),
             "strata_version": version.group(1) if version else None, "engine_build": m.get("engine_build"), "quant": m.get("quant"), "context": m.get("context")}
    return {**keep, "rocm": rocm_version(cfg), "cpu_max_mhz": machine.max_mhz, "governor": machine.governor(),
            "gpu_power_limit_w": machine.gpu_now()["gpu_cap_w"], "gpu_perf_level": machine.gpu_perf_level()}, no_paths(build)


def settle(machine: Machine, before: int | None, seconds: float = 60) -> None:
    """Waits until the driver has given the VRAM of the stopped engine back."""
    end = time.monotonic() + seconds
    while before is not None and time.monotonic() < end and (machine.gpu_now()["vram_mib"] or 0) > before + 256:
        time.sleep(1)


# ------------------------------------------------------------------------------------------------ the commands
def cmd_check(a, cases: dict, ledger: dict, say) -> int:
    tree = Path(getattr(a, "tree", None) or ROOT).resolve()
    scan = core.scan_tree(tree)
    problems, notes = core.check_ledger(ledger, cases, tree, scan, core.feature_ids(Path(a.ledger).with_name(core.FEATURE_IDS.name)))
    more, skipped = core.fork_only(ledger, tree, getattr(a, "upstream", None) or ledger["upstream_base"], scan)
    problems += more
    if skipped:
        notes.append("switches that only this fork has were not looked for: " + skipped)
    notes += core.blind_spots(ledger, cases, [core.load_json(p) for p in sorted(core.BASELINES.glob("*.json"))])
    for n in notes:
        say("note: " + n)
    for p in problems:
        print("PROBLEM: " + p)
    n = sum(f["status"] == "carried" for f in ledger["features"])
    print(f"feature ledger: {n} features carried, {len(problems)} problem(s)")
    return core.FAIL if problems else core.PASS


def cmd_run(a, cases: dict, ledger: dict, say) -> int:
    local, _, cfg_path = local_config(a.local, a.model, a.config)
    exe = a.exe or local.get("exe") or core.load_json(cfg_path).get("exe")
    a.tree = tree_under_test(exe or "", a.tree)
    static = core.PASS if a.skip_check else cmd_check(a, cases, ledger, lambda *_: None)
    if static != core.PASS and not a.dry_run:
        print("a feature is missing from the tree: fix that before the GPU time is spent (--skip-check measures all the same)")
        return static
    doc, result = measure(a, a.tree, cases, ledger, say)
    say(f"result: {result}")
    return verdict([doc], None, cases, tuple(a.accept_flag))


def cmd_compare(a, cases: dict, ledger: dict, say) -> int:
    return verdict([core.load_json(p) for p in a.results], a.against, cases, tuple(a.accept_flag))


def verdict(docs: list[dict], against: str | None, cases: dict, accept: tuple) -> int:
    cand = core.merge(docs)
    path = Path(against) if against else core.baseline_path(cand)
    if not path.is_file():
        print(f"there is no baseline for this model and hardware ({path.name}). Record one: perf_guard.py baseline RESULT --why TEXT")
        for f in cand.get("flags") or []:
            print(f"flag: {f['kind']}: {f['detail']}")
        return core.NO_VERDICT
    res = core.compare(core.load_json(path), cand, cases, accept=accept)
    print(f"baseline: {path.name}")
    print(core.render(res))
    return res["code"]


def cmd_baseline(a, cases: dict, ledger: dict, say) -> int:
    doc = core.merge([core.load_json(p) for p in a.results])
    path = core.baseline_path(doc)
    old = core.load_json(path) if path.is_file() else None
    if a.add and old is None:
        raise Stop(core.NO_VERDICT, f"there is no {path.name} to add to")
    if old and not a.add:
        print(core.render(core.compare(old, doc, cases, accept=tuple(a.accept_flag))))
    try:
        new = core.make_baseline(doc, cases, a.why, old, add=a.add, accept=tuple(a.accept_flag), accept_loss=a.accept_loss)
    except ValueError as e:
        raise Stop(core.NO_VERDICT, f"not recorded: {e}")
    words = core.private_words(new, [Path.home().name, getpass.getuser(), socket.gethostname(), platform.node()])
    if words:
        raise Stop(core.NO_VERDICT, "not recorded: the file would contain names or paths of this machine: " + ", ".join(sorted(set(words))))
    path.parent.mkdir(parents=True, exist_ok=True)
    core.dump_json(path, new)
    wide = [f"{k} ({v['limit']} %, its starts spread by {v['spread_sd']})" for k, v in new["noise"].items() if v["limit"] > cases["noise"]["weak_band"]]
    if wide:
        print("wide limits, a loss up to this size will not be seen; look for a slow start in the result, or add starts with --add: " + ", ".join(wide))
    print(f"recorded {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {len(new['starts'])} starts. Commit it together with the change that explains it")
    return core.PASS


def cmd_ledger(a, cases: dict, ledger: dict, say) -> int:
    if a.settings:
        print(json.dumps({rel: core.profile_settings(ROOT / rel) for rel in ledger["profiles"]}, indent=1))
    else:
        print(core.ledger_table(ledger))
    return core.PASS


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=core.CASES, help=argparse.SUPPRESS)
    ap.add_argument("--ledger", type=Path, default=core.LEDGER, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="command", required=True)
    flag = {"action": "append", "default": [], "metavar": "KIND", "help": "something you have looked at and accept: a machine flag (low-clock, foreign-cpu, foreign-gpu, swap, busy), a changed fact of the machine "
            "(" + ", ".join(core.ENVIRONMENT) + "), or replies"}

    p = sub.add_parser("check", help="the feature ledger against the source tree (no GPU)")
    p.add_argument("--tree", help="another checkout to look at, such as the worktree of a port (default: this one)")
    p.add_argument("--upstream", metavar="REF", help="the upstream commit to look for fork-only switches against (default: upstream_base of the ledger)")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("run", help="measure a binary and compare it with the baseline")
    p.add_argument("--model", help="a model of bench/guard/local.json")
    p.add_argument("--config", help="a server config file instead (--model then names the baseline)")
    p.add_argument("--exe", help="the engine to test (default: the one of the config)")
    p.add_argument("--tree", help="the source tree of that engine (default: read from its CMake build folder)")
    p.add_argument("--upstream", metavar="REF", help="as for check")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change one setting for this run; --set=--flag=VALUE for an engine argument")
    p.add_argument("--unset", action="append", default=[], metavar="NAME", help="take one setting out for this run")
    p.add_argument("--starts", type=int, help="engine starts (default: cases.json)")
    p.add_argument("--port", type=int)
    p.add_argument("--out", help="the folder for results (default: bench/guard/results, not tracked)")
    p.add_argument("--local", type=Path, default=LOCAL, help=argparse.SUPPRESS)
    p.add_argument("--ready-timeout", type=float, default=1800)
    p.add_argument("--allow-busy", action="store_true", help="measure on a machine that is not quiet; the result gives no verdict")
    p.add_argument("--skip-check", action="store_true", help="do not run the static check first")
    p.add_argument("--dry-run", action="store_true", help="show what would run and start nothing")
    p.add_argument("--accept-flag", **flag)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("compare", help="compare results with the baseline")
    p.add_argument("results", nargs="+")
    p.add_argument("--against", help="a baseline or another result (default: the baseline of this model and hardware)")
    p.add_argument("--accept-flag", **flag)
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("baseline", help="record a result as the baseline")
    p.add_argument("results", nargs="+")
    p.add_argument("--why", required=True, help="the reason, kept in the file")
    p.add_argument("--add", action="store_true", help="add the starts to the present baseline (the same binary and config): the noise is known better")
    p.add_argument("--accept-loss", action="store_true", help="record it although it does not pass against the present baseline; --why says who accepted that")
    p.add_argument("--accept-flag", **flag)
    p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("ledger", help="print the features, their gains and their cases")
    p.add_argument("--settings", action="store_true", help="print what the shipped speed profiles set now, in the form of the ledger's `settings`")
    p.set_defaults(fn=cmd_ledger)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    cases, ledger = core.load_json(a.cases), core.load_json(a.ledger)
    if a.command == "run":
        a.starts = a.starts or cases["starts"]
    try:
        return a.fn(a, cases, ledger, lambda *x: print(*x, flush=True))
    except Stop as e:
        code, text = e.args
        print(text, file=sys.stderr)
        return code
    except ValueError as e:
        print(e, file=sys.stderr)
        return core.NO_VERDICT


if __name__ == "__main__":
    sys.exit(main())
