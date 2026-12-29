"""The performance guard without a GPU (tools/perf_guard.py, tools/perf_guard_core.py, bench/guard/).

The noise band, the verdicts, the baseline rules and the ledger check run on made-up results; the measuring path runs against a small
fake server. RealLedger holds the shipped ledger against this source tree: it fails in CI when a merge loses a listed feature.

Run:  python -m unittest tools.test_perf_guard   (or pytest tools/test_perf_guard.py)
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import random
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import perf_guard as guard          # noqa: E402
import perf_guard_core as core      # noqa: E402

CASES = core.load_json(core.CASES)
LEDGER = core.load_json(core.LEDGER)
NOISE = CASES["noise"]
SET_ID = core.case_set_id(CASES)
VALUES = {"decode_tps": 180.0, "prompt_tps": 3800.0, "ttft_s": 1.0, "reused_pct": 96.0, "prompt_tokens": 4096, "reused_tokens": 0}


def result(starts=2, *, change=None, spread=(0.0, 0.0, 0.0, 0.0), hashes="same", model="qwen4-35b-iq4xs", **over):
    """A result with the same numbers in every start, times 1 + spread[start]. change: {(case, metric): factor}."""
    doc = {"schema": 1, "kind": "result", "model": model, "date": "2026-12-29", "case_set": SET_ID, "flags": [],
           "machine": {"gpu": ["AMD Radeon RX 7900 XT"], "cpu": "AMD Ryzen 9 5950X 16-Core Processor", "rocm": "10.2.0", "gpu_driver": "6.16"},
           "build": {"exe": "strata", "exe_sha256": "a" * 64, "commit": "abc", "engine_version": "0.1.96"},
           "config": {"args": ["--prefill", "8192"], "env": {"STRATA_SH_STREAM": "1"}}, "starts": []}
    doc.update(over)
    for s in range(starts):
        f = 1 + spread[s]
        passes = [{"pass": p, "cases": {c["id"]: {**{k: v * (f if k.endswith("tps") else 1) * (change or {}).get((c["id"], k), 1) for k, v in VALUES.items()},
                                                 "hash": f"{c['id']}{p}" + (f"-{s}" if hashes == "differ" else "")} for c in CASES["cases"]}}
                  for p in range(1, CASES["passes"] + 1)]
        doc["starts"].append({"start": s + 1, "vram_mib": 17000 * (change or {}).get(("run", "vram_mib"), 1), "ram_mib": 9000, "features": {}, "lost": [], "passes": passes})
    return doc


def compare(base, cand, **k):
    return core.compare(base, cand, CASES, **k)


class Band(unittest.TestCase):
    def test_measured_starts_of_a_real_machine(self):
        """Qwen4-35B UD-IQ4_XS on an RX 7900 XT, four starts on 2026-12-27: the limits are a few percent, and the losses that ports had are outside."""
        p4k, p32k, code = [3216, 3168, 3217, 3201], [3856, 3860, 3855, 3854], [179.8, 180.0, 179.7, 179.8]
        for vals, metric, widest in ((p4k, "prompt_tps", 2.0), (p32k, "prompt_tps", 1.5), (code, "decode_tps", 2.5)):
            band = core.noise_band(vals, 2, metric, NOISE)["band"]
            self.assertGreaterEqual(band, NOISE["min_band"][metric])
            self.assertLess(band, widest)
        self.assertEqual(core.judge(p4k, [2426, 2430], "prompt_tps", NOISE)["status"], "REGRESSION")     # the table lost: 3505 -> 2426
        self.assertEqual(core.judge(code, [169.5, 169.9], "decode_tps", NOISE)["status"], "REGRESSION")  # SH_STREAM + SIDE_MIXER lost: -6 %
        self.assertEqual(core.judge(code, [179.2, 178.9], "decode_tps", NOISE)["status"], "ok")

    def test_noisy_model_gets_a_wide_limit(self):
        quiet = core.noise_band([95.0, 95.2, 94.9], 2, "decode_tps", NOISE)["band"]
        flash = core.noise_band([95.4, 97.5, 95.0, 92.6], 2, "decode_tps", NOISE)["band"]
        self.assertGreater(flash, 1.3 * quiet)

    def test_more_starts_narrow_the_limit(self):
        bands = [core.noise_band([100.0] * n, 2, "decode_tps", NOISE)["band"] for n in (2, 3, 5, 9)]
        self.assertEqual(bands, sorted(bands, reverse=True))

    def test_one_slow_start_does_not_fail(self):
        r = core.judge([180, 181, 179], [180, 150], "decode_tps", NOISE)
        self.assertEqual(r["status"], "NOISY")

    def test_direction_and_points(self):
        self.assertEqual(core.judge([1.0, 1.0], [1.9, 1.9], "ttft_s", NOISE)["status"], "REGRESSION")
        self.assertEqual(core.judge([1.0, 1.0], [0.5, 0.5], "ttft_s", NOISE)["status"], "BETTER")
        r = core.judge([96.0, 96.0], [60.0, 60.0], "reused_pct", NOISE)
        self.assertEqual((r["status"], r["change"]), ("REGRESSION", -36.0))
        self.assertEqual(core.judge([0.050, 0.050], [0.058, 0.058], "ttft_s", NOISE)["status"], "ok")    # 8 ms: below the smallest loss that counts

    def test_false_alarms_and_misses(self):
        """With the assumed spread, a two-start comparison gives a false alarm in under 1 % of the metrics and sees a 6 % loss nearly always."""
        rng, sd, n = random.Random(7), NOISE["prior_sd"]["decode_tps"] / 100, 4000

        def rate(shift):
            hits = 0
            for _ in range(n):
                b = [180 * (1 + rng.gauss(0, sd)) for _ in range(3)]
                c = [180 * (1 + shift) * (1 + rng.gauss(0, sd)) for _ in range(2)]
                hits += core.judge(b, c, "decode_tps", NOISE)["status"] == "REGRESSION"
            return hits / n
        self.assertLess(rate(0.0), 0.01)
        self.assertGreater(rate(-0.06), 0.95)

    def test_missing_values(self):
        self.assertIsNone(core.noise_band([], 2, "decode_tps", NOISE))
        self.assertIsNone(core.judge([100, 100], [], "decode_tps", NOISE))
        self.assertEqual(core.t99(500), core.T99[-1])


class Verdict(unittest.TestCase):
    def test_same_passes(self):
        r = compare(result(3), result(2))
        self.assertEqual((r["code"], r["fail"], r["undecided"]), (core.PASS, [], []))
        self.assertIn("PASS (exit 0)", core.render(r))

    def test_a_loss_fails_and_names_the_case(self):
        r = compare(result(3), result(2, change={("prompt-4k", "prompt_tps"): 0.70}))
        self.assertEqual(r["code"], core.FAIL)
        self.assertIn("prompt-4k prompt_tps: -30.0 %", r["fail"][0])
        self.assertEqual(len(r["fail"]), 1)

    def test_more_memory_fails(self):
        self.assertEqual(compare(result(3), result(2, change={("run", "vram_mib"): 1.05}))["code"], core.FAIL)

    def test_changed_reply_fails(self):
        cand = result(2)
        for s in cand["starts"]:
            s["passes"][0]["cases"]["code"]["hash"] = "other"
        r = compare(result(2), cand)
        self.assertEqual(r["code"], core.FAIL)
        self.assertIn("code pass 1", r["fail"][0])

    def test_reply_that_changes_in_one_start_is_undecided(self):
        cand = result(2)
        cand["starts"][1]["passes"][0]["cases"]["code"]["hash"] = "other"
        self.assertEqual(compare(result(2), cand)["code"], core.NO_VERDICT)

    def test_model_whose_replies_differ_from_start_to_start(self):
        r = compare(result(3, hashes="differ"), result(2, hashes="differ"))
        self.assertEqual(r["code"], core.PASS)
        self.assertEqual(len(r["output"]["unstable"]), len(CASES["cases"]) * CASES["passes"])
        self.assertTrue(any("no reply could be checked" in n for n in r["notes"]))

    def test_other_prompt_length_fails(self):
        cand = result(2)
        for s in cand["starts"]:
            for p in s["passes"]:
                p["cases"]["prompt-4k"]["prompt_tokens"] = 4100
        self.assertIn("4096 prompt tokens in the baseline, 4100 now", compare(result(2), cand)["fail"][0])

    def test_lost_features_fail(self):
        base, cand = result(2), result(2)
        for s in base["starts"]:
            s["features"] = {"q8-packed": [], "gfx11": ["GDN_HEAD", "SH_STREAM", "LFUSE"]}
        for s in cand["starts"]:
            s["features"] = {"gfx11": ["GDN_HEAD"]}
        fail = compare(base, cand)["fail"]
        self.assertEqual(len(fail), 2)
        self.assertIn("no longer on: LFUSE", fail[0])                # SH_STREAM is set by the config, so the engine does not list it
        cand["starts"][0]["lost"] = ["verify-ecap: the config turns it on and the engine log does not confirm it"]
        self.assertTrue(any("verify-ecap" in x for x in compare(result(2), cand)["fail"]))

    def test_a_slow_machine_is_not_the_ports_fault(self):
        flag = {"kind": "low-clock", "detail": "546 MHz"}
        cand = result(2, change={("code", "decode_tps"): 0.5}, flags=[flag])
        r = compare(result(3), cand)
        self.assertEqual(r["code"], core.NO_VERDICT)
        self.assertTrue(any("546 MHz" in x for x in r["undecided"]))
        self.assertEqual(compare(result(3), result(2, flags=[flag]))["code"], core.NO_VERDICT)     # nor is a pass proven
        self.assertEqual(compare(result(3), cand, accept=("low-clock",))["code"], core.FAIL)
        self.assertEqual(compare(result(3), result(2, flags=[flag]), accept=("low-clock",))["code"], core.PASS)

    def test_one_start_is_no_verdict(self):
        self.assertEqual(compare(result(3), result(1))["code"], core.NO_VERDICT)

    def test_not_comparable(self):
        other = result(2)
        other["machine"]["gpu"] = ["NVIDIA GeForce RTX 5090"]
        for cand in (other, result(2, model="flash-next"), result(2, case_set="old")):
            r = compare(result(2), cand)
            self.assertEqual((r["code"], r["verdict"]), (core.NO_VERDICT, "NOT COMPARABLE"))
            core.render(r)

    def test_config_change_is_shown(self):
        notes = compare(result(2), result(2, config={"args": ["--prefill", "4096"], "env": {}}))["notes"]
        self.assertIn("config: env STRATA_SH_STREAM: 1 -> not set", notes)
        self.assertIn("config: arg --prefill: 8192 -> 4096", notes)

    def test_gain_asks_for_a_new_baseline(self):
        r = compare(result(3), result(2, change={("code", "decode_tps"): 1.2}))
        self.assertEqual(r["code"], core.PASS)
        self.assertTrue(any("Record a new baseline" in n for n in r["notes"]))

    def test_results_of_one_binary_pool(self):
        a, b = result(1), result(1)
        self.assertEqual(len(core.merge([a, b])["starts"]), 2)
        b["build"]["exe_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            core.merge([a, b])


class Baseline(unittest.TestCase):
    def test_replaced_baseline_stays_in_the_history(self):
        first = core.make_baseline(result(3), CASES, "v0.2.44")
        self.assertEqual(first["noise"]["code decode_tps"]["mean"], 180.0)
        slower = {("code", "decode_tps"): 0.985}
        second = core.make_baseline(result(3, change=slower), CASES, "v0.2.45", first)
        third = core.make_baseline(result(3, change={("code", "decode_tps"): 0.97}), CASES, "v0.2.46", second)
        self.assertEqual([h["why"] for h in third["history"]], ["v0.2.44", "v0.2.45"])
        r = compare(third, result(2, change={("code", "decode_tps"): 0.96}))
        self.assertEqual(r["code"], core.PASS)                       # each step was inside the limit
        self.assertTrue(any("against the best earlier baseline" in n and "v0.2.44" in n for n in r["notes"]))

    def test_add_starts(self):
        base = core.make_baseline(result(2), CASES, "first")
        more = core.make_baseline(result(2, spread=(0.01, -0.01)), CASES, "two more starts", base, add=True)
        self.assertEqual((len(more["starts"]), more["history"]), (4, []))

    def test_refused(self):
        flagged = result(2, flags=[{"kind": "low-clock", "detail": "546 MHz"}])
        lost = result(2)
        lost["starts"][0]["lost"] = ["x"]
        gap = result(2)
        gap["starts"][0]["passes"][0]["cases"]["code"]["decode_tps"] = None
        for doc, why in ((flagged, "ok"), (lost, "ok"), (gap, "ok"), (result(1), "ok"), (result(2, case_set="old"), "ok"), (result(2), " ")):
            with self.assertRaises(ValueError):
                core.make_baseline(doc, CASES, why)
        core.make_baseline(flagged, CASES, "a machine that cannot clock higher", accept=("low-clock",))

    def test_file_name(self):
        self.assertEqual(core.baseline_path(result(1)).name, "qwen4-35b-iq4xs--rx-7900-xt--ryzen-9-5950x.json")

    def test_private_words(self):
        self.assertEqual(core.private_words({"a": "run by jane on box9"}, ["jane", "box9", ""]), ["jane", "box9"])
        self.assertEqual(core.private_words({"a": "standard janeiro 7900 XT/XTX, +3 / +4 %"}, ["jan", "jane"]), [])
        self.assertTrue(core.private_words({"a": "--pack /mnt/models/x"}, []))


class CaseSet(unittest.TestCase):
    def test_shipped_cases(self):
        ids = [c["id"] for c in CASES["cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        for c in CASES["cases"]:
            self.assertTrue(set(c["metrics"]) <= set(core.METRICS), c["id"])
            for m in c.get("turns") or [c]:
                self.assertTrue(core.prompt_text(m["prompt"], CASES, "x 1").startswith("[x 1]\n"))
        for k in ("prior_sd", "min_band"):
            self.assertEqual(set(NOISE[k]), set(core.METRICS))

    def test_the_id_follows_what_is_sent(self):
        c = copy.deepcopy(CASES)
        c["noise"]["weak_band"] = 9
        self.assertEqual(core.case_set_id(c), SET_ID)
        c["cases"][0]["max_tokens"] += 1
        self.assertNotEqual(core.case_set_id(c), SET_ID)


def tiny_tree(root: Path, engine: str, register: dict):
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "settings_register.py").write_text((HERE / "settings_register.py").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "engine" / "src" / "program").mkdir(parents=True)
    (root / "engine" / "src" / "program" / "generate.cpp").write_text(engine, encoding="utf-8")
    (root / "terminal" / "data").mkdir(parents=True)
    core.dump_json(root / "terminal" / "data" / "settings-register.json", {"settings": [{"name": n, "status": s} for n, s in register.items()]})


class LedgerCheck(unittest.TestCase):
    ENGINE = 'const char* v = std::getenv("STRATA_FAST");\nif (a == "--turbo") on = true;\nstd::fprintf(stderr, "strata: STRATA_FAST=1: on\\n");\n'
    ENTRY = {"id": "fast", "what": "x", "status": "carried", "kind": "speed", "origin": "fork", "env": {"STRATA_FAST": "1"}, "args": {"--turbo": None},
             "where": {"engine/src/program/generate.cpp": "STRATA_FAST=1: on"}, "gain": [{"text": "+9 %", "evidence": "T-1", "base": "v1"}],
             "protected_by": ["code decode_tps"]}

    def check(self, entry=None, engine=None, register=None, **ledger):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tiny_tree(root, self.ENGINE if engine is None else engine, {"STRATA_FAST": "opt-in"} if register is None else register)
            return core.check_ledger({"features": [{**self.ENTRY, **(entry or {})}], "backends": ["cuda-hip", "hip", "cpu"], **ledger}, CASES, root)

    def test_present(self):
        self.assertEqual(self.check(), ([], []))

    def test_a_port_that_loses_it(self):
        problems, _ = self.check(engine="int main() {}\n")
        self.assertEqual(len(problems), 3)
        self.assertTrue(all(p.startswith("fast: LOST: ") for p in problems))

    def test_register(self):
        self.assertIn("not in the settings register", self.check(register={})[0][0])
        self.assertIn("retired", self.check(register={"STRATA_FAST": "retired"})[0][0])

    def test_only_read_for_another_backend(self):
        engine = self.ENGINE.replace("const char*", "#if defined(STRATA_METAL)\nconst char*").replace(";\nif (a", ";\n#endif\nif (a")
        self.assertIn("read only for metal", self.check(engine=engine)[0][0])

    def test_entry_without_protection_or_gain(self):
        self.assertIn("no case protects it", self.check({"protected_by": []})[0][0])
        self.assertEqual(self.check({"protected_by": [], "unprotected": "a unit test covers it"})[0], [])
        self.assertIn("no measured gain", self.check({"gain": None})[0][0])
        self.assertIn("is not a case", self.check({"protected_by": ["nonsense decode_tps"]})[0][0])
        self.assertIn("a gain without evidence", self.check({"gain": [{"text": "+9 %", "base": "v1"}]})[0][0])
        self.assertIn("regular expression", self.check({"log_proof": "("})[0][0])

    def test_missing_feature_that_came_back(self):
        lost = {"status": "missing", "reason": "lost in the port to v2"}
        problems, notes = self.check(lost, engine="int main() {}\n", register={})
        self.assertEqual((problems, len(notes)), ([], 1))
        self.assertIn("change its status to carried", self.check(lost)[0][0])
        self.assertIn("needs a reason", self.check({"status": "dropped"}, engine="", register={})[0][0])

    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tiny_tree(root, self.ENGINE, {"STRATA_FAST": "opt-in"})
            (root / "table.txt").write_text("rows\n", encoding="utf-8", newline="\n")
            sha = guard.file_sha(root / "table.txt")
            for files, words in (({"table.txt": sha}, None), ({"table.txt": None}, None), ({"table.txt": "0" * 64}, "another file"), ({"gone.txt": None}, "is not there")):
                problems, _ = core.check_ledger({"features": [{**self.ENTRY, "files": files}]}, CASES, root)
                self.assertEqual(bool(problems), words is not None)
                self.assertIn(words or "", " ".join(problems))
            core.dump_json(root / "profile.json", {"env": {"STRATA_FAST": "1", "STRATA_NEW": "1"}, "args": {"--turbo": "1"}, "tiers": [{"args": ["--deep", "3"]}]})
            problems, _ = core.check_ledger({"features": [self.ENTRY], "profiles": ["profile.json", "none.json"]}, CASES, root)
            self.assertEqual(len(problems), 3)
            self.assertIn("STRATA_NEW", problems[0])
            self.assertIn("--deep", problems[1])
            self.assertIn("cannot be read", problems[2])

    def test_blind_spots(self):
        ledger = {"features": [{**self.ENTRY, "models": ["qwen4"], "gain": [{"text": "+1 %", "pct": 1.0, "case": "code decode_tps"}]}]}
        self.assertIn("no baseline for qwen4", core.blind_spots(ledger, CASES, [])[0])
        self.assertIn("a loss is not seen", core.blind_spots(ledger, CASES, [core.make_baseline(result(2), CASES, "x")])[0])


class LedgerAtRunTime(unittest.TestCase):
    LOG = ("strata: gfx11 (RDNA3): 3 exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 turns them off; a switch you set is kept): GDN_HEAD GDN_PP LFUSE\n"
           "prefill gemm: hipBLASLt tuning enabled (101 rows, gfx1100, version 100500)\n"
           "strata serve: --lookup-max-t 16: MTP windows up to 4 tokens, window sizes 1,2,3,4,10,12,16\n"
           "strata verify: STRATA_VERIFY_ECAP=1 (changes the output): in a decode window each draft row\n")

    def test_the_log_confirms_the_config(self):
        cfg = {"env": {"STRATA_VERIFY_ECAP": "1", "STRATA_HIPBLASLT_TUNING": "x.txt", "STRATA_NH_Q4K": "0"}, "args": ["--lookup-max-t", "16"]}
        on, lost = core.features_in_log(LEDGER, cfg, self.LOG)
        self.assertEqual(lost, [])
        self.assertEqual(on["gfx11-exact-defaults"], ["GDN_HEAD", "GDN_PP", "LFUSE"])
        self.assertTrue({"verify-ecap", "hipblaslt-qwen4-table", "lookup-windows"} <= set(on))

    def test_a_switch_that_does_nothing_any_more(self):
        cfg = {"env": {"STRATA_VERIFY_ECAP": "1", "STRATA_NH_Q4K": "1"}, "args": ["--grammar", "on"]}
        _, lost = core.features_in_log(LEDGER, cfg, "nothing")
        self.assertEqual([x.split(":")[0] for x in lost], ["verify-ecap", "nh-q4k", "grammar"])

    def test_a_table_is_known_by_its_file(self):
        for name, want in (("gfx1100-hipblaslt-100500-q4.txt", ["hipblaslt-qwen4-table"]), ("gfx1100-hipblaslt-100500-rocm102.txt", [])):
            log = "prefill gemm: hipBLASLt tuning enabled (73 rows, gfx1100, version 100500)\n"
            _, lost = core.features_in_log(LEDGER, {"env": {"STRATA_HIPBLASLT_TUNING": f"/x/{name}"}}, log)
            self.assertEqual([x.split(":")[0] for x in lost], want)


class RealLedger(unittest.TestCase):
    """The shipped ledger against this tree: a merge that loses a listed feature fails here."""
    def test_every_feature_is_still_here(self):
        scan = core.scan_tree()
        problems, _ = core.check_ledger(LEDGER, CASES, scan=scan)
        problems += core.fork_only(LEDGER, core.ROOT, LEDGER["upstream_base"], scan)[0]      # skipped where the clone does not have that commit
        self.assertEqual(problems, [], "\n".join(problems))

    def test_shipped_baselines(self):
        for p in core.BASELINES.glob("*.json"):
            doc = core.load_json(p)
            self.assertEqual(doc["kind"], "baseline", p.name)
            self.assertEqual(doc["case_set"], SET_ID, f"{p.name}: the case set changed, record it again")
            self.assertEqual(core.baseline_path(doc).name, p.name)
            self.assertEqual(core.private_words(doc, []), [], p.name)


# ------------------------------------------------------------------------------------------------ measuring, with a fake machine and a fake server
class FakeMachine(unittest.TestCase):
    def tree(self, root: Path, ticks: int, mhz: int, own: int = 0):
        """/proc and /sys of a machine with four cores; cores 0 and 1 are busy, 2 and 3 sleep at the lowest clock."""
        proc, cpu = root / "proc", root / "sys/devices/system/cpu"
        rows = [f"cpu{i} {ticks if i < 2 else 0} 0 0 {0 if i < 2 else ticks} 0 0 0 0" for i in range(4)]
        for d in (proc / "10", proc / "11", *(cpu / f"cpu{i}/cpufreq" for i in range(4))):
            d.mkdir(parents=True, exist_ok=True)
        (proc / "stat").write_text("\n".join([f"cpu {2 * ticks} 0 0 {2 * ticks} 0 0 0 0", *rows]))
        (proc / "vmstat").write_text("pswpin 3\npswpout 4\n")
        for pid, parent in ((10, 1), (11, 10)):
            (proc / str(pid) / "stat").write_text(f"{pid} (a (b) c) S {parent} 0 0 0 0 0 0 0 0 0 {own} 0 0 0")
            (proc / str(pid) / "status").write_text("RssAnon:\t 2048 kB\nRssFile:\t 9999 kB\nRssShmem:\t 1024 kB\n")
        for i in range(4):
            (cpu / f"cpu{i}/cpufreq/scaling_cur_freq").write_text(str((mhz if i < 2 else 546) * 1000))
            (cpu / f"cpu{i}/cpufreq/cpuinfo_max_freq").write_text("5132000")

    def sample(self, mhz: int, own: int):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.tree(root, 100, mhz)
            m = guard.Machine(root / "proc", root / "sys")
            self.assertEqual((m.max_mhz, m.swapped_pages(), m.tree([10])[1]), (5132.0, 7, 6))
            mon = guard.Monitor(m, 10, CASES["machine"])
            a, own_a = m.cpu_times(), m.tree([10])[0]
            self.tree(root, 200, mhz, own)
            return mon._cpu(a, m.cpu_times(), own_a, m.tree([10])[0], m.clocks())

    def test_clock_of_busy_cores_only(self):
        s = self.sample(4500, own=100)
        self.assertEqual((s["busy_cores"], s["clock_mhz"]), (2, 4500.0))
        self.assertAlmostEqual(s["foreign_cores"], 0.0)
        self.assertAlmostEqual(self.sample(4500, own=0)["foreign_cores"], 2.0)

    def test_low_clock_flag(self):
        for mhz, flagged in ((546, True), (4500, False)):
            s = {**self.sample(mhz, own=100), "label": "code"}
            summary = guard.summarize([s, s, {**s, "label": None}], ["code", "edit"])
            flags = guard.machine_flags(summary, CASES["machine"], 5132.0, 0, 1)
            self.assertEqual([f["kind"] for f in flags], ["low-clock"] if flagged else [])
        self.assertIn("546 MHz in code (2 busy) of 5132 MHz", guard.machine_flags(guard.summarize([{**self.sample(546, 100), "label": "code"}] * 2, ["code"]), CASES["machine"], 5132.0, 0, 1)[0]["detail"])

    def test_other_flags(self):
        s = {**self.sample(4500, own=0), "label": "code"}
        kinds = [f["kind"] for f in guard.machine_flags(guard.summarize([s, s], ["code"]), CASES["machine"], 5132.0, 500, 1)]
        self.assertEqual(kinds, ["foreign-cpu", "swap"])

    def test_nothing_readable(self):
        with tempfile.TemporaryDirectory() as d:
            m = guard.Machine(d, d)
            self.assertIsNone(m.max_mhz)
            self.assertEqual((m.cpu_times(), m.clocks(), m.gpu_now()["vram_mib"], m.tree([1])), ({}, {}, None, (0, 0)))


class Config(unittest.TestCase):
    def test_changes_for_one_run(self):
        cfg = {"exe": sys.executable, "args": ["--prefill", "4096", "--expert-profile-save", "p.bin", "--spec", "2"], "env": {"STRATA_A": "1", "STRATA_B": "1"}, "port": 1}
        new = guard.edit_config(cfg, None, ["STRATA_C=2", "--prefill=8192"], ["STRATA_A"], Path("x.log"), 99)
        self.assertEqual(new["args"], ["--spec", "2", "--prefill", "8192"])
        self.assertEqual(new["env"], {"STRATA_B": "1", "STRATA_C": "2"})
        self.assertEqual((new["port"], new["log"], cfg["port"]), (99, "x.log", 1))
        with self.assertRaises(guard.Stop):
            guard.edit_config({"exe": "/no/such/engine"}, None, [], [], Path("x.log"), 99)

    def test_the_shell_does_not_change_the_engine(self):
        with mock.patch.dict("os.environ", {"STRATA_LEFTOVER": "1"}):
            env = guard.server_env({"env": {"STRATA_RAM_KEEP_GIB": "12"}})
        self.assertNotIn("STRATA_LEFTOVER", env)
        self.assertEqual(env["STRATA_RAM_KEEP_GIB"], "12")

    def test_no_model_set_up(self):
        with self.assertRaises(guard.Stop):
            guard.local_config(Path("/no/such/local.json"), None, None)
        example = core.load_json(core.GUARD / "local.example.json")
        self.assertTrue(example["models"])


FAKE_SERVER = '''
import hashlib, json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
port, env, seen = int(sys.argv[sys.argv.index("--port") + 1]), cfg["env"], []
with open(cfg["log"], "w") as f:
    f.write("prefill gemm: hipBLASLt tuning enabled (101 rows, gfx1100, version 100500)\\n")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, kind="application/json"):
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.send(json.dumps({"service": "strata", "loaded": True, "status": "ok"} if self.path == "/health" else {}).encode())
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = "".join(m["content"] for m in req["messages"])
        reused = max((len(s) for s in seen if text.startswith(s)), default=0) // 3 if env.get("STRATA_CACHE") != "0" else 0
        reply = hashlib.sha256((text + env.get("STRATA_REPLY", "")).encode()).hexdigest()
        seen.append(text + reply)
        n = len(text) // 3 + 1
        speed = 3000.0 * float(env.get("STRATA_SPEED", "1"))
        time.sleep(0.01)
        done = {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": req["max_tokens"], "prompt_tokens_details": {"cached_tokens": reused}},
                "timings": {"prompt_n": n - reused, "prompt_per_second": speed, "predicted_per_second": speed / 20}}
        first = {"choices": [{"delta": {"content": reply}}]}
        self.send(b"".join(b"data: " + json.dumps(x).encode() + b"\\n\\n" for x in (first, done)) + b"data: [DONE]\\n\\n", "text/event-stream")
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@unittest.skipUnless(sys.platform.startswith("linux"), "the run command reads /proc and /sys")
class RunCommand(unittest.TestCase):
    """The whole path of the command, from local.json to the exit code. The server is fake, so its tokens per second are too."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        fake = cls.dir / "terminal" / "serve" / "server.py"
        fake.parent.mkdir(parents=True)
        fake.write_text(textwrap.dedent(FAKE_SERVER), encoding="utf-8")
        core.dump_json(cls.dir / "model.json", {"exe": sys.executable, "backend": "none", "args": ["--prefill", "8192"], "env": {"STRATA_HIPBLASLT_TUNING": str(cls.dir / "model.json")}})
        core.dump_json(cls.dir / "local.json", {"python": sys.executable, "results": str(cls.dir / "out"), "port": cls.free_port(), "models": {"toy": {"config": str(cls.dir / "model.json")}}})
        cases = copy.deepcopy(CASES)
        cases["machine"].update({"foreign_cores": 1e9, "swap_mib": 1e9, "low_clock_pct": 0})      # the machine that runs the tests is not quiet
        cases["noise"]["min_band_abs"].update({"ttft_s": 5, "ram_mib": 1e6})                        # and the fake server has no real first token
        core.dump_json(cls.dir / "cases.json", cases)
        cls.patches = [mock.patch.object(guard, "TERMINAL", cls.dir / "terminal"), mock.patch.object(core, "BASELINES", cls.dir / "baselines"),
                       mock.patch.object(core.baseline_path, "__defaults__", (cls.dir / "baselines",)), mock.patch.object(guard, "not_quiet", lambda *a: [])]
        bench = guard.bench()                                        # from the real terminal/tools, before TERMINAL is replaced
        import serve.telemetry                                       # noqa: F401
        quick = types.SimpleNamespace(time=time.time, perf_counter=time.perf_counter, sleep=lambda s: time.sleep(min(s, 0.1)))
        cls.patches.append(mock.patch.object(bench, "time", quick))
        for p in cls.patches:
            p.start()

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    @staticmethod
    def free_port() -> int:
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def call(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = guard.main(["--cases", str(self.dir / "cases.json"), *args])
        return code, out.getvalue()

    def run_guard(self, *args):
        code, text = self.call("run", "--local", str(self.dir / "local.json"), "--skip-check", *args)
        path = next((x.split(": ", 1)[1] for x in text.splitlines() if x.startswith("result: ")), None)
        return code, text, path

    def test_from_the_first_baseline_to_a_caught_loss(self):
        code, text, path = self.run_guard()
        self.assertEqual(code, core.NO_VERDICT, text)
        self.assertIn("there is no baseline", text)
        doc = core.load_json(path)
        self.assertEqual((len(doc["starts"]), len(doc["starts"][0]["passes"]), doc["flags"]), (2, CASES["passes"], []))
        resume = doc["starts"][0]["passes"][0]["cases"]["resume"]
        self.assertGreater(resume["reused_pct"], 50)
        self.assertIn("hipblaslt-qwen4-table", doc["starts"][0]["features"])
        self.assertNotIn(str(self.dir), json.dumps(doc["config"]))
        cells = core._cells(doc, "hash")
        self.assertTrue(all(len(set(h)) == 1 for h in cells.values()))
        self.assertEqual(len({h[0] for h in cells.values()}), len(cells))        # every pass has its own prompt

        code, text = self.call("baseline", path, "--why", "first")
        self.assertEqual(code, core.PASS, text)
        self.assertEqual(self.run_guard()[0], core.PASS)

        code, text, _ = self.run_guard("--set", "STRATA_SPEED=0.8")
        self.assertEqual(code, core.FAIL, text)
        self.assertIn("prompt-4k prompt_tps: -20.0 %", text)
        self.assertIn("config: env STRATA_SPEED: not set -> 0.8", text)

        code, text, _ = self.run_guard("--set", "STRATA_REPLY=x")
        self.assertEqual(code, core.FAIL, text)
        self.assertIn("the greedy reply changed", text)

        code, text, _ = self.run_guard("--set", "STRATA_CACHE=0")
        self.assertEqual(code, core.FAIL, text)
        self.assertIn("resume reused_pct", text)

        code, text, _ = self.run_guard("--set", "STRATA_VERIFY_ECAP=1")
        self.assertEqual(code, core.FAIL, text)
        self.assertIn("verify-ecap: the config turns it on and the engine log does not confirm it", text)

    def test_engine_that_does_not_start(self):
        (self.dir / "terminal" / "serve" / "server.py").rename(self.dir / "terminal" / "serve" / "away.py")
        try:
            code, text, _ = self.run_guard("--starts", "1", "--ready-timeout", "20")
        finally:
            (self.dir / "terminal" / "serve" / "away.py").rename(self.dir / "terminal" / "serve" / "server.py")
        self.assertEqual(code, core.FAIL, text)
        self.assertIn("did not get ready", text)

    def test_dry_run_starts_nothing(self):
        with mock.patch.object(guard, "start", side_effect=AssertionError):
            code, text, _ = self.run_guard("--dry-run", "--set", "STRATA_X=1")
        self.assertEqual(code, core.NO_VERDICT)
        self.assertIn("STRATA_X: not set -> 1", text)


if __name__ == "__main__":
    unittest.main()
