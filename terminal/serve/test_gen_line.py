"""STRATA_GEN_LINE_CACHE (serve/gen_line.py, off by default).  No GPU, no model."""
import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import gen_line, server

# a fake `strata --serve`: keeps every GEN line it receives (the bytes) and answers with two tokens
FAKE = r'''import sys
log = sys.argv[sys.argv.index('--log') + 1]
print('READY 4096 stop', flush=True)
for raw in sys.stdin:
    line = raw.rstrip('\n')
    if line == 'QUIT':
        break
    if not line.startswith('GEN '):
        continue
    with open(log, 'ab') as f:
        f.write(raw.encode())
    print('RESUME 0', flush=True)
    print('PP 3 3 10 300.0', flush=True)
    print('REUSED 0', flush=True)
    print('T 101', flush=True)
    print('T 102', flush=True)
    print('DONE 2 3 10 5 stop 0 0 0', flush=True)
'''


class Switch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gen_line.configure, {}, lambda m: None)

    def test_off_by_default(self):
        said = []
        for env in ({}, {"STRATA_GEN_LINE_CACHE": "0"}):
            self.assertFalse(gen_line.configure(env, say=said.append))
        self.assertEqual(said, [])

    def test_start_line(self):
        said = []
        self.assertTrue(gen_line.configure({"STRATA_GEN_LINE_CACHE": "1"}, say=said.append))
        self.assertEqual(len(said), 1)
        self.assertIn("STRATA_GEN_LINE_CACHE=1", said[0])


class Join(unittest.TestCase):
    def test_the_text_is_the_full_join_for_any_sequence_of_prompts(self):
        rng = random.Random(5)
        cache = gen_line.GenLineCache(keep=3)
        convs = [[rng.randrange(150000) for _ in range(rng.randint(1, 40))] for _ in range(5)]
        reused = 0
        for step in range(600):
            c = rng.randrange(len(convs))
            action = rng.random()
            if action < 0.7:                                   # the conversation grows by append
                convs[c] = convs[c] + [rng.randrange(150000) for _ in range(rng.randint(0, 30))]
            elif action < 0.85 and len(convs[c]) > 2:          # the client edited the history
                k = rng.randrange(1, len(convs[c]))
                convs[c] = convs[c][:k] + [rng.randrange(150000) for _ in range(rng.randint(1, 10))]
            ids = list(convs[c])
            self.assertEqual(cache.join(ids), gen_line.join_ids(ids), f"step {step}")
            reused += cache.last_reused
        self.assertGreater(reused, 0)

    def test_empty_equal_shorter_and_bad_prompts(self):
        cache = gen_line.GenLineCache()
        self.assertEqual(cache.join([]), "")
        self.assertEqual(cache.join([1, 2, 3]), "1,2,3")
        self.assertEqual(cache.join([1, 2, 3]), "1,2,3")
        self.assertEqual(cache.last_reused, 3)
        self.assertEqual(cache.join([1, 2]), "1,2")             # a shorter one is not an extension
        self.assertEqual(cache.last_reused, 0)
        with self.assertRaises(ValueError):
            cache.join([1, 2, 3, "x"])
        self.assertEqual(cache.join([1, 2, 3, 4]), "1,2,3,4")
        self.assertEqual(cache.join((9, 8)), "9,8")


class EngineLine(unittest.TestCase):
    def run_prompts(self, prompts):
        with tempfile.TemporaryDirectory() as tmp:
            script, log = Path(tmp) / "engine.py", Path(tmp) / "got.txt"
            script.write_text(FAKE, encoding="utf-8")
            real = server.subprocess.Popen
            with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                eng = server.StrataEngine("strata", ["--log", str(log)])
            try:
                for ids in prompts:
                    self.assertEqual([t for t in eng.generate(ids, 8, {}, threading.Event()) if t is not None], [101, 102])
                return log.read_bytes()
            finally:
                eng.close()

    def test_the_engine_gets_the_same_bytes_with_the_cache_on(self):
        rng = random.Random(3)
        base = [rng.randrange(150000) for _ in range(500)]
        prompts = [base, base + [7, 8, 9], [5, 6], base + [7, 8, 9, 10] + [4] * 20, base[:100] + [1]]
        off = self.run_prompts(prompts)
        with mock.patch.object(gen_line, "ON", True):
            on = self.run_prompts(prompts)
        self.assertEqual(on, off)
        self.assertEqual(off.count(b"\n"), len(prompts))


if __name__ == "__main__":
    unittest.main()
