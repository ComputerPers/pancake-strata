"""serve/test_class_profile.py - STRATA_CLASS_POLICY: the table of prompt families, the key it adds to a GEN line, the switch.

    python -m unittest serve.test_class_profile -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import class_profile  # noqa: E402
from serve.class_profile import ClassProfile  # noqa: E402


def decode(ids):
    """1..26 are letters, 100 and more are numbers."""
    return "".join(chr(96 + t) if 1 <= t <= 26 else str(t - 100) for t in ids)


def head(*tail, step=1):
    return [(i * step) % 26 + 1 for i in range(40)] + list(tail)


class Table(unittest.TestCase):
    def setUp(self):
        self.p = ClassProfile(decode, 8)

    def test_a_new_family_is_never_class_0(self):
        self.assertEqual(self.p.classify(head()), 1)
        for _ in range(4):
            self.p.record(head(), 0)
            self.assertEqual(self.p.classify(head()), 1)
        self.p.record(head(), 0)
        self.assertEqual(self.p.classify(head()), 0)            # the fifth request without reuse

    def test_reuse_makes_class_2_and_brings_a_dead_family_back(self):
        for _ in range(5):
            self.p.record(head(), 0)
        self.p.record(head(), 40)
        self.assertEqual(self.p.classify(head()), 1)            # 0.2: no longer dead
        for _ in range(6):
            self.p.record(head(), 40)
        self.assertEqual(self.p.classify(head()), 2)

    def test_a_date_does_not_make_a_new_family(self):
        monday, tuesday = head(), head()
        monday[3], tuesday[3] = 131, 132
        for ids in (monday, tuesday, head()):
            self.p.record(ids, 0)
        self.assertEqual(len(self.p.families), 1)
        self.assertEqual(self.p.start_of(monday)[3], 0)

    def test_other_prompts_are_other_families(self):
        self.p.record(head(), 0)
        self.p.record(head(step=3), 0)
        self.assertEqual(len(self.p.families), 2)
        self.p.record([1, 2, 3], 0)
        self.p.record([1, 2, 3], 0)                             # shorter than MIN_COMMON: never grouped
        self.assertEqual(len(self.p.families), 4)

    def test_the_least_useful_family_leaves_when_the_table_is_full(self):
        self.p.record(head(), 40)
        for i in range(9):
            self.p.record([i + 1] * 40, 0)
        self.assertEqual(len(self.p.families), 8)
        self.assertEqual(self.p.classify(head()), 2)

    def test_nothing_to_record(self):
        self.p.record([], 0)
        self.p.record(None, 0)
        self.p.record(head(), None)                             # the engine did not say: counts as none
        self.assertEqual([f.reuse for f in self.p.families], [0.0])


class Saved(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = str(Path(self.dir.name) / "classes.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_the_table_survives_a_restart(self):
        p = ClassProfile(decode, 8, self.path)
        for _ in range(5):
            p.record(head(), 0)
        self.assertFalse(Path(self.path).exists())              # not before the first hour
        p.save()
        self.assertEqual(ClassProfile(decode, 8, self.path).classify(head()), 0)

    def test_it_is_written_when_due(self):
        p = ClassProfile(decode, 8, self.path)
        p.next_save = time.time() - 1
        p.record(head(), 0)
        self.assertTrue(Path(self.path).exists())

    def test_old_and_broken_rows_do_not_come_back(self):
        row = {"start": head(), "n": 9, "reuse": 0.0, "seen": time.time()}
        Path(self.path).write_text(json.dumps({"v": 1, "families": [
            {**row, "seen": time.time() - 30 * 86400}, {**row, "n": "x"}, {"n": 3}, 7]}), encoding="utf-8")
        self.assertEqual(ClassProfile(decode, 8, self.path).families, [])
        Path(self.path).write_text("not json", encoding="utf-8")
        self.assertEqual(ClassProfile(decode, 8, self.path).families, [])


class Switch(unittest.TestCase):
    def tearDown(self):
        class_profile.configure({}, decode)

    def test_off_by_default(self):
        said = []
        for env in ({}, {"STRATA_CLASS_POLICY": ""}, {"STRATA_CLASS_POLICY": "0"}, {"STRATA_CLASS_POLICY": "3"}):
            self.assertEqual(class_profile.configure(env, decode, said.append), 0)
            self.assertEqual(class_profile.key({"conversation_class": "1"}, head()), "")
            class_profile.record(head(), 0)
        self.assertEqual(said, [])

    def test_the_key_goes_only_to_an_engine_that_reads_it(self):
        said = []
        self.assertEqual(class_profile.configure({"STRATA_CLASS_POLICY": "2"}, decode, said.append), 2)
        self.assertEqual(len(said), 1)
        self.assertIn("STRATA_CLASS_POLICY=2", said[0])
        for _ in range(5):
            class_profile.record(head(), 0)
        self.assertEqual(class_profile.key({"conversation_class": "1"}, head()), " cls=0")
        self.assertEqual(class_profile.key({}, head()), "")
        self.assertEqual(class_profile.key(None, head()), "")


if __name__ == "__main__":
    unittest.main()
