"""STRATA_SERVER_CPUS (serve/aux_placement.py): off by default; when on, the server's threads move and its children get the CPUs
back.  Fake affinity calls and a fake sysfs only."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import aux_placement  # noqa: E402


class Placement(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(aux_placement, "_engine_cpus", None)
        p.start()
        self.addCleanup(p.stop)

    def sysfs(self, d, layout):
        """layout: {cpu: (package, core)}"""
        for cpu, (pkg, core) in layout.items():
            t = Path(d) / "devices/system/cpu" / f"cpu{cpu}" / "topology"
            t.mkdir(parents=True)
            (t / "physical_package_id").write_text(str(pkg))
            (t / "core_id").write_text(str(core))
        return Path(d)

    def test_cpu_lists(self):
        self.assertEqual(aux_placement.parse_cpu_list("24,26-27"), {24, 26, 27})
        for bad in ("a", "5-3", "-1"):
            with self.assertRaises(ValueError):
                aux_placement.parse_cpu_list(bad)

    def test_off_is_the_default_and_changes_nothing(self):
        said = []
        with mock.patch.object(os, "sched_setaffinity", create=True) as setter:
            for env in ({}, {"STRATA_SERVER_CPUS": ""}, {"STRATA_SERVER_CPUS": "off"}, {"STRATA_SERVER_CPUS": "0"}):
                self.assertEqual(aux_placement.apply(env=env, say=said.append), set())
            setter.assert_not_called()
        self.assertEqual(said, [])
        self.assertIsNone(aux_placement.engine_cpus())
        self.assertIsNone(aux_placement.give_back(None))

    def test_auto_takes_the_siblings_of_the_host_core_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, {0: (0, 0), 1: (0, 1), 2: (0, 2), 16: (0, 0), 17: (0, 1), 18: (0, 2)})
            self.assertEqual(aux_placement.plan("auto", {0, 1, 2, 16, 17, 18}, root)[0], {16})

    def test_auto_without_siblings_or_topology_does_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.sysfs(d, {0: (0, 0), 1: (0, 1)})
            self.assertEqual(aux_placement.plan("auto", {0, 1}, root)[0], set())
            self.assertEqual(aux_placement.plan("auto", {0, 1}, Path(d) / "missing")[0], set())

    def test_a_list_is_cut_to_the_allowed_cpus(self):
        self.assertEqual(aux_placement.plan("2-4,9", {0, 1, 2, 3})[0], {2, 3})
        self.assertEqual(aux_placement.plan("9", {0, 1})[0], set())
        self.assertEqual(aux_placement.plan("zzz", {0, 1})[0], set())

    def test_apply_moves_every_thread_and_children_get_the_cpus_back(self):
        moved, said = [], []
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(os, "sched_getaffinity", create=True, return_value={0, 1, 2, 3}), \
                mock.patch.object(os, "sched_setaffinity", create=True, side_effect=lambda t, c: moved.append((t, set(c)))), \
                mock.patch.object(aux_placement, "_tids", return_value=[11, 12]):
            self.assertEqual(aux_placement.apply(env={"STRATA_SERVER_CPUS": "3"}, say=said.append), {3})
            self.assertEqual(moved, [(11, {3}), (12, {3})])
            self.assertEqual(aux_placement.engine_cpus(), {0, 1, 2, 3})
            moved.clear()
            order = []
            aux_placement.give_back(lambda: order.append(list(moved)))()
            self.assertEqual(order, [[(0, {0, 1, 2, 3})]])       # restored first, so a replica's own pinning still wins
        self.assertEqual(len(said), 1)
        self.assertIn("STRATA_SERVER_CPUS=3: on", said[0])

    def test_nothing_to_move_to_is_said_and_children_are_untouched(self):
        said = []
        with mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(os, "sched_getaffinity", create=True, return_value={0, 1}), \
                mock.patch.object(os, "sched_setaffinity", create=True) as setter:
            self.assertEqual(aux_placement.apply(env={"STRATA_SERVER_CPUS": "9"}, say=said.append), set())
            setter.assert_not_called()
        self.assertIn("nothing moved", said[0])
        self.assertIsNone(aux_placement.engine_cpus())


if __name__ == "__main__":
    unittest.main()
