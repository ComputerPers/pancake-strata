"""STRATA_LOOKUP_DT_DEFAULT (serve/qwen4_kind.lookup_dt_args, off by default): the flags only with the switch, only for the measured case, never over the
person's own lookup setting."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve import qwen4_kind  # noqa: E402

FLAGS = list(qwen4_kind.LOOKUP_DT_ARGS)
START = ["--native", "trunk.gguf", "--mtp", "mtp.gguf", "--spec", "4"]


class LookupDefault(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.exe = str(Path(folder.name) / "strata")
        Path(self.exe).write_bytes(b"\0--lookup-sizes\0")
        self.old = str(Path(folder.name) / "old")
        Path(self.old).write_bytes(b"\0--lookup-max-t\0")

    def plan(self, args=START, *, switch="1", archs=("gfx1100",), build="UD-IQ4_XS", exe=None, **cfg):
        cfg = {"backend": "hip", **cfg}
        with mock.patch.dict("os.environ", {"STRATA_LOOKUP_DT_DEFAULT": switch}), \
                mock.patch.object(qwen4_kind, "is_strata_build", lambda cfg: False):
            import os
            os.environ.pop("STRATA_LOOKUP_MAX_T", None)
            return qwen4_kind.lookup_dt_args(cfg, list(args), build, exe or self.exe, archs=list(archs), announce=False)

    def test_off_by_default_and_for_other_words(self):
        for switch in ("", "0", "yes"):
            self.assertEqual(self.plan(switch=switch), [], switch)

    def test_on_for_the_measured_case(self):
        self.assertEqual(self.plan(), FLAGS)
        self.assertEqual(self.plan(START[:-2]), FLAGS)                       # no --spec named: the GGUF start's 3
        self.assertEqual(self.plan(switch="", env={"STRATA_LOOKUP_DT_DEFAULT": "1"}), FLAGS)

    def test_nothing_elsewhere(self):
        self.assertEqual(self.plan(backend="cuda"), [])
        self.assertEqual(self.plan(build="UD-Q4_K_XL"), [])
        self.assertEqual(self.plan(archs=()), [])
        self.assertEqual(self.plan(archs=("gfx1100", "gfx1201")), [])
        self.assertEqual(self.plan(["--native", "trunk.gguf", "--spec", "4"]), [])     # no draft layer
        self.assertEqual(self.plan(START + ["--spec", "6"]), [])
        self.assertEqual(self.plan(exe=self.old), [])

    def test_the_persons_own_setting_wins(self):
        self.assertEqual(self.plan(START + ["--lookup-max-t", "0"]), [])
        self.assertEqual(self.plan(START + ["--lookup-sizes", "8"]), [])
        self.assertEqual(self.plan(env={"STRATA_LOOKUP_MAX_T": "0"}), [])

    def test_the_line_says_it_is_lossy(self):
        said = []
        with mock.patch.dict("os.environ", {"STRATA_LOOKUP_DT_DEFAULT": "1"}), mock.patch.object(qwen4_kind, "is_strata_build", lambda cfg: False), \
                mock.patch("builtins.print", lambda *a, **k: said.append(" ".join(str(x) for x in a))):
            import os
            os.environ.pop("STRATA_LOOKUP_MAX_T", None)
            qwen4_kind.lookup_dt_args({"backend": "hip"}, START, "UD-IQ4_XS", self.exe, archs=["gfx1100"])
        self.assertIn("STRATA_LOOKUP_DT_DEFAULT=1", said[0])
        self.assertIn("LOSSY", said[0])


if __name__ == "__main__":
    unittest.main()
