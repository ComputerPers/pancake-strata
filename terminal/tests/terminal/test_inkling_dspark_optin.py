"""STRATA_INK_DSPARK (serve/inkling_kind.py, off by default): off = the DFlash 2 rule untouched; on = `--draft on --dspark <file>` and STRATA_INK_DRAFTER=dspark for
the engine, with the file found beside the model or named."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import inkling_family  # noqa: E402
from serve import inkling_kind  # noqa: E402


class DsparkOptIn(unittest.TestCase):
    def cfg(self, folder, **more):
        return {"arch": "inkling2_loop", "args": ["--native", str(Path(folder) / "m.strata")], **more}

    def env(self, **values):
        return mock.patch.dict("os.environ", {"STRATA_INK_DSPARK": "", "STRATA_INK_DRAFTER": "", **values})

    def test_off_by_default_and_for_the_off_words(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / inkling_family.MTP_FILE).write_bytes(b"x")
            for value in ("", "0", "off", "false", "none"):
                with self.env(STRATA_INK_DSPARK=value):
                    args = inkling_kind.engine_args(self.cfg(td), announce=False)
                    engine_env = inkling_kind.with_dspark_env(self.cfg(td), {})
                self.assertNotIn("--dspark", args, value)
                self.assertEqual(args[args.index("--draft") + 1], "off", value)
                self.assertEqual(engine_env, {}, value)

    def test_on_finds_the_file_beside_the_model_and_a_path_wins(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self.cfg(td)
            self.assertIsNone(inkling_kind.dspark_optin(cfg, {"STRATA_INK_DSPARK": "1"}))
            mtp, q8 = Path(td) / inkling_family.MTP_FILE, Path(td) / inkling_family.DSPARK_GGUF_FILE
            mtp.write_bytes(b"x")
            self.assertEqual(inkling_kind.dspark_optin(cfg, {"STRATA_INK_DSPARK": "on"}), mtp)
            q8.write_bytes(b"x")
            self.assertEqual(inkling_kind.dspark_optin(cfg, {"STRATA_INK_DSPARK": "true"}), mtp)      # the original file first
            self.assertEqual(inkling_kind.dspark_optin(cfg, {"STRATA_INK_DSPARK": str(q8)}), q8)
            self.assertIsNone(inkling_kind.dspark_optin(cfg, {"STRATA_INK_DSPARK": str(Path(td) / "missing")}))

    def test_on_the_arguments_and_the_engines_environment(self):
        with tempfile.TemporaryDirectory() as td:
            q8 = Path(td) / inkling_family.DSPARK_GGUF_FILE
            q8.write_bytes(b"x")
            with self.env(STRATA_INK_DSPARK="1"):
                args = inkling_kind.engine_args(self.cfg(td), announce=False)
                self.assertEqual(args[args.index("--draft") + 1], "on")
                self.assertEqual(args[args.index("--dspark") + 1], str(q8))
                self.assertEqual(inkling_kind.with_dspark_env(self.cfg(td), {}), {"STRATA_INK_DRAFTER": "dspark"})
                # a run config that names a drafting mode, or a person who asks for another drafter, is not overridden
                own = self.cfg(td)
                own["args"] += ["--draft", "off"]
                self.assertNotIn("--dspark", inkling_kind.engine_args(own, announce=False))
                self.assertEqual(inkling_kind.with_dspark_env(own, {}), {})
                other = self.cfg(td, env={"STRATA_INK_DRAFTER": "dflash2"})
                self.assertNotIn("--dspark", inkling_kind.engine_args(other, announce=False))
                self.assertEqual(inkling_kind.with_dspark_env(other, {}), {})
                q8.unlink()                                            # no file: the default rule
                args = inkling_kind.engine_args(self.cfg(td), announce=False)
                self.assertEqual(args[args.index("--draft") + 1], "off")


if __name__ == "__main__":
    unittest.main()
