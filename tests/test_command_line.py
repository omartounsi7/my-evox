"""Tests of the command line's overlays (Phase 8): a YAML file merged over the problem file, its
settings used and the file kept in the run folder. The toy's evaluator and strategies run as
local processes, and the models are fake, so no Docker is needed."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fakes import TOY, FakeLLM
from test_errors import numbered_replies
from test_interrupts import run_script

from my_evox.llm import Ensemble


class OverlayTest(unittest.TestCase):
    def test_an_overlay_sets_the_runs_settings_and_is_kept(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        overlay = folder / "patient.yaml"
        overlay.write_text("strategies:\n  window: 7\n", encoding="utf-8")
        output = folder / "run"
        arguments = [
            str(TOY / "initial_program.py"),
            str(TOY / "evaluator"),
            "--config",
            str(TOY / "problem.yaml"),
            "--overlay",
            str(overlay),
            "--iterations",
            "2",
            "--output",
            str(output),
            "--unsafe-local-evaluation",
            "--unsafe-local-strategies",
        ]
        ensembles = [Ensemble([FakeLLM(numbered_replies(2))]), Ensemble([FakeLLM([])])]
        with (
            mock.patch.object(Ensemble, "from_settings", side_effect=ensembles),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = run_script().main(arguments)
        self.assertEqual(code, 0)
        info = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["window"], 7)
        copied = (output / "overlay_1.yaml").read_text(encoding="utf-8")
        self.assertEqual(copied, "strategies:\n  window: 7\n")


if __name__ == "__main__":
    unittest.main()
