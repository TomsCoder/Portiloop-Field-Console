# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Checks for the shareable single-file Portiloop setup console."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "tools" / "build_portiloop_setup_standalone.py"
STANDALONE = ROOT / "dist" / "portiloop_setup_standalone.py"


class PortiloopStandaloneTests(unittest.TestCase):
    def test_generated_script_is_current_and_runs_without_project_package(self):
        check = subprocess.run(
            [sys.executable, str(BUILDER), "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(check.returncode, 0, check.stderr or check.stdout)
        generated_source = STANDALONE.read_text(encoding="utf-8")
        self.assertNotIn("def prompt_session_ids", generated_source)
        self.assertIn(
            'environment_id = args.environment_id or "Standalone"',
            generated_source,
        )

        with tempfile.TemporaryDirectory() as temporary_dir:
            isolated_script = Path(temporary_dir) / STANDALONE.name
            shutil.copy2(STANDALONE, isolated_script)
            result = subprocess.run(
                [sys.executable, str(isolated_script), "--bundle-self-test"],
                cwd=temporary_dir,
                env=dict(os.environ),
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        self.assertIn("Standalone bundle OK: 13 embedded modules", result.stdout)


if __name__ == "__main__":
    unittest.main()
