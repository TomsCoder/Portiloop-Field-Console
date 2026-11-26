# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Build the shareable single-file Portiloop setup console."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "dist" / "portiloop_setup_standalone.py"
ENTRYPOINT = ROOT / "portiloop_setup.py"
MODULE_PATHS = (
    ("tmda_pav.experiment.session", ROOT / "tmda_pav/experiment/session.py"),
    ("tmda_pav.config.laptop", ROOT / "tmda_pav/config/laptop.py"),
    ("tmda_pav.config.database", ROOT / "tmda_pav/config/database.py"),
    ("tmda_pav.config.montage", ROOT / "tmda_pav/config/montage.py"),
    ("tmda_pav.config.console_settings", ROOT / "tmda_pav/config/console_settings.py"),
    ("tmda_pav.recording.lsl", ROOT / "tmda_pav/recording/lsl.py"),
    ("tmda_pav.recording.band_power", ROOT / "tmda_pav/recording/band_power.py"),
    ("tmda_pav.setup.scaling", ROOT / "tmda_pav/setup/scaling.py"),
    ("tmda_pav.setup.receiver", ROOT / "tmda_pav/setup/receiver.py"),
    ("tmda_pav.setup.oscillation_panel", ROOT / "tmda_pav/setup/oscillation_panel.py"),
    ("tmda_pav.setup.scalp_map", ROOT / "tmda_pav/setup/scalp_map.py"),
    ("tmda_pav.ui.theme", ROOT / "tmda_pav/ui/theme.py"),
    ("tmda_pav.ui.montage_editor", ROOT / "tmda_pav/ui/montage_editor.py"),
)
PACKAGES = (
    "tmda_pav",
    "tmda_pav.config",
    "tmda_pav.experiment",
    "tmda_pav.recording",
    "tmda_pav.setup",
    "tmda_pav.ui",
)


def _without_future_import(source: str) -> str:
    return "\n".join(
        line
        for line in source.splitlines()
        if line.strip() != "from __future__ import annotations"
    ) + "\n"


def _standalone_entrypoint_source(source: str) -> str:
    """Remove the ID dialog and supply unobtrusive standalone save identifiers."""
    source = _without_future_import(source)
    prompt_start = source.find("\ndef prompt_session_ids(")
    main_start = source.find("\ndef main():", prompt_start)
    if prompt_start < 0 or main_start < 0:
        raise RuntimeError("Could not locate the setup-console ID prompt for bundling.")
    source = source[:prompt_start] + "\n" + source[main_start:]
    prompted_identifiers = '''    environment_id = args.environment_id
    subject_id = args.subject_id
    session_id = args.session_id
    if not args.quick and (not environment_id or not subject_id or not session_id):
        identifiers = prompt_session_ids(environment_id, subject_id, session_id or "01")
        if identifiers is None:
            return
        environment_id, subject_id, session_id = identifiers
'''
    standalone_identifiers = '''    environment_id = args.environment_id or "Standalone"
    subject_id = args.subject_id or "Setup"
    session_id = args.session_id or "Setup"
'''
    if prompted_identifiers not in source:
        raise RuntimeError("Could not replace the setup-console ID prompt for bundling.")
    return source.replace(prompted_identifiers, standalone_identifiers, 1)


def build_source() -> str:
    """Return a standalone script containing the setup console and local modules."""
    bundled_sources = {
        name: path.read_text(encoding="utf-8")
        for name, path in MODULE_PATHS
    }
    entrypoint_source = _standalone_entrypoint_source(
        ENTRYPOINT.read_text(encoding="utf-8")
    )
    header = '''# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Standalone Portiloop setup and signal-quality console.

Generated from the modular TMDA-PAV source. Do not edit this generated file;
run ``python tools/build_portiloop_setup_standalone.py`` in the repository.

Required third-party libraries:
    numpy scipy matplotlib PySide6 pylsl
Optional scalp topography: mne
"""

from __future__ import annotations

import importlib.abc as _bundle_abc
import importlib.util as _bundle_util
import sys as _bundle_sys
import types as _bundle_types

'''
    source_table = f"_BUNDLED_SOURCES = {bundled_sources!r}\n"
    package_table = f"_BUNDLED_PACKAGES = {PACKAGES!r}\n\n"
    loader = '''if "--bundle-self-test" in _bundle_sys.argv:
    for _module_name, _module_source in _BUNDLED_SOURCES.items():
        compile(_module_source, f"<bundled:{_module_name}>", "exec")
    print(f"Standalone bundle OK: {len(_BUNDLED_SOURCES)} embedded modules")
    raise SystemExit(0)


for _package_name in _BUNDLED_PACKAGES:
    if _package_name in _bundle_sys.modules:
        continue
    _package = _bundle_types.ModuleType(_package_name)
    _package.__package__ = _package_name
    _package.__path__ = []
    _bundle_sys.modules[_package_name] = _package


class _BundledModuleFinder(_bundle_abc.MetaPathFinder, _bundle_abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _BUNDLED_SOURCES:
            return _bundle_util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = f"<bundled:{module.__name__}>"
        source = _BUNDLED_SOURCES[module.__name__]
        exec(compile(source, module.__file__, "exec"), module.__dict__)


_bundle_sys.meta_path.insert(0, _BundledModuleFinder())

# The generated application starts below.
'''
    return header + source_table + package_table + loader + entrypoint_source


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when the existing generated file is not current",
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    generated = build_source()
    if args.check:
        try:
            current = output.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"Missing generated file: {output}", file=sys.stderr)
            return 1
        if current != generated:
            print(f"Generated file is out of date: {output}", file=sys.stderr)
            return 1
        print(f"Generated file is current: {output}")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generated, encoding="utf-8")
    print(f"Built standalone setup console: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
