# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Shared settings file for the experiment console and its live monitor."""

import json
import os
import tempfile

DEFAULT_CONSOLE_SETTINGS = os.path.expanduser("~/.fatiguemmn_console.json")


def read_console_settings(path):
    try:
        with open(path, encoding="utf-8") as handle:
            settings = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("Console settings must be an object.")
    return settings


def update_console_settings(path, **updates):
    settings = {**read_console_settings(path), **updates}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=os.path.dirname(os.path.abspath(path)), delete=False) as handle:
        temporary = handle.name
        try:
            json.dump(settings, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
