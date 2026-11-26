# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Portable external-audio references shared by task and sequence presets."""

from __future__ import annotations

from copy import deepcopy
import os


def relative_asset_path(path: str, directory: str) -> str:
    try:
        return os.path.relpath(path, directory).replace(os.sep, "/")
    except ValueError:
        return path  # Windows assets on another drive cannot use a relative path.


def portable_task_protocol(protocol: dict, directory: str) -> dict:
    """Keep sound references portable when the Shared tree is moved."""
    def portable(value):
        if isinstance(value, dict):
            return {key: (relative_asset_path(item, directory)
                          if key in {"token_path", "stimulus_wav", "gong_wav"}
                          and isinstance(item, str) and os.path.isabs(item)
                          else portable(item))
                    for key, item in value.items() if key != "source_path"}
        if isinstance(value, list):
            return [portable(item) for item in value]
        return value
    return portable(deepcopy(protocol))
