# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Context labels for exported recording-level and subject-wide tables."""

from __future__ import annotations

import pandas as pd


def safe_column_token(value) -> str:
    """Make stable, readable tokens for wide CSV column names."""
    token = str(value).strip().replace(" - ", "_minus_").replace(" ", "_")
    return "".join(character for character in token if character.isalnum() or character in "_-")


def recording_column_prefix(metadata: dict) -> str:
    """Label measurement columns with the Session ID and task suffix."""
    session = safe_column_token(metadata.get("session") or "unknown")
    suffix = safe_column_token(metadata.get("suffix") or "none")
    return f"session_{session}__suffix_{suffix}"


def contextualize_metric_columns(
    table: pd.DataFrame,
    metadata: dict,
    *,
    identifier_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Prefix measurement columns while retaining row identifiers and provenance."""
    identifiers = set(metadata) | {
        "fif_path", "cluster", "condition", "block_idx", "block_index",
        "time_ms", "frequency_hz",
    } | set(identifier_columns)
    prefix = recording_column_prefix(metadata)
    return table.rename(columns={
        column: f"{prefix}__{column}"
        for column in table.columns if column not in identifiers
    })
