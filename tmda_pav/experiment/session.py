# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Validate identifiers used to construct protocol output paths."""


def clean_identifier(value: str) -> str:
    """Replace unsafe filename characters and reject an empty identifier."""
    cleaned = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value.strip()
    ).strip("._")
    if not cleaned:
        raise ValueError("Environment, subject, and session IDs must not be empty.")
    return cleaned
