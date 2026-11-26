# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Consistent image and vector exports for analysis figures."""

from __future__ import annotations

from pathlib import Path


def save_analysis_figure(figure, path: str | Path, **savefig_kwargs) -> str:
    """Save the requested image plus an SVG with editable text beside it.

    Lines, labels, and shapes remain vector graphics. Image-based plots such as
    spectrograms retain their embedded image data within the SVG.
    """
    import matplotlib

    path = Path(path)
    figure.savefig(path, **savefig_kwargs)
    svg_path = path.with_suffix(".svg")
    if svg_path != path:
        svg_kwargs = dict(savefig_kwargs)
        svg_kwargs["format"] = "svg"
        with matplotlib.rc_context({"svg.fonttype": "none"}):
            figure.savefig(svg_path, **svg_kwargs)
    return str(svg_path)
