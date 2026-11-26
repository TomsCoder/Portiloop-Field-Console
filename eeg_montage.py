# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Inspect montage/reference and write new rereferenced FIF files in Data."""

from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fif", nargs="*")
    parser.add_argument("--database-dir", required=True)
    parser.add_argument("--search-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--reference", nargs="+", help="New reference electrodes, e.g. TP9 TP10; use 'average' for all EEG.")
    parser.add_argument("--source-reference", help="Explicitly correct/specify the current single reference, e.g. Cz.")
    parser.add_argument("--confirm-source-reference", action="store_true")
    args = parser.parse_args(argv)
    paths = args.fif
    if not paths:
        if args.all and not args.select:
            from tmda_pav.analysis.recordings import discover_paths
            paths = discover_paths("eeg_montage", args.database_dir, search_dir=args.search_dir)
        else:
            from tmda_pav.ui.recording_selector import select_recordings
            paths = list(select_recordings("eeg_montage", args.database_dir, search_dir=args.search_dir).paths)
    if not paths:
        print("No recordings selected; no files changed.")
        return
    if args.reference:
        from tmda_pav.analysis.rereference import rereference_fif
        from tmda_pav.analysis.runs import AnalysisRun
        target = "average" if args.reference == ["average"] else args.reference
        run = AnalysisRun(args.output_dir or os.path.join(args.database_dir, "_derivatives"),
                          "eeg_montage", paths, args.database_dir,
                          settings={"reference": target, "source_reference": args.source_reference})
        failures = []
        for index, path in enumerate(paths):
            try:
                result = rereference_fif(path, reference_channels=target,
                                        source_reference=args.source_reference,
                                        confirm_source_reference=args.confirm_source_reference)
                run.record_result(index, {**result, "summary_metrics": {"reference": target}})
                print("Saved: " + result["fif_path"])
            except Exception as exc:
                run.record_failure(index, exc)
                failures.append(str(exc))
                print(f"ERROR: {path}: {exc}")
        run.finish()
        if failures:
            raise SystemExit(f"Rereferencing failed for {len(failures)} of {len(paths)} recordings.")
        return
    from PySide6.QtWidgets import QApplication
    from tmda_pav.ui.eeg_reference import EEGReferenceDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    dialog = EEGReferenceDialog(paths)
    dialog.exec()


if __name__ == "__main__":
    main()
