# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Create auditable latency-corrected copies of older MMN FIF recordings."""

from __future__ import annotations

import argparse
import os
from tmda_pav.analysis.runs import AnalysisRun

from tmda_pav.config.laptop import load_laptop_audio_latency
from tmda_pav.recording.audio_latency_correction import (
    DEFAULT_MMN_AUDIO_LABELS,
    apply_audio_latency_to_fif,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Shift auditory events to a selected laptop calibration while preserving "
            "the original FIF and recording an audit trail."
        )
    )
    parser.add_argument("fif", nargs="*", help="One or more FIF files to correct; otherwise open the recording table.")
    parser.add_argument("--select", action="store_true", help="Confirm files in the shared recording table.")
    parser.add_argument("--all", action="store_true", help="Use every matching EEG recording without a window.")
    parser.add_argument("--search-dir", default=None)
    parser.add_argument("--output-dir", default=None, help="Root for the isolated correction report; corrected EEG copies remain beside the originals.")
    parser.add_argument("--database-dir", required=True)
    parser.add_argument("--laptop-id", required=True)
    parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        help="Auditory annotation to shift; repeat for multiple labels.",
    )
    parser.add_argument(
        "--assume-uncorrected",
        action="store_true",
        help="Confirm that legacy files without audit metadata currently use 0 ms.",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    paths = list(args.fif)
    if not paths:
        if args.all and not args.select:
            from tmda_pav.analysis.recordings import discover_paths
            paths = discover_paths("apply_audio_latency", args.database_dir, search_dir=args.search_dir)
        else:
            from tmda_pav.ui.recording_selector import select_recordings
            paths = list(select_recordings("apply_audio_latency", args.database_dir, search_dir=args.search_dir).paths)
        if not paths:
            print("No recordings selected; no files were changed.")
            return
    calibration = load_laptop_audio_latency(args.database_dir, args.laptop_id)
    target_ms = float(calibration["mean_delay_ms"])
    labels = args.labels or list(DEFAULT_MMN_AUDIO_LABELS)
    run = AnalysisRun(args.output_dir or os.path.join(args.database_dir, "_derivatives"),
                      "apply_audio_latency", paths, args.database_dir,
                      settings={"laptop_id": args.laptop_id, "target_correction_ms": target_ms})
    failures = []
    for index, record in enumerate(run.records):
        path = record["source_path"]
        try:
            result = apply_audio_latency_to_fif(
                path,
                target_correction_ms=target_ms,
                calibration=calibration,
                auditory_labels=labels,
                assume_uncorrected=bool(args.assume_uncorrected),
            )
        except Exception as exc:
            run.record_failure(index, exc)
            failures.append((path, str(exc)))
            print(f"ERROR: {path}: {exc}")
            continue
        run.record_result(index, {"corrected_fif_path": result["fif_path"], "sidecar_path": result["sidecar_path"],
                                  "summary_metrics": {key: result["audit"].get(key) for key in (
                                      "previous_correction_ms", "correction_ms", "correction_delta_ms",
                                      "corrected_annotation_count", "moved_stim_samples", "laptop_id")}})
        print(f"Corrected copy: {result['fif_path']}")
        print(f"Audit sidecar:  {result['sidecar_path']}")
        print(
            "Applied delta:  "
            f"{result['audit']['correction_delta_ms']:.3f} ms "
            f"to {result['audit']['corrected_annotation_count']} annotations"
        )
    run.finish()
    if failures:
        raise SystemExit(
            f"Audio-latency correction failed for {len(failures)} of "
            f"{len(paths)} selected file(s)."
        )


if __name__ == "__main__":
    main()
