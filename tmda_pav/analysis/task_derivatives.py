# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Single-outcome MMN derivatives: P1-N1-P2 obligatory responses and active-MMN behavior."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from tmda_pav.config.database import default_database_dir
from tmda_pav.analysis.mmn_behavior import analyze_mmn_behavior
from tmda_pav.analysis.standard_erp import analyze_standard_erp
from tmda_pav.analysis.standard_erp_group import finalize_standard_erp
from tmda_pav.analysis.erp_settings import load_erp_settings
from tmda_pav.analysis.recordings import discover_paths
from tmda_pav.analysis.runs import AnalysisRun


ERP_OUTCOMES = {"mmn_standard_erp"}


@dataclass(frozen=True)
class OutcomeSpec:
    key: str
    task: str
    source_kind: str
    source_pattern: str
    title: str
    analyze: Callable[..., dict]
    finalize: Callable | None = None


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return token.strip("_.-") or "recording"


def _run_token(source_path: str, database_dir: str) -> str:
    run_dir = os.path.dirname(os.path.abspath(source_path))
    try:
        relative = os.path.relpath(run_dir, os.path.abspath(database_dir))
    except ValueError:
        relative = os.path.basename(run_dir)
    if relative.startswith(".."):
        relative = os.path.basename(run_dir)
    return "__".join(_safe_token(part) for part in relative.split(os.sep))


OUTCOMES = {
    "mmn_standard_erp": OutcomeSpec(
        "mmn_standard_erp", "mmn", "fif", "*_raw.fif",
        "Standard P1-N1-P2", analyze_standard_erp, finalize_standard_erp,
    ),
    "mmn_behavior": OutcomeSpec(
        "mmn_behavior", "mmn", "behavior", "*behavior.csv",
        "Active MMN behavior", analyze_mmn_behavior,
    ),
}


def _discover_sources(spec: OutcomeSpec, search_dir: str, database_dir: str | None = None) -> list[str]:
    return discover_paths(spec.key, database_dir or search_dir, search_dir=search_dir)


def _choose_sources(spec: OutcomeSpec, search_dir: str, database_dir: str | None = None):
    from tmda_pav.ui.recording_selector import select_recordings

    return select_recordings(spec.key, database_dir or search_dir, search_dir=search_dir)


def build_parser(outcome_key: str, *, script_dir: str) -> argparse.ArgumentParser:
    spec = OUTCOMES[outcome_key]
    parser = argparse.ArgumentParser(description=f"Create the {spec.title} derivative.")
    parser.add_argument("inputs", nargs="*", help="Recording files to analyze")
    parser.add_argument(
        "--database-dir",
        default=default_database_dir(script_dir),
        help="Database root containing Environment/Subject/Session folders",
    )
    parser.add_argument(
        "--search-dir",
        default=None,
        help="Limit automatic discovery to this session or folder",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Root derivatives folder (default: DATABASE/_derivatives)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze every matching recording under the selected search folder",
    )
    parser.add_argument("--select", action="store_true", help="Confirm matching recordings in the shared table, including when --all is supplied.")
    if outcome_key in ERP_OUTCOMES:
        parser.add_argument("--analysis-parameters", default=None, help="JSON with ERP scoring windows and resampling settings.")
    return parser


def run_outcome(outcome_key: str, argv=None, *, script_dir: str | None = None) -> list[dict]:
    """Run one narrowly scoped derivative script and return per-recording summaries."""
    if outcome_key not in OUTCOMES:
        raise ValueError(f"Unknown derivative outcome: {outcome_key}")
    script_dir = script_dir or os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    args = build_parser(outcome_key, script_dir=script_dir).parse_args(argv)
    erp_settings = load_erp_settings(args.analysis_parameters) if outcome_key in ERP_OUTCOMES else None

    spec = OUTCOMES[outcome_key]
    database_dir = os.path.abspath(os.path.expanduser(args.database_dir))
    search_dir = os.path.abspath(os.path.expanduser(args.search_dir or database_dir))
    if args.inputs:
        sources = [os.path.abspath(os.path.expanduser(path)) for path in args.inputs]
    elif args.all and not args.select:
        sources = _discover_sources(spec, search_dir, database_dir)
    else:
        selection = _choose_sources(spec, search_dir, database_dir)
        sources = list(selection.paths)
        database_dir = selection.database_dir or database_dir
    if not sources:
        if args.all and not args.select:
            raise FileNotFoundError(
                f"No {spec.task.upper()} {spec.source_kind} recordings were found under {search_dir}."
            )
        print("Analysis cancelled; no recordings selected.")
        return []

    derivatives_root = os.path.abspath(
        os.path.expanduser(args.output_dir or os.path.join(database_dir, "_derivatives"))
    )
    run = AnalysisRun(derivatives_root, outcome_key, sources, database_dir,
                      settings={"erp": erp_settings.as_dict()} if erp_settings is not None else {})
    outcome_dir = run.path
    summaries = []
    failures = []
    for index, record in enumerate(run.records):
        source_path = record["source_path"]
        try:
            summary = spec.analyze(
                source_path,
                run.recording_directory(index),
                _run_token(source_path, database_dir),
                database_dir=database_dir,
                **({"analysis_settings": erp_settings} if erp_settings is not None else {}),
            )
            run.record_result(index, summary)
            if outcome_key == "mmn_standard_erp":
                summary["subject"] = record["metadata"]["subject"]
            summary["analysis_run_dir"] = run.path
            summaries.append(summary)
            print(f"Saved {summary['figure_path']}")
        except Exception as exc:
            run.record_failure(index, exc)
            failures.append((source_path, str(exc)))
            print(f"[ERROR] {source_path}: {exc}")

    finalize_error = None
    if spec.finalize is not None and summaries:
        try:
            spec.finalize(summaries, outcome_dir, erp_settings, args)
        except Exception as exc:
            run.record_error("batch derivative outputs", exc)
            finalize_error = exc
        finally:
            by_path = {summary["source_path"]: summary for summary in summaries}
            for index, record in enumerate(run.records):
                if record["source_path"] in by_path:
                    run.record_result(index, by_path[record["source_path"]])
    run.finish()
    summary_path = os.path.join(outcome_dir, f"{outcome_key}_analysis_summary.csv")
    if summaries:
        pd.DataFrame([{key: value for key, value in summary.items() if key != "summary_metrics" and not key.startswith("_")}
                      for summary in summaries]).to_csv(summary_path, index=False)
        print(f"Saved {summary_path}")
    if failures:
        failure_path = os.path.join(outcome_dir, f"{outcome_key}_analysis_failures.csv")
        pd.DataFrame(failures, columns=["source_path", "error"]).to_csv(
            failure_path, index=False
        )
        raise RuntimeError(
            f"{len(failures)} of {len(sources)} recording(s) failed. See {failure_path}."
        )
    if finalize_error is not None:
        raise RuntimeError(f"Per-recording outputs were retained, but the batch analysis failed: {finalize_error}") from finalize_error
    return summaries
