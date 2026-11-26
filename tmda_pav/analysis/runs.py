# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Isolated analysis batches and mergeable, one-row-per-subject summaries."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import uuid

import numpy as np
import pandas as pd

from .recording_metadata import parse_recording_metadata
from .recordings import natural_text_key
from .tables import safe_column_token


IDENTITY_KEYS = {
    "environment", "subject", "session", "suffix", "run_dir", "run_number",
    "run_date", "task_name", "label", "source_path", "fif_path",
}


def column_token(value):
    """Keep readable tokens without conflating punctuation-distinct labels."""
    if isinstance(value, (float, np.floating)) and math.isfinite(value):
        value = f"{value:.12g}"
    text = str(value)
    token = safe_column_token(text) or "empty"
    if token != text or "__" in text:
        token += "_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return token


def table_summary_metrics(table, *, dimensions, exclude=()):
    """Flatten condition/block/axis rows without averaging their measurements."""
    metrics = {}
    ignored = set(dimensions) | set(exclude)
    for _, row in table.iterrows():
        prefix = "__".join(f"{key}_{column_token(row[key])}" for key in dimensions)
        for key, value in row.items():
            if key in ignored or not pd.api.types.is_scalar(value):
                continue
            name = f"{prefix}__{column_token(key)}" if prefix else column_token(key)
            if name in metrics:
                raise ValueError(f"Duplicate summary row/metric: {name}")
            metrics[name] = value
    return metrics


def result_metrics(result):
    """Extract scalar outputs plus explicit detailed summaries; never flatten files."""
    metrics = {}
    for key, value in result.items():
        if key in IDENTITY_KEYS or key.endswith(("_path", "_png", "_svg", "_csv", "_file", "_dir")):
            continue
        if pd.api.types.is_scalar(value):
            metrics[key] = value
    metrics.update(result.get("summary_metrics", {}))
    metrics.update({"behavior__" + key: value for key, value in result.get("behavior_metrics", {}).items()})
    return metrics


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def _write_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(value), handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_csv(path, table):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        table.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _record_sort(record):
    metadata = record["metadata"]
    return (natural_text_key(metadata.get("run_date", "")),
            natural_text_key(metadata.get("run_number", "")),
            natural_text_key(record["source_relative_path"]))


def subject_summary(records, analysis_key):
    """One participant row across environments; suffix-first groups keep all files.

    Repeat numbers are ordered by recording date/iteration/path, never by success
    or input selection order. No values are averaged across selected recordings.
    """
    groups = defaultdict(list)
    for record in records:
        meta = record["metadata"]
        group = tuple(str(meta.get(key) or "") for key in
                      ("subject", "environment", "session", "suffix", "task_name"))
        groups[group].append(record)
    subjects = {}
    keys = []
    for group, members in sorted(groups.items(), key=lambda item: tuple(natural_text_key(key) for key in item[0])):
        subject, environment, session, suffix, task = group
        row = subjects.setdefault(subject, {"subject": subject})
        def label(value):
            if not value:
                return "none"
            return column_token(value) + ("_" + hashlib.sha256(b"none").hexdigest()[:8] if value == "none" else "")
        base = (f"suffix_{label(suffix)}__environment_{label(environment)}__"
                f"session_{label(session)}__task_{label(task)}__analysis_{column_token(analysis_key)}")
        for repeat, record in enumerate(sorted(members, key=_record_sort), 1):
            prefix = base if repeat == 1 else f"{base}__repeat_{repeat:02d}"
            meta = record["metadata"]
            values = {"source_file": record["source_relative_path"], "run_number": meta.get("run_number"),
                      "run_date": meta.get("run_date"), "analysis_status": record["status"],
                      "identity_warning": meta.get("identity_warning", ""),
                      "analysis_error": record.get("error", ""), **record.get("metrics", {})}
            for metric, value in values.items():
                column = prefix + "__" + metric
                if column in row:
                    raise ValueError(f"A recording would overwrite summary column {column}")
                row[column] = value
                keys.append({"subject": subject, "column": column, "metric": metric,
                             "source_path": record["source_path"], "repeat": repeat, **meta})
    table = pd.DataFrame([subjects[key] for key in sorted(subjects, key=natural_text_key)])
    if len(table.columns):
        table = table.reindex(columns=["subject", *sorted(set(table.columns) - {"subject"}, key=natural_text_key)])
    return table, keys


class AnalysisRun:
    """Allocate a unique batch folder only after the input selection is confirmed."""

    def __init__(self, output_root, analysis_key, sources, database_dir, *, settings=None):
        self.analysis_key = analysis_key
        self.database_dir = os.path.abspath(os.path.expanduser(database_dir))
        self.created = datetime.now(timezone.utc)
        parent = os.path.join(os.path.abspath(os.path.expanduser(output_root)), column_token(analysis_key))
        os.makedirs(parent, exist_ok=True)
        while True:
            name = self.created.strftime("%Y-%m-%d_%H%M%S_%fZ_") + uuid.uuid4().hex[:8]
            self.path = os.path.join(parent, name)
            try:
                os.mkdir(self.path)
                break
            except FileExistsError:
                continue
        self.settings = settings or {}
        self.errors = []
        self.status = "running"
        self.finished_at = None
        self.records = []
        for source in dict.fromkeys(map(os.path.abspath, sources)):
            meta = parse_recording_metadata(source, self.database_dir, inspect_latency=False)
            if source.lower().endswith((".fif", ".fif.gz")):
                meta["audio_event_timing_status"] = "Not inspected"
            relative = os.path.relpath(source, self.database_dir)
            if relative.startswith("..") or len(relative.split(os.sep)) < 4:
                meta["subject"] = "unidentified_" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:10]
                meta["identity_warning"] = "Source is outside the recognized Data folder layout"
            self.records.append({"source_path": source, "source_relative_path": relative.replace(os.sep, "/"),
                                 "metadata": meta, "status": "pending", "error": "", "metrics": {}, "outputs": {}})
        self.checkpoint()

    def recording_directory(self, index):
        meta = self.records[index]["metadata"]
        name = f"{index + 1:04d}_{column_token(meta['subject'])[:32]}_{column_token(meta.get('suffix') or 'none')[:32]}"
        path = os.path.join(self.path, "recordings", name)
        os.makedirs(path, exist_ok=True)
        return path

    def record_result(self, index, result):
        if not result:
            raise ValueError("Analysis returned no usable results")
        record = self.records[index]
        for key in ("audio_event_timing_status", "audio_latency_correction_ms", "audio_latency_laptop_id", "audio_latency_application_stage"):
            if key in result:
                record["metadata"][key] = result[key]
        record.update(status="completed", metrics=result_metrics(result),
                      outputs={key: value for key, value in result.items()
                               if key not in IDENTITY_KEYS and isinstance(value, str) and key.endswith(("_path", "_png", "_svg", "_csv"))})
        self.checkpoint()

    def record_failure(self, index, error):
        record = self.records[index]
        record.update(status="failed", error=str(error), metrics={})
        self.errors.append({"source_path": record["source_path"], "error": str(error)})
        self.checkpoint()

    def record_error(self, source, error):
        self.errors.append({"source_path": source, "error": str(error)})
        self.checkpoint()

    def checkpoint(self):
        manifest = {"schema_version": 1, "analysis_key": self.analysis_key,
                    "created_at_utc": self.created.isoformat(), "finished_at_utc": self.finished_at,
                    "computer_name": platform.node(), "database_dir": self.database_dir,
                    "status": self.status, "settings": self.settings,
                    "records": self.records, "errors": self.errors}
        _write_json(os.path.join(self.path, "analysis_run.json"), manifest)

    def finish(self):
        self.status = "completed_with_errors" if self.errors else "completed"
        self.finished_at = datetime.now(timezone.utc).isoformat()
        table, columns = subject_summary(self.records, self.analysis_key)
        _write_csv(os.path.join(self.path, "subjects_summary.csv"), table)
        _write_json(os.path.join(self.path, "summary_columns.json"), columns)
        _write_csv(os.path.join(self.path, "recordings.csv"), pd.DataFrame([
            {**record["metadata"], "source_path": record["source_path"],
             "analysis_status": record["status"], "analysis_error": record["error"]}
            for record in self.records
        ]))
        if self.errors:
            _write_csv(os.path.join(self.path, "analysis_failures.csv"), pd.DataFrame(self.errors))
        self.checkpoint()
        print(f"Analysis run: {self.path}")
        print(f"Subject summary: {os.path.join(self.path, 'subjects_summary.csv')}")
        return self.path
