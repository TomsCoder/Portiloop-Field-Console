# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Participant-weighted P1-N1-P2 group traces with auditable condition membership."""

from __future__ import annotations

import hashlib
import json
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from .figures import save_analysis_figure
from .recordings import natural_text_key
from .runs import column_token


def _context(result):
    curve = result["_group_erp"]
    return (str(result.get("environment", "")), str(result.get("session", "")),
            str(result.get("task_name") or result.get("task") or "MMN"), str(result.get("mode", "")),
            str(result.get("reference") or "Unknown"), tuple(curve["cluster"]),
            tuple(tuple(row) for row in curve["montage"]),
            tuple((name, tuple(limits)) for name, limits in curve["windows_ms"].items()))


def _context_id(context):
    return hashlib.sha256(json.dumps(context, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


def group_standard_erp_traces(results):
    """Average repeats within participant before giving each participant one vote.

    Interpolation is restricted to shared time support at the coarsest supplied
    grid. Each condition/suffix uses its available participants, not a forced
    pre/post matched subset. Invalid whole curves are excluded, never zero-filled.
    """
    grouped, membership = {}, []
    seen = set()
    for result in results:
        if "_group_erp" not in result:
            continue
        context = _context(result)
        context_id = _context_id(context)
        source = str(result.get("source_path", ""))
        subject = str(result.get("subject") or "")
        known_subject = subject.casefold() not in {"", "unknown"} and not subject.startswith("unidentified_")
        payload = result["_group_erp"]
        times = np.asarray(payload["times_ms"], dtype=float)
        valid_time = times.ndim == 1 and len(times) >= 2 and np.isfinite(times).all() and np.all(np.diff(times) > 0)
        if valid_time:
            valid_time = np.allclose(np.diff(times), np.median(np.diff(times)), rtol=1e-5, atol=1e-8)
        suffix = str(result.get("suffix") or "")
        for condition, curve in payload["curves"].items():
            curve = np.asarray(curve, dtype=float)
            key = (context_id, os.path.realpath(source), subject, suffix, condition)
            valid = valid_time and curve.shape == times.shape and np.isfinite(curve).all()
            status = ("unidentified participant" if not known_subject else "invalid curve/time axis" if not valid
                      else "duplicate input" if key in seen else "included")
            membership.append(dict(context_id=context_id, source_path=source, subject=subject,
                                   suffix=suffix, condition=condition, status=status,
                                   retained_trials=payload["retained_trials"].get(condition, 0),
                                   reference=context[4], cluster=",".join(context[5])))
            seen.add(key)
            if status == "included":
                grouped.setdefault(context, {}).setdefault((condition, suffix), {}).setdefault(subject, []).append((times, curve))
    rows, subject_rows = [], []
    for context, conditions in grouped.items():
        context_id = _context_id(context)
        for (condition, suffix), participants in conditions.items():
            all_times = [times for repeats in participants.values() for times, _ in repeats]
            grid = max(all_times, key=lambda values: np.median(np.diff(values)))
            grid = grid[(grid >= max(values[0] for values in all_times)) & (grid <= min(values[-1] for values in all_times))]
            if len(grid) < 2:
                for row in membership:
                    if (row["context_id"] == context_id and row["condition"] == condition and
                            row["suffix"] == suffix and row["status"] == "included"):
                        row["status"] = "no common time support"
                continue
            vectors = []
            for subject, repeats in sorted(participants.items(), key=lambda pair: natural_text_key(pair[0])):
                vector = np.mean([np.interp(grid, times, wave) for times, wave in repeats], axis=0)
                vectors.append(vector)
                subject_rows.extend(dict(context_id=context_id, condition=condition, suffix=suffix,
                                         subject=subject, recordings=len(repeats), time_ms=x,
                                         amplitude_uV=y) for x, y in zip(grid, vector))
            vectors = np.asarray(vectors)
            n = len(vectors)
            mean = vectors.mean(axis=0)
            margin = (t.ppf(.975, n - 1) * vectors.std(axis=0, ddof=1) / np.sqrt(n)
                      if n >= 2 else np.full(len(grid), np.nan))
            rows.extend(dict(context_id=context_id, environment=context[0], session=context[1],
                             task_name=context[2], mode=context[3], reference=context[4],
                             cluster=",".join(context[5]), condition=condition, suffix=suffix,
                             subjects=n, recordings=sum(len(values) for values in participants.values()),
                             subject_ids=";".join(sorted(participants, key=natural_text_key)),
                             time_ms=x, mean_uV=y, ci95_low_uV=y - d, ci95_high_uV=y + d)
                        for x, y, d in zip(grid, mean, margin))
    contexts = {_context_id(context): context for context in grouped}
    return pd.DataFrame(rows), pd.DataFrame(subject_rows), pd.DataFrame(membership), contexts


def finalize_standard_erp(results, output_dir, _settings=None, _args=None):
    """Add automatic multi-recording group figures beside the batch summaries."""
    if len(results) < 2:
        return
    os.makedirs(output_dir, exist_ok=True)
    table, subjects, membership, contexts = group_standard_erp_traces(results)
    membership_path = os.path.join(output_dir, "group_p1_n1_p2_membership.csv")
    membership.to_csv(membership_path, index=False)
    if table.empty:
        print("[INFO] No compatible P1-N1-P2 curves for group averaging; see membership table.")
        return
    table_path = os.path.join(output_dir, "group_p1_n1_p2_waveforms.csv")
    subject_path = os.path.join(output_dir, "group_p1_n1_p2_subject_waveforms.csv")
    table.to_csv(table_path, index=False)
    subjects.to_csv(subject_path, index=False)
    context_path = os.path.join(output_dir, "group_p1_n1_p2_contexts.json")
    with open(context_path, "w", encoding="utf-8") as handle:
        json.dump({"weighting": "equal recordings within participant, then equal participants",
                   "confidence_interval": "pointwise Student-t 95%; unavailable for n=1",
                   "suffix_design": "available participants per condition/suffix, not matched pairs",
                   "time_alignment": "coarsest supplied grid within common support; no extrapolation",
                   "contexts": {key: dict(environment=value[0], session=value[1], task_name=value[2],
                                          mode=value[3], reference=value[4], cluster=value[5],
                                          montage=value[6], component_windows_ms=dict(value[7]))
                                for key, value in contexts.items()}}, handle, indent=2, allow_nan=False)
    colors = ("#236fa1", "#c34d63", "#16836a", "#aa7413", "#754a98", "#3f6c65")
    for context_id, data in table.groupby("context_id", sort=True):
        context = contexts[context_id]
        conditions = sorted(data.condition.unique(), key=lambda value: (
            0 if value == "Standards" else 2 if value == "All stimuli pooled" else 1, natural_text_key(value)))
        suffixes = sorted(data.suffix.unique(), key=lambda value: (0 if value == "pre" else 1 if value == "post" else 2, natural_text_key(value)))
        figure, axes = plt.subplots(max(1, (len(conditions) + 1) // 2), 2,
                                    figsize=(12, 3.5 * max(1, (len(conditions) + 1) // 2)), squeeze=False)
        end_ms = max(350, *(limits[1] for _, limits in context[7]))
        for condition, axis in zip(conditions, axes.flat):
            for (_, limits), color in zip(context[7], ("#00876c", "#485bb5", "#c95372")):
                axis.axvspan(*limits, color=color, alpha=.06)
            for index, suffix in enumerate(suffixes):
                curve = data[data.condition.eq(condition) & data.suffix.eq(suffix)].sort_values("time_ms")
                if curve.empty:
                    continue
                n = int(curve.subjects.iloc[0])
                color = colors[index % len(colors)]
                axis.plot(curve.time_ms, curve.mean_uV, color=color,
                          label=f"{suffix or 'No suffix'} (n={n})", linewidth=1.4)
                if n >= 2:
                    axis.fill_between(curve.time_ms.to_numpy(), curve.ci95_low_uV.to_numpy(),
                                      curve.ci95_high_uV.to_numpy(), color=color, alpha=.15)
            axis.axhline(0, color=".5", linewidth=.6)
            axis.axvline(0, color=".5", linewidth=.6)
            axis.set(title=condition, xlabel="Time (ms)", ylabel="Amplitude (uV)", xlim=(-100, end_ms))
            axis.legend(frameon=False, fontsize=8)
        for axis in list(axes.flat)[len(conditions):]:
            axis.axis("off")
        heading = f"Group-average P1-N1-P2 | {context[0]} / {context[1]} | {context[2]} {context[3]}"
        details = f"mean({','.join(context[5])}) | REF {context[4]} | Equal participant weights; repeats averaged within participant"
        figure.suptitle(textwrap.fill(heading, width=110) + "\n" + textwrap.fill(details, width=110) +
                        "\nPointwise 95% CI (n >= 2); available participants per condition, not necessarily matched", fontsize=10)
        figure.tight_layout()
        name = "group_p1_n1_p2__" + "__".join(column_token(value or "unspecified")[:32] for value in context[:3]) + "__" + context_id
        image = os.path.join(output_dir, name + ".png")
        svg = save_analysis_figure(figure, image, dpi=170, bbox_inches="tight")
        plt.close(figure)
        for result in results:
            if "_group_erp" in result and _context_id(_context(result)) == context_id:
                result.update(group_figure_path=image, group_figure_svg_path=svg,
                              group_waveforms_path=table_path, group_subject_waveforms_path=subject_path,
                              group_membership_path=membership_path, group_contexts_path=context_path)
                result["summary_metrics"]["group_average_created"] = True
        print("Saved " + image)
