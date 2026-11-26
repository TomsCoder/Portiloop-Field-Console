# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Explicit, within-session resting comparisons selected by task suffix.

Run iterations never define conditions. Ambiguous repeats are reported rather
than averaged or silently reduced to one recording.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import save_analysis_figure
from .runs import column_token, subject_summary


DEFAULT_REST_SUFFIX_PAIR = ("pre", "post")


def pair_rest_recordings(results, suffix_pair=DEFAULT_REST_SUFFIX_PAIR):
    """Return unambiguous reference/comparison pairs and an audit of every group."""
    reference_suffix, comparison_suffix = suffix_pair
    if reference_suffix == comparison_suffix:
        raise ValueError("Reference and comparison suffixes must be different.")
    groups = defaultdict(list)
    for result in results:
        if result:
            groups[tuple(str(result.get(key) or "") for key in ("environment", "subject", "session"))].append(result)
    pairs, audit = [], []
    for identity, group in sorted(groups.items()):
        reference = [row for row in group if str(row.get("suffix") or "") == reference_suffix]
        comparison = [row for row in group if str(row.get("suffix") or "") == comparison_suffix]
        issues = []
        for name, members in (("reference", reference), ("comparison", comparison)):
            if not members:
                issues.append("missing_" + name)
            elif len(members) > 1:
                issues.append("ambiguous_" + name)
        audit.append({**dict(zip(("environment", "subject", "session"), identity)),
                      "reference_suffix": reference_suffix, "comparison_suffix": comparison_suffix,
                      "reference_files": json.dumps([row.get("fif_path", "") for row in reference]),
                      "comparison_files": json.dumps([row.get("fif_path", "") for row in comparison]),
                      "status": "; ".join(issues) if issues else "paired"})
        if not issues:
            pairs.append((reference[0], comparison[0]))
    return pairs, pd.DataFrame(audit, columns=("environment", "subject", "session", "reference_suffix",
                                              "comparison_suffix", "reference_files", "comparison_files", "status"))


def finite_number(value):
    if isinstance(value, (bool, np.bool_)):
        return np.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def comparison_metrics(reference, comparison, suffix_pair):
    """Preserve both measurements and direction-explicit within-subject changes."""
    first, second = ({key: value for key, value in (row.get("summary_metrics") or {}).items()
                      if not key.startswith("rest_comparison__")} for row in (reference, comparison))
    prefix = "__".join(("reference_" + column_token(suffix_pair[0]), "comparison_" + column_token(suffix_pair[1])))
    metrics = {}
    for metric in sorted(set(first) | set(second)):
        if isinstance(first.get(metric), (bool, np.bool_)) or isinstance(second.get(metric), (bool, np.bool_)):
            continue
        a, b = finite_number(first.get(metric)), finite_number(second.get(metric))
        metrics[f"{prefix}__{metric}__reference"] = a
        metrics[f"{prefix}__{metric}__comparison"] = b
        metrics[f"{prefix}__{metric}__comparison_minus_reference"] = b - a
        metrics[f"{prefix}__{metric}__percent_change"] = 100 * (b - a) / a if np.isfinite(a) and a != 0 else np.nan
    return metrics


def save_rest_suffix_comparison(results, output_dir, channels, bands, *, suffix_pair=DEFAULT_REST_SUFFIX_PAIR):
    """Export suffix-labelled plots, one-row-per-subject changes, and pairing QC.

    Comparison metrics are also attached to the comparison recording's summary
    so the calling batch can include them in its canonical subject table.
    """
    pairs, audit = pair_rest_recordings(results, suffix_pair)
    os.makedirs(output_dir, exist_ok=True)
    reference_suffix, comparison_suffix = suffix_pair
    labels = [reference_suffix or "(no suffix)", comparison_suffix or "(no suffix)"]
    token = column_token("suffix_" + reference_suffix) + "_vs_" + column_token("suffix_" + comparison_suffix)
    status_path = os.path.join(output_dir, f"rest_{token}_pairing.csv")
    audit.to_csv(status_path, index=False)
    summary_records = []
    figure_paths = []
    fig_all, ax_all = plt.subplots(figsize=(11, 6))
    plotted = False
    for reference, comparison in pairs:
        identity = {key: reference.get(key, "") for key in ("environment", "subject", "session")}
        measures = comparison_metrics(reference, comparison, suffix_pair)
        comparison.setdefault("summary_metrics", {}).update({"rest_comparison__" + key: value for key, value in measures.items()})
        summary_records.append({"metadata": {**identity, "suffix": token, "task_name": "restingstate"},
                                "source_path": comparison.get("fif_path", ""),
                                "source_relative_path": comparison.get("fif_path", ""), "status": "completed",
                                "metrics": {"reference_fif_path": reference.get("fif_path", ""),
                                            "reference_suffix": reference_suffix, "comparison_suffix": comparison_suffix, **measures}})
        ratios = [finite_number(row.get("ratio")) if row.get("ratio_valid") else np.nan for row in (reference, comparison)]
        title = " ".join(str(identity[key]) for key in ("environment", "subject", "session"))
        if np.isfinite(ratios).all():
            ax_all.plot([0, 1], ratios, marker="o", lw=2, label=title)
            plotted = True
        powers = []
        for result in (reference, comparison):
            metrics = result.get("summary_metrics") or {}
            powers.append(np.array([[finite_number(metrics.get(f"{channel}__{band}_power_uV2"))
                                     for band in bands] for channel in channels]))
        first, second = powers
        changes = np.full_like(first, np.nan)
        np.divide(100 * (second - first), first, out=changes, where=np.isfinite(first) & (first != 0))
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        axes[0].plot([0, 1], ratios, marker="o", lw=2.2, color="steelblue")
        axes[0].set_xticks([0, 1], labels)
        axes[0].set(ylabel="Fz theta / Pz alpha", title="Fatigue ratio")
        axes[0].grid(axis="y", ls="--", alpha=.3)
        valid = np.abs(changes[np.isfinite(changes)])
        limit = max(1., float(np.percentile(valid, 95))) if len(valid) else 1.
        image = axes[1].imshow(changes, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        axes[1].set_xticks(np.arange(len(bands)), list(bands), rotation=30, ha="right")
        axes[1].set_yticks(np.arange(len(channels)), channels)
        axes[1].set_title(f"{labels[1]} relative to {labels[0]}")
        fig.colorbar(image, ax=axes[1], label="Band-power change (%)")
        x = np.arange(len(bands))
        means = [np.array([np.nanmean(power[:, i]) if np.isfinite(power[:, i]).any() else np.nan
                           for i in range(len(bands))]) for power in powers]
        for index, (values, label, color) in enumerate(zip(means, labels, ("steelblue", "firebrick"))):
            axes[2].bar(x + (index - .5) * .36, values, .36, label=label, color=color)
        axes[2].set_xticks(x, list(bands), rotation=30, ha="right")
        if all(np.all(values[np.isfinite(values)] > 0) for values in means):
            axes[2].set_yscale("log")
        axes[2].set(ylabel=f"Mean power across {', '.join(channels)} (uV^2)", title="Band power")
        axes[2].legend()
        axes[2].grid(axis="y", ls="--", alpha=.3)
        fig.suptitle(f"Resting-State {labels[0]} vs {labels[1]} | {title}")
        fig.tight_layout()
        path = os.path.join(output_dir, "_".join(column_token(identity[key]) for key in ("environment", "subject", "session")) + f"_rest_{token}.png")
        save_analysis_figure(fig, path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figure_paths.append(path)
    table, columns = subject_summary(summary_records, "rest_suffix_comparison")
    if table.empty:
        table = pd.DataFrame(columns=["subject"])
    change_path = os.path.join(output_dir, f"all_subjects_rest_{token}_changes_wide.csv")
    table.to_csv(change_path, index=False)
    with open(os.path.join(output_dir, f"rest_{token}_columns.json"), "w", encoding="utf-8") as handle:
        json.dump(columns, handle, indent=2)
    ax_all.set_xticks([0, 1], labels)
    ax_all.set(ylabel="Fz theta / Pz alpha", title=f"Resting-State Fatigue Ratio: {labels[0]} vs {labels[1]}")
    ax_all.grid(axis="y", ls="--", alpha=.3)
    if plotted:
        ax_all.legend(fontsize=8, ncol=2)
    else:
        ax_all.text(.5, .5, "No unambiguous suffix pairs with valid ratios", transform=ax_all.transAxes, ha="center")
    fig_all.tight_layout()
    overview = os.path.join(output_dir, f"all_subjects_rest_{token}.png")
    save_analysis_figure(fig_all, overview, dpi=200, bbox_inches="tight")
    plt.close(fig_all)
    for _, row in audit[audit["status"].ne("paired")].iterrows():
        print(f"[REST COMPARISON] {row['environment']}/{row['subject']}/{row['session']}: {row['status']}")
    print(f"Rest suffix comparison: {labels[0]} -> {labels[1]} | {len(pairs)} pair(s)\n  {change_path}\n  {status_path}")
    return overview
