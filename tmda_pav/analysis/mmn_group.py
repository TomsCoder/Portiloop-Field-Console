# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Subject-weighted pre/post traces with pointwise Student-t intervals."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from .erp_metrics import MMN_WINDOW, P3_WINDOW
from .erp_permutation import component_permutations
from .figures import save_analysis_figure
from .runs import column_token


def paired_traces(results):
    groups = {}
    for result in results:
        phase = str(result.get("suffix", "")).strip().lower()
        subject = result.get("subject")
        if phase not in {"pre", "post"} or not subject or subject == "unknown":
            continue
        context = (result.get("environment", ""), result.get("session", ""),
                   result.get("task_name", ""), ",".join(result.get("mmn_cluster_channels", [])))
        times = np.asarray(result["times_ms"])
        for condition, waveform in result["mmn_compare_waveforms_uV"].items():
            if len(times) < 2 or not np.all(np.isfinite(waveform)):
                continue
            groups.setdefault((context, condition), {}).setdefault(subject, {}).setdefault(phase, []).append((times, waveform))
    for (context, condition), subjects in groups.items():
        matched = {subject: runs for subject, runs in subjects.items() if {"pre", "post"} <= runs.keys()}
        if not matched:
            continue
        axes = [times for runs in matched.values() for records in runs.values() for times, _ in records]
        grid = max(axes, key=lambda times: np.median(np.diff(times)))
        grid = grid[(grid >= max(axis[0] for axis in axes)) & (grid <= min(axis[-1] for axis in axes))]
        if not len(grid):
            continue
        def matrix(phase):
            return np.stack([np.mean([np.interp(grid, times, wave) for times, wave in runs[phase]], axis=0)
                             for runs in matched.values()])
        pre, post = matrix("pre"), matrix("post")
        yield context, condition, grid, {"Pre": pre, "Post": post, "Pooled pre/post": (pre + post) / 2}, tuple(matched)


def save_pre_post_mmn(results, directory):
    rows, contrasts = [], {}
    for context, condition, times, curves, subjects in paired_traces(results):
        environment, session, task, cluster = context
        contrasts.setdefault(context, {})[condition] = (times, curves["Post"] - curves["Pre"])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        n = len(subjects)
        for (label, values), color in zip(curves.items(), ("#2268a0", "#b64156", "#202325")):
            mean = values.mean(axis=0)
            margin = t.ppf(.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full_like(mean, np.nan)
            ax.plot(times, mean, color=color, label=label)
            if n > 1:
                ax.fill_between(times, mean - margin, mean + margin, color=color, alpha=.13)
            rows.extend(dict(environment=environment, session=session, task=task, cluster=cluster, condition=condition,
                             phase=label, subjects=n, subject_ids=";".join(subjects), time_ms=x,
                             mean_uV=y, ci95_low_uV=y - d, ci95_high_uV=y + d)
                        for x, y, d in zip(times, mean, margin))
        for window, color in ((MMN_WINDOW, "#2268a0"), (P3_WINDOW, "#b64156")):
            ax.axvspan(*(np.array(window) * 1000), color=color, alpha=.07)
        ax.axhline(0, color=".5", lw=.6)
        ax.axvline(0, color=".5", lw=.6)
        ax.set(title=f"{condition} | {environment}/{session} {task}\n{n} matched participant(s) | "
                     + ("Pointwise 95% CI" if n > 1 else "CI unavailable for one participant"),
               xlabel="Time (ms)", ylabel="Difference (uV)")
        ax.legend(frameon=False)
        fig.tight_layout()
        name = "mmn_pre_post_" + "__".join(column_token(str(value) or "unspecified") for value in (*context, condition))
        save_analysis_figure(fig, os.path.join(directory, name + ".png"), dpi=170)
        plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(directory, "mmn_pre_post_ci95.csv"), index=False)
        # Each condition may have a different participant set and time grid.
        # Correct across all component/condition tests within the same context.
        tests = []
        from mne.stats import fdr_correction
        for context, conditions in contrasts.items():
            table = pd.concat([
                component_permutations({condition: values}, times / 1000, {"MMN": MMN_WINDOW, "P3": P3_WINDOW},
                                       contrast="post minus pre, paired participant means")
                for condition, (times, values) in conditions.items()
            ], ignore_index=True)
            valid = table["permutation_p"].notna()
            if valid.any():
                table.loc[valid, "permutation_fdr_p"] = fdr_correction(table.loc[valid, "permutation_p"].to_numpy())[1]
            tests.append(table.assign(**dict(zip(("environment", "session", "task", "cluster"), context))))
        pd.concat(tests, ignore_index=True).to_csv(os.path.join(directory, "mmn_pre_post_permutation.csv"), index=False)
    else:
        print("[INFO] No matched pre/post MMN recordings for the CI95 plots.")
