# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Chronological MMN changes and within-recording waveform consistency.

Deviants are compared with all retained standards in the analysis scope.
SME includes uncertainty in both condition means. Correlation across
time samples describes waveform shape consistency, not between-subject score
reliability or a test-retest coefficient.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .erp_metrics import MMN_WINDOW, P3_WINDOW, mmn_p3_metrics
from .mmn_reference import STANDARD_NAMES, REFERENCE_METHOD, difference_trials, difference_sem
from .figures import save_analysis_figure
from .mmn_trials import event_blocks
from .tables import contextualize_metric_columns, safe_column_token
from .runs import table_summary_metrics


def waveform_correlation(first, second):
    first, second = np.asarray(first), np.asarray(second)
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 3 or np.std(first[valid]) < 1e-12 or np.std(second[valid]) < 1e-12:
        return np.nan
    return float(np.corrcoef(first[valid], second[valid])[0, 1])


def compute_mmn_stability(epochs, stimulus_events, event_id, *, blocks=None,
                          cluster=("Fz", "Cz", "FC1", "FC2"), repetitions=500, seed=2026):
    channels = [name for name in cluster if name in epochs.ch_names]
    if not channels:
        raise ValueError("No MMN cluster electrodes are available.")
    if repetitions < 1:
        raise ValueError("At least one resampling repetition is required.")
    events = np.asarray(stimulus_events)
    blocks = np.ones(len(events), dtype=int) if blocks is None else np.asarray(blocks)
    if len(blocks) != len(events):
        raise ValueError("Each stimulus needs a block ID.")
    inverse = {code: name for name, code in event_id.items()}
    names = [inverse[int(code)] for code in events[:, 2]]
    standards = set(STANDARD_NAMES)
    deviants = sorted(set(names) - standards - {"HABITUATION_STANDARD"})
    # MNE retains original event samples after artifact rejection.
    retained = {int(event[0]): wave for event, wave in zip(
        epochs.events, epochs.get_data(picks=channels, copy=True).mean(axis=1) * 1e6)
        if np.all(np.isfinite(wave))}
    eligible_positions = [i for i, name in enumerate(names) if name != "HABITUATION_STANDARD"]
    half_cutoff = eligible_positions[len(eligible_positions) // 2] if eligible_positions else 0
    score_mask = (epochs.times >= MMN_WINDOW[0]) & (epochs.times <= MMN_WINDOW[1])
    shape_mask = (epochs.times >= .05) & (epochs.times <= .35)
    if not score_mask.any() or shape_mask.sum() < 3:
        raise ValueError("Epochs must cover the MMN score and 50-350 ms consistency windows.")
    rng = np.random.default_rng(seed)
    standard_positions = np.array([i for i, name in enumerate(names) if name in STANDARD_NAMES and int(events[i, 0]) in retained], dtype=int)
    standard_waves = np.asarray([retained[int(events[i, 0])] for i in standard_positions]).reshape((-1, len(epochs.times)))
    rows, groups = [], {}
    for condition in deviants:
        candidate, waveforms, positions, group_blocks = 0, [], [], []
        candidate_positions, candidate_blocks = [], []
        for i, name in enumerate(names):
            if name != condition:
                continue
            candidate += 1
            candidate_positions.append(i)
            candidate_blocks.append(blocks[i])
            if int(events[i, 0]) not in retained:
                continue
            waveforms.append(retained[int(events[i, 0])])
            positions.append(i)
            group_blocks.append(blocks[i])
        waves = np.asarray(waveforms).reshape((-1, len(epochs.times)))
        positions, group_blocks = np.asarray(positions), np.asarray(group_blocks)
        candidate_positions, candidate_blocks = np.asarray(candidate_positions), np.asarray(candidate_blocks)
        masks = [("overall", "all", np.ones(len(waves), dtype=bool)),
                 ("first_half", "all", positions < half_cutoff),
                 ("second_half", "all", positions >= half_cutoff)]
        masks += [("block", block, group_blocks == block) for block in np.unique(blocks)]
        scope_waves, scope_references = {}, {}
        for scope, block, mask in masks:
            raw_selected = waves[mask]
            reference_mask = (standard_positions < half_cutoff if scope == "first_half" else
                              standard_positions >= half_cutoff if scope == "second_half" else
                              blocks[standard_positions] == block if scope == "block" else
                              np.ones(len(standard_waves), dtype=bool))
            reference = standard_waves[reference_mask]
            selected = difference_trials(raw_selected, reference)
            scope_waves[(scope, block)] = selected
            scope_references[(scope, block)] = reference
            mean = selected.mean(axis=0) if len(selected) else np.full(len(epochs.times), np.nan)
            scores = selected[:, score_mask].mean(axis=1)
            sme = float(difference_sem(raw_selected[:, score_mask].mean(axis=1), reference[:, score_mask].mean(axis=1)))
            n_candidate = candidate
            if scope == "first_half":
                n_candidate = int(np.sum(candidate_positions < half_cutoff))
            elif scope == "second_half":
                n_candidate = int(np.sum(candidate_positions >= half_cutoff))
            elif scope == "block":
                n_candidate = int(np.sum(candidate_blocks == block))
            rows.append({"condition": condition, "scope": scope, "block_idx": block,
                         "candidate_deviants_total": candidate, "accepted_deviants": len(raw_selected),
                         "candidate_deviants": n_candidate, "rejected_deviants": n_candidate - len(raw_selected),
                         "accepted_fraction": len(raw_selected) / n_candidate if n_candidate else np.nan,
                         "reference_method": REFERENCE_METHOD, "reference_scope": scope,
                         "reference_trials": len(reference),
                         "reference_status": "ok" if len(reference) else "no retained standards in scope",
                         "MMN_mean_uV": float(scores.mean()) if len(scores) else np.nan,
                         "MMN_SME_uV": sme,
                         "MMN_mean_ci95_low_uV": scores.mean() - 1.96 * sme if len(scores) else np.nan,
                         "MMN_mean_ci95_high_uV": scores.mean() + 1.96 * sme if len(scores) else np.nan,
                         "small_sample_warning": min(len(raw_selected), len(reference)) < 20,
                         **mmn_p3_metrics(mean * 1e-6, epochs.times)})
        first, second = scope_waves[("first_half", "all")], scope_waves[("second_half", "all")]
        first_ref, second_ref = scope_references[("first_half", "all")], scope_references[("second_half", "all")]
        r_values = []
        # Split both source conditions independently, avoiding a shared template.
        if len(waves) >= 4 and len(standard_waves) >= 4:
            for _ in range(repetitions):
                order = rng.permutation(len(waves))
                left, right = np.array_split(order, 2)
                a_ref, b_ref = np.array_split(rng.permutation(len(standard_waves)), 2)
                a = waves[left].mean(axis=0) - standard_waves[a_ref].mean(axis=0)
                b = waves[right].mean(axis=0) - standard_waves[b_ref].mean(axis=0)
                r_values.append(waveform_correlation(a[shape_mask], b[shape_mask]))
        finite_r = np.asarray(r_values)[np.isfinite(r_values)]
        delta_interval = [np.nan, np.nan]
        delta = np.nan
        chronological_r = np.nan
        if len(first) and len(second):
            chronological_r = waveform_correlation(first.mean(axis=0)[shape_mask], second.mean(axis=0)[shape_mask])
            a, b = first[:, score_mask].mean(axis=1), second[:, score_mask].mean(axis=1)
            delta = float(b.mean() - a.mean())
            if min(len(a), len(b), len(first_ref), len(second_ref)) >= 2:
                ra, rb = first_ref[:, score_mask].mean(axis=1), second_ref[:, score_mask].mean(axis=1)
                raw_a = waves[positions < half_cutoff][:, score_mask].mean(axis=1)
                raw_b = waves[positions >= half_cutoff][:, score_mask].mean(axis=1)
                boot = [(rng.choice(raw_b, len(raw_b)).mean() - rng.choice(rb, len(rb)).mean()) -
                        (rng.choice(raw_a, len(raw_a)).mean() - rng.choice(ra, len(ra)).mean()) for _ in range(repetitions)]
                delta_interval = np.percentile(boot, [2.5, 97.5])
        reliability = {
            "first_second_waveform_r": chronological_r,
            "second_minus_first_mean_uV": delta,
            "change_bootstrap_ci95_low_uV": delta_interval[0],
            "change_bootstrap_ci95_high_uV": delta_interval[1],
            "random_split_waveform_r_median": np.median(finite_r) if len(finite_r) else np.nan,
            "random_split_r_p025": np.percentile(finite_r, 2.5) if len(finite_r) else np.nan,
            "random_split_r_p975": np.percentile(finite_r, 97.5) if len(finite_r) else np.nan,
            "valid_random_splits": len(finite_r), "resampling_seed": seed,
        }
        for row in rows:
            if row["condition"] == condition:
                row.update(reliability)
        groups[condition] = {"first": first, "second": second, "all": difference_trials(waves, standard_waves),
                             "raw_deviants": waves, "raw_standards": standard_waves,
                             "first_sem": difference_sem(waves[positions < half_cutoff], first_ref),
                             "second_sem": difference_sem(waves[positions >= half_cutoff], second_ref)}
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[
        "condition", "scope", "block_idx", "MMN_SME_uV", "MMN_mean_uV",
    ])
    return table, groups, channels


def save_mmn_stability(epochs, events, event_id, fif_path, prefix, metadata, *, repetitions=500, inference=False):
    codes = {name: code for name, code in event_id.items()
             if name in epochs.event_id or name == "HABITUATION_STANDARD"}
    stimuli = events[np.isin(events[:, 2], list(codes.values()))]
    blocks, block_source = event_blocks(stimuli, codes, fif_path)
    table, groups, channels = compute_mmn_stability(epochs, stimuli, codes, blocks=blocks, repetitions=repetitions)
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    table["block_source"] = block_source
    table["cluster"] = ",".join(channels)
    table = table.assign(**metadata)
    csv_path = prefix + "_halves_blocks.csv"
    contextualize_metric_columns(table, metadata, identifier_columns=("scope",)).to_csv(csv_path, index=False)
    fig, axes = plt.subplots(max(1, len(groups)), 2, figsize=(12, max(4, 3.6 * len(groups))), squeeze=False)
    for (condition, group), pair_axes in zip(groups.items(), axes):
        ax, trend = pair_axes
        for label, key, color in (("First half", "first", "#2471a3"), ("Second half", "second", "#ce5267")):
            values = group[key]
            if not len(values):
                continue
            mean = values.mean(axis=0)
            ax.plot(epochs.times * 1000, mean, color=color, label=f"{label} (n={len(values)})")
            if len(values) >= 2:
                sem = group[key + "_sem"]
                ax.fill_between(epochs.times * 1000, mean - sem, mean + sem, color=color, alpha=.15)
        ax.axvspan(*(np.array(MMN_WINDOW) * 1000), alpha=.12, color="gray")
        ax.axhline(0, color="black", lw=.6)
        ax.set(title=condition + " | deviant - all standards in each half", xlabel="Time (ms)", ylabel="Difference (uV)")
        if len(group["first"]) or len(group["second"]):
            ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "No clean contrast; inspect rejection counts", ha="center", transform=ax.transAxes)
        block_rows = table[table["condition"].eq(condition) & table["scope"].eq("block")]
        trend.errorbar(np.arange(len(block_rows)), block_rows["MMN_mean_uV"], yerr=block_rows["MMN_SME_uV"], fmt="o-", color="#2471a3")
        trend.set_xticks(np.arange(len(block_rows)), [f"{value:g}" for value in block_rows["block_idx"]])
        trend.set(xlabel="Recorded block" if block_source == "recorded" else "Inferred block", ylabel="Mean MMN +/- SME (uV)")
        row = table[table["condition"].eq(condition)].iloc[0]
        trend.set_title(f"Random split waveform r = {row['random_split_waveform_r_median']:.2f}\nSecond - first = {row['second_minus_first_mean_uV']:.2f} uV")
        trend.grid(axis="y", alpha=.2)
    if not groups:
        axes[0, 0].text(.5, .5, "No deviant epochs available", ha="center")
    fig.suptitle("MMN halves and blocks | mean(" + ",".join(channels) + ")\nWaveform consistency is not a test-retest or population reliability coefficient", fontsize=11)
    fig.tight_layout()
    image_path = prefix + "_halves_blocks.png"
    svg = save_analysis_figure(fig, image_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    metrics = {}
    for _, row in table[table["scope"].eq("overall")].iterrows():
        for measure in ("MMN_SME_uV", "random_split_waveform_r_median", "second_minus_first_mean_uV"):
            metrics[f"{safe_column_token(row['condition'])}__{measure}"] = row[measure]
    metrics.update(table_summary_metrics(table, dimensions=("scope", "block_idx", "condition"),
                                        exclude=(*metadata, "cluster", "block_source")))
    result = {"figure_path": image_path, "figure_svg_path": svg, "metrics_path": csv_path, "summary_metrics": metrics}
    if inference and groups:
        from .erp_permutation import component_difference_permutations
        waves = {key: group["raw_deviants"] for key, group in groups.items()}
        waves["ALL_DEVIANTS_POOLED"] = np.concatenate(list(waves.values()))
        tests = component_difference_permutations(waves, next(iter(groups.values()))["raw_standards"],
                                                   epochs.times, {"MMN": MMN_WINDOW, "P3": P3_WINDOW})
        result["permutation_csv"] = prefix + "_difference_permutation.csv"
        contextualize_metric_columns(tests.assign(**metadata), metadata,
                                      identifier_columns=("condition", "component", "contrast")).to_csv(result["permutation_csv"], index=False)
        metrics.update({"difference__" + key: value for key, value in table_summary_metrics(
            tests, dimensions=("condition", "component"), exclude=("contrast",)).items()})
    return result


