# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Standard-evoked P1/N1/P2 scores with the shared MMN preprocessing."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .erp_scoring import score_component
from .erp_metrics import window_curve
from .erp_permutation import component_permutations
from .erp_settings import ERPSettings
from .figures import save_analysis_figure
from .mmn_epochs import load_mmn_epochs
from .recording_metadata import parse_recording_metadata
from .runs import table_summary_metrics
from .tables import contextualize_metric_columns
from .mmn_reference import STANDARD_NAMES
from .recordings import natural_text_key, classify_recording


def standard_erp_report(epochs, prefix, metadata, settings, cluster):
    conditions = [name for name in ("STANDARD", "STANDARD_PRE") if name in epochs.event_id]
    if not conditions:
        raise ValueError("No standard epochs are available.")
    standard = epochs[conditions]
    if not len(standard):
        raise ValueError("No standard epochs survived artifact rejection.")
    all_stimuli = epochs[[name for name in epochs.event_id if name != "HABITUATION_STANDARD"]]
    result = _component_report(standard, prefix, metadata, settings, cluster, "standard", "Standards")
    pooled = _component_report(all_stimuli, prefix, metadata, settings, cluster,
                               "all_stimuli", "All standards and deviants pooled")
    result.update({"pooled_" + key: value for key, value in pooled.items() if key != "summary_metrics"})
    result["summary_metrics"].update({"all_stimuli__" + key: value for key, value in pooled["summary_metrics"].items()})
    picks = [name for name in cluster if name in epochs.ch_names]
    groups = {label: data.get_data(picks=picks, copy=True).mean(axis=1) * 1e6
              for label, data in (("standards", standard), ("all_stimuli", all_stimuli))}
    windows = {key: np.asarray(settings.component_windows_ms[key]) / 1000 for key in ("P1", "N1", "P2")}
    tests = component_permutations(groups, epochs.times, windows, contrast="baseline-corrected mean versus zero")
    path = prefix + "_p1_n1_p2_permutation.csv"
    contextualize_metric_columns(tests.assign(**metadata), metadata,
                                  identifier_columns=("condition", "component", "contrast")).to_csv(path, index=False)
    result["permutation_csv"] = path
    result["summary_metrics"].update({"permutation__" + key: value for key, value in table_summary_metrics(
        tests, dimensions=("condition", "component"), exclude=("contrast",)).items()})
    condition_epochs = {"Standards": standard}
    condition_epochs.update({name: epochs[name] for name in sorted(epochs.event_id, key=natural_text_key)
                             if name not in {*STANDARD_NAMES, "HABITUATION_STANDARD"} and len(epochs[name])})
    condition_epochs["All stimuli pooled"] = all_stimuli
    result["_group_erp"] = {
        "times_ms": epochs.times * 1000,
        "curves": {name: selected.get_data(picks=picks, copy=True).mean(axis=(0, 1)) * 1e6
                   for name, selected in condition_epochs.items()},
        "retained_trials": {name: len(selected) for name, selected in condition_epochs.items()},
        "cluster": tuple(picks),
        "montage": tuple(sorted(zip(epochs.ch_names, epochs.get_channel_types()))),
        "windows_ms": {name: settings.component_windows_ms[name] for name in ("P1", "N1", "P2")},
    }
    return result


def _component_report(epochs, prefix, metadata, settings, cluster, token, title):
    means = epochs.get_data(copy=True).mean(axis=0) * 1e6
    count_key = "standard_trials" if token == "standard" else "trials"
    channels = [name for name in cluster if name in epochs.ch_names]
    if not channels:
        raise ValueError("No MMN cluster electrodes are available.")
    signals = {name: means[index] for index, name in enumerate(epochs.ch_names)}
    cluster_name = "cluster_" + "_".join(channels)
    signals[cluster_name] = means[[epochs.ch_names.index(name) for name in channels]].mean(axis=0)
    rows, wave_rows = [], []
    fig, axes = plt.subplots(max(1, int(np.ceil(len(signals) / 2))), 2,
                             figsize=(12, 3 * max(1, int(np.ceil(len(signals) / 2)))), squeeze=False)
    colors = {"P1": "#00876c", "N1": "#485bb5", "P2": "#c95372"}
    end_ms = max(350, *(settings.component_windows_ms[key][1] for key in colors))
    for (signal, wave), ax in zip(signals.items(), axes.flat):
        ax.plot(epochs.times * 1000, wave, color="#333333", lw=1.4)
        ax.axhline(0, color="gray", lw=.6)
        measured = {}
        for component in ("P1", "N1", "P2"):
            score = score_component(wave, epochs.times, component, settings)
            measured[component] = score
            rows.append({"signal": signal, "component": component, count_key: len(epochs), **score})
            low, high = settings.component_windows_ms[component]
            ax.axvspan(low, high, color=colors[component], alpha=.08)
            grid, curve = window_curve(wave, epochs.times, (low / 1000, high / 1000))
            ax.fill_between(grid * 1000, 0, curve, color=colors[component], alpha=.18)
            if score["peak_found"]:
                ax.plot(score["peak_latency_ms"], score["peak_uV"], "o", color=colors[component], label=component)
        for row in rows[-3:]:
            row["P1_N1_peak_to_peak_uV"] = measured["P1"]["peak_uV"] - measured["N1"]["peak_uV"]
            row["N1_P2_peak_to_peak_uV"] = measured["P2"]["peak_uV"] - measured["N1"]["peak_uV"]
        for first, second in (("P1", "N1"), ("N1", "P2")):
            a, b = measured[first], measured[second]
            if a["peak_found"] and b["peak_found"]:
                ax.plot([a["peak_latency_ms"], b["peak_latency_ms"]],
                        [a["peak_uV"], b["peak_uV"]], color=".35", ls=":", lw=1)
        ax.set(title=signal, xlabel="Time (ms)", ylabel="Amplitude (uV)", xlim=(-100, end_ms))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
        wave_rows.extend({"signal": signal, "time_ms": time * 1000, "amplitude_uV": value}
                         for time, value in zip(epochs.times, wave))
    for ax in list(axes.flat)[len(signals):]:
        ax.axis("off")
    fig.suptitle(f"{title}: P1-N1-P2 | {metadata.get('subject', '')} {metadata.get('session', '')} {metadata.get('suffix', '')}\n"
                 f"{len(epochs)} retained trials | shaded signed AUC | dotted peak-to-peak")
    fig.tight_layout()
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    image_path = prefix + f"_{token}_p1_n1_p2.png"
    svg = save_analysis_figure(fig, image_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    table = pd.DataFrame(rows)
    metrics_path = prefix + f"_{token}_p1_n1_p2.csv"
    contextualize_metric_columns(table.assign(**metadata), metadata, identifier_columns=("signal", "component")).to_csv(metrics_path, index=False)
    waveform_path = prefix + f"_{token}_waveforms.csv"
    contextualize_metric_columns(pd.DataFrame(wave_rows).assign(**metadata), metadata,
                                  identifier_columns=("signal",)).to_csv(waveform_path, index=False)
    return {"figure_path": image_path, "figure_svg_path": svg, "metrics_path": metrics_path,
            "waveforms_path": waveform_path, count_key: len(epochs),
            "summary_metrics": table_summary_metrics(table, dimensions=("signal", "component"))}


def analyze_standard_erp(source_path, output_dir, run_token, _unused=0, *, database_dir=None, analysis_settings=None):
    import mne_analysis as analysis
    settings = analysis_settings or ERPSettings()
    with load_mmn_epochs(source_path) as (epochs, events, ids, provenance):
        metadata = parse_recording_metadata(source_path, database_dir or analysis.PROTOCOL_DIR)
        task, mode = classify_recording(source_path, database_dir or analysis.PROTOCOL_DIR)
        metadata.update(task=task, mode=mode)
        result = standard_erp_report(epochs, os.path.join(output_dir, run_token), metadata, settings, analysis.MMN_CLUSTER)
        path = os.path.join(output_dir, run_token + "_preprocessing.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"preprocessing": provenance, "scoring": settings.as_dict()}, handle, indent=2)
        return {**metadata, "source_path": source_path, "preprocessing_path": path, **result}
