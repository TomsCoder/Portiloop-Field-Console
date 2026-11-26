# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Whole-recording periodic/aperiodic spectral parameterization with FOOOF.

The model is fitted to linear PSD in uV^2/Hz, internally in log10 space.
Periodic excess is AP * (10**fitted_gaussian_peaks - 1), not the positive part
of a noisy residual. The residual is exported separately in dB above AP.
"""

from __future__ import annotations

import importlib.metadata
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import save_analysis_figure
from .tables import contextualize_metric_columns


def decompose_spectra(frequencies, psds_uv2, channels, bands, *, fit_range=(1., 55.)):
    frequencies, psds = np.asarray(frequencies, float), np.asarray(psds_uv2, float)
    if psds.shape != (len(channels), len(frequencies)):
        raise ValueError("PSD must have one row per EEG electrode and one column per frequency.")
    if len(frequencies) < 3 or not np.allclose(np.diff(frequencies), np.diff(frequencies)[0]):
        raise ValueError("FOOOF needs an evenly spaced frequency axis.")
    selected = (frequencies >= fit_range[0]) & (frequencies <= fit_range[1])
    f = frequencies[selected]
    if len(f) < 10 or f[0] <= 0:
        raise ValueError("Too few positive frequency bins to model periodic/aperiodic components.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from fooof import FOOOF
        version = importlib.metadata.version("fooof")
        dependency_error = ""
    except ImportError:
        FOOOF = None
        version = "unavailable"
        dependency_error = "Install fooof>=1.1.1,<2 from requirements.txt"
    curves, summaries, band_rows = [], [], []
    for channel, observed in zip(channels, psds[:, selected]):
        row = {"channel": channel, "model": "FOOOF fixed", "model_version": version,
               "fit_min_hz": float(f[0]), "fit_max_hz": float(f[-1]),
               "frequency_resolution_hz": float(f[1] - f[0]),
               "aperiodic_offset_log10_uV2_per_hz": np.nan, "aperiodic_exponent": np.nan,
               "fit_r_squared": np.nan, "fit_error_log10": np.nan, "n_peaks": np.nan,
               "fit_valid": False, "fit_status": "failed", "fit_message": ""}
        row.update(aperiodic_mode="fixed", peak_width_min_hz=max(1., 2 * (f[1] - f[0])),
                   peak_width_max_hz=12., max_n_peaks=8, min_peak_height_log10=.1, peak_threshold_sd=2.)
        ap, full, periodic, residual = [np.full_like(f, np.nan) for _ in range(4)]
        try:
            if FOOOF is None:
                raise ValueError(dependency_error)
            if not np.all(np.isfinite(observed)) or np.any(observed <= 0):
                raise ValueError("PSD contains non-positive or non-finite power")
            model = FOOOF(peak_width_limits=(max(1., 2 * (f[1] - f[0])), 12.),
                          max_n_peaks=8, min_peak_height=.1, peak_threshold=2.,
                          aperiodic_mode="fixed", verbose=False)
            model.fit(f, observed)
            offset, exponent = model.aperiodic_params_
            if not model.has_model or not np.all(np.isfinite([offset, exponent])):
                raise ValueError("No finite aperiodic model was fitted")
            ap = model.get_model("aperiodic", "linear")
            full = model.get_model("full", "linear")
            periodic = np.maximum(model.get_model("peak", "linear"), 0.)
            residual = 10 * np.log10(observed / ap)
            review = not np.isfinite(model.r_squared_) or model.r_squared_ < .9 or model.error_ > .15
            row.update(aperiodic_offset_log10_uV2_per_hz=float(offset), aperiodic_exponent=float(exponent),
                       fit_r_squared=float(model.r_squared_), fit_error_log10=float(model.error_),
                       n_peaks=int(model.n_peaks_), fit_valid=True,
                       fit_status="review fit" if review else "ok",
                       fit_message="Inspect fit: R-squared < 0.9/undefined or log10 error > 0.15" if review else "")
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            row["fit_message"] = str(exc)
        summaries.append(row)
        curves.append(pd.DataFrame({"channel": channel, "frequency_hz": f,
                                    "observed_psd_uV2_per_hz": observed,
                                    "aperiodic_psd_uV2_per_hz": ap,
                                    "full_model_psd_uV2_per_hz": full,
                                    "periodic_excess_psd_uV2_per_hz": periodic,
                                    "observed_above_aperiodic_db": residual}))
        for band, (low, high) in bands.items():
            covered = f[0] <= low and f[-1] >= high
            def integrate(values):
                if not covered or not np.all(np.isfinite(values)):
                    return np.nan
                interior = f[(f > low) & (f < high)]
                grid = np.r_[low, interior, high]
                return float(np.trapezoid(np.interp(grid, f, values), grid))
            periodic_power = integrate(periodic)
            band_rows.append({"channel": channel, "band": band, "band_min_hz": low, "band_max_hz": high,
                              "band_fully_covered": covered, "raw_band_power_uV2": integrate(observed),
                              "aperiodic_band_power_uV2": integrate(ap),
                              "periodic_band_power_uV2": periodic_power,
                              "periodic_rms_uV": np.sqrt(periodic_power),
                              "fit_valid": row["fit_valid"], "fit_status": row["fit_status"]})
    return pd.DataFrame(summaries), pd.DataFrame(band_rows), pd.concat(curves, ignore_index=True)


def save_spectral_components(frequencies, psds_uv2, channels, bands, prefix, metadata):
    fits, powers, curves = decompose_spectra(frequencies, psds_uv2, channels, bands)
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    paths = {}
    for name, table in (("aperiodic_fits", fits), ("periodic_band_power", powers), ("spectral_components", curves)):
        path = prefix + "_" + name + ".csv"
        contextualize_metric_columns(table.assign(**metadata), metadata,
                                     identifier_columns=("channel", "band")).to_csv(path, index=False)
        paths[name + "_csv"] = path
    band_names = list(bands)
    raw_values = powers.pivot(index="channel", columns="band", values="raw_band_power_uV2").reindex(index=channels, columns=band_names)
    periodic_values = powers.pivot(index="channel", columns="band", values="periodic_band_power_uV2").reindex(index=channels, columns=band_names)
    fig, axes = plt.subplots(1, 3, figsize=(15, max(4, .45 * len(channels) + 2)), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e5e7eb")
    for ax, values, title in zip(axes[:2], (raw_values, periodic_values), ("Total band power", "Model-derived periodic band power")):
        positive = values.to_numpy()[values.to_numpy() > 0]
        upper = float(positive.max()) if len(positive) else 1.
        image = ax.imshow(values.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=upper)
        ax.set_xticks(np.arange(len(band_names)), band_names, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(channels)), channels)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label="Power (uV^2)")
        for i in range(len(channels)):
            for j in range(len(band_names)):
                value = values.iloc[i, j]
                ax.text(j, i, f"{value:.2g}" if np.isfinite(value) else "N/A", ha="center", va="center", fontsize=8,
                        color="black" if not np.isfinite(value) or value > .6 * upper else "white")
    axes[2].barh(np.arange(len(channels)), fits["aperiodic_exponent"], color="#2471a3")
    axes[2].set_yticks(np.arange(len(channels)), channels)
    axes[2].invert_yaxis()
    axes[2].set(xlabel="Exponent", title="Aperiodic 1/f exponent")
    for i, fit in fits.iterrows():
        axes[2].text(.02, i, f"R2={fit['fit_r_squared']:.2f}; {fit['fit_status']}", transform=axes[2].get_yaxis_transform(), fontsize=8, va="center")
    fig.suptitle("Whole-recording resting oscillations | fitted range 1-55 Hz\nPeriodic excess is separated from the aperiodic background", fontsize=11)
    fig.tight_layout()
    paths["periodic_band_power_png"] = prefix + "_periodic_band_power.png"
    paths["periodic_band_power_svg"] = save_analysis_figure(fig, paths["periodic_band_power_png"], dpi=170, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(max(1, int(np.ceil(len(channels) / 2))), 2, figsize=(12, max(4, 2.8 * np.ceil(len(channels) / 2))), squeeze=False)
    for ax, (channel, curve) in zip(axes.flat, curves.groupby("channel", sort=False)):
        for key, label, color in (("observed_psd_uV2_per_hz", "Observed", "#444444"),
                                  ("aperiodic_psd_uV2_per_hz", "Aperiodic", "#ce5267"),
                                  ("full_model_psd_uV2_per_hz", "Full model", "#2471a3")):
            ax.semilogy(curve["frequency_hz"], curve[key], color=color, label=label)
        fit = fits[fits["channel"].eq(channel)].iloc[0]
        ax.set(title=f"{channel} | {fit['fit_status']}", xlabel="Frequency (Hz)", ylabel="PSD (uV^2/Hz)")
        ax.legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(channels):]:
        ax.axis("off")
    fig.tight_layout()
    paths["spectral_components_png"] = prefix + "_spectral_components.png"
    paths["spectral_components_svg"] = save_analysis_figure(fig, paths["spectral_components_png"], dpi=170, bbox_inches="tight")
    plt.close(fig)
    metrics = {}
    for _, row in fits.iterrows():
        for key in ("aperiodic_exponent", "aperiodic_offset_log10_uV2_per_hz", "fit_r_squared", "fit_error_log10", "fit_valid"):
            metrics[f"{row['channel']}__{key}"] = row[key]
    for _, row in powers.iterrows():
        metrics[f"{row['channel']}__{row['band']}_periodic_power_uV2"] = row["periodic_band_power_uV2"]
    def power(channel, band):
        values = powers[powers["channel"].eq(channel) & powers["band"].eq(band)]["periodic_band_power_uV2"]
        return float(values.iloc[0]) if len(values) else np.nan
    theta, alpha = power("Fz", "theta"), power("Pz", "alpha")
    metrics["Fz_theta_over_Pz_alpha_periodic_ratio"] = theta / alpha if alpha > 0 else np.nan
    failures = fits[~fits["fit_status"].eq("ok")]
    for _, row in failures.iterrows():
        print(f"[SPECTRAL FIT] {row['channel']}: {row['fit_status']} {row['fit_message']}")
    return paths, metrics
