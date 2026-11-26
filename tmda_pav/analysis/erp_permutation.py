# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Within-recording component-window inference, not peak or sample-wise tests."""

import mne
import numpy as np
import pandas as pd
from scipy.stats import permutation_test


def component_difference_permutations(groups, standards, times, windows, *, seed=2026, n_resamples=4999):
    """Independent-label permutation, not sign flips of shared-reference trials."""
    rows = []
    rng = np.random.default_rng(seed)
    for condition, waves in groups.items():
        for component, (low, high) in windows.items():
            mask = (times >= low - 1e-10) & (times <= high + 1e-10)
            covered = len(times) and times[0] <= low + 1e-10 and times[-1] >= high - 1e-10
            a = waves[:, mask].mean(axis=1) if covered and mask.any() else np.array([])
            b = standards[:, mask].mean(axis=1) if covered and mask.any() else np.array([])
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            p = np.nan
            if min(len(a), len(b)) >= 3:
                test = permutation_test((a, b), lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
                                        permutation_type="independent", n_resamples=n_resamples,
                                        batch=128, random_state=rng)
                p = float(test.pvalue)
            rows.append(dict(condition=condition, component=component, contrast="deviant minus all retained task standards",
                             window_start_ms=low * 1000, window_end_ms=high * 1000,
                             observations=len(a), reference_trials=len(b),
                             mean_uV=float(a.mean() - b.mean()) if len(a) and len(b) else np.nan,
                             permutation_p=p, permutation_fdr_p=np.nan, seed=seed,
                             max_resamples=n_resamples, permutation_method="independent condition labels",
                             status="ok" if np.isfinite(p) else "insufficient data"))
    table = pd.DataFrame(rows)
    if len(table):
        valid = table.permutation_p.notna()
        if valid.any():
            table.loc[valid, "permutation_fdr_p"] = mne.stats.fdr_correction(table.loc[valid, "permutation_p"].to_numpy())[1]
    return table


def component_permutations(groups, times, windows, *, contrast, seed=2026, n_resamples=4999):
    """Sign-flip independent trial or trial-pair window means; FDR across the report."""
    rows = []
    rng = np.random.default_rng(seed)
    for condition, waves in groups.items():
        for component, (low, high) in windows.items():
            mask = (times >= low - 1e-10) & (times <= high + 1e-10)
            covered = len(times) and times[0] <= low + 1e-10 and times[-1] >= high - 1e-10
            scores = waves[:, mask].mean(axis=1) if covered and mask.any() else np.array([])
            scores = scores[np.isfinite(scores)]
            p = np.nan
            if len(scores) >= 3:
                test = permutation_test((scores,), np.mean, permutation_type="samples",
                                        n_resamples=n_resamples, batch=128, random_state=rng)
                p = float(test.pvalue)
            rows.append(dict(condition=condition, component=component, contrast=contrast,
                             window_start_ms=low * 1000, window_end_ms=high * 1000,
                             observations=len(scores), mean_uV=float(scores.mean()) if len(scores) else np.nan,
                             permutation_p=p, permutation_fdr_p=np.nan, seed=seed,
                             max_resamples=n_resamples, status="ok" if np.isfinite(p) else "insufficient data"))
    table = pd.DataFrame(rows)
    if len(table):
        valid = table["permutation_p"].notna()
        if valid.any():
            table.loc[valid, "permutation_fdr_p"] = mne.stats.fdr_correction(table.loc[valid, "permutation_p"].to_numpy())[1]
    return table
