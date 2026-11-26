# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One MMN contrast: deviant minus the mean of all retained task standards."""

import numpy as np

STANDARD_NAMES = ("STANDARD", "STANDARD_PRE")
STANDARD_REFERENCE = "ALL_STANDARDS"
DIFFERENCE_KIND = "mean_standard_difference"
REFERENCE_METHOD = "all_retained_task_standards_excluding_habituation"


def difference_trials(deviants, standards):
    """Display trials share a reference; their errors are not independent."""
    deviants, standards = np.asarray(deviants), np.asarray(standards)
    return deviants - standards.mean(axis=0) if len(standards) else np.empty((0, deviants.shape[-1]))


def difference_sem(deviants, standards):
    """SE of two independent condition means, including reference uncertainty."""
    deviants, standards = np.asarray(deviants), np.asarray(standards)
    if len(deviants) < 2 or len(standards) < 2:
        return np.full(deviants.shape[1:], np.nan)
    return np.sqrt(deviants.var(axis=0, ddof=1) / len(deviants) +
                   standards.var(axis=0, ddof=1) / len(standards))
