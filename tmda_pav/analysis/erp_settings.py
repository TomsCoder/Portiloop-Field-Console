# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Saved, reproducible scoring windows for auditory ERPs."""

from dataclasses import asdict, dataclass, field
import json
import math

# Fields written by earlier versions for reliability/ERA analyses that are not
# part of this release; parameter files containing them still load.
LEGACY_KEYS = frozenset({
    "bootstrap_repetitions", "snr_bootstrap_repetitions", "trial_subsets", "seed",
    "waveform_window_ms", "snr_window_ms", "snr_threshold_db", "itc_frequencies_hz",
    "era_components", "era_chains", "era_iterations", "era_max_trials",
    "era_dependability_threshold", "era_subject_specific",
})


@dataclass
class ERPSettings:
    component_windows_ms: dict = field(default_factory=lambda: {
        "P1": [30., 80.], "N1": [80., 150.], "P2": [150., 250.],
        "MMN": [150., 250.], "P3": [250., 350.],
    })

    def validate(self):
        if set(self.component_windows_ms) != {"P1", "N1", "P2", "MMN", "P3"}:
            raise ValueError("Supply windows for P1, N1, P2, MMN, and P3.")
        for window in self.component_windows_ms.values():
            if len(window) != 2 or not all(math.isfinite(float(x)) for x in window) or window[0] >= window[1]:
                raise ValueError("Analysis windows need two increasing finite millisecond values.")
        return self

    def as_dict(self):
        return asdict(self)


def load_erp_settings(path=None):
    if not path:
        return ERPSettings().validate()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("ERP parameters must be a JSON object.")
    return ERPSettings(**{key: value for key, value in payload.items() if key not in LEGACY_KEYS}).validate()
