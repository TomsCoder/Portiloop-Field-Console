# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Common MMN epoch construction for ERP, precision, and ERA exports."""

from contextlib import contextmanager

import mne
import numpy as np

from .mmn_trials import mmn_event_spec
from .mne_io import find_events_from_raw


def make_mmn_epochs(raw, events, event_id, eog_channel, *, tmin, tmax, baseline,
                    reject_uv, eog_reject_uv):
    """Detrend, baseline, then reject with the same EEG/EOG rules everywhere."""
    picks = list(mne.pick_types(raw.info, eeg=True, eog=False, stim=False))
    if eog_channel in raw.ch_names:
        picks.append(raw.ch_names.index(eog_channel))
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        detrend=1, baseline=baseline, picks=picks, reject=None,
                        preload=True, verbose=False)
    reject = {"eeg": reject_uv * 1e-6}
    if eog_channel is not None:
        reject["eog"] = eog_reject_uv * 1e-6
    epochs.drop_bad(reject=reject, verbose=False)
    if not len(epochs):
        raise ValueError("No MMN epochs survived artifact rejection.")
    return epochs


@contextmanager
def load_mmn_epochs(path):
    """Apply the main MMN pipeline, preserving original stimulus order for pairing."""
    import mne_analysis as analysis

    clean, original, eog, cleanup = analysis.load_preprocessed_raw(path, analysis.L_FREQ, analysis.H_FREQ)
    try:
        ids, conditions, _ = mmn_event_spec(original, path, analysis.EVENT_ID)
        events, source = find_events_from_raw(original, ids)
        present = {name: code for name, code in ids.items()
                   if name in conditions and np.any(events[:, 2] == code)}
        if not present:
            raise ValueError("No MMN stimulus conditions are present.")
        epochs = make_mmn_epochs(clean, events, present, eog, tmin=analysis.EPOCH_TMIN,
                                  tmax=analysis.EPOCH_TMAX, baseline=analysis.BASELINE,
                                  reject_uv=analysis.REJECT_UV, eog_reject_uv=analysis.EOG_REJECT_UV)
        provenance = {"filter_hz": [analysis.L_FREQ, analysis.H_FREQ],
                      "epoch_sec": [analysis.EPOCH_TMIN, analysis.EPOCH_TMAX],
                      "baseline_sec": list(analysis.BASELINE), "detrend": 1,
                      "reject_eeg_uV": analysis.REJECT_UV, "reject_eog_uV": analysis.EOG_REJECT_UV,
                      "eog_cleanup": {**cleanup, "ica_excluded": [int(value) for value in cleanup.get("ica_excluded", [])]},
                      "event_source": source,
                      "reference": "unchanged from main MMN preprocessing"}
        yield epochs.copy().pick("eeg"), events, ids, provenance
    finally:
        clean.close()
        original.close()
