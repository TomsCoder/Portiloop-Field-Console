# EEG Montage And Reference

In the experiment console's **Analysis** tab, select **EEG utility: montage and
reference**. The shared recording table finds all continuous FIF files in Data.
Choose one or more files; the utility's file dropdown lets you inspect/save each.
It can also be launched with `python eeg_montage.py --database-dir /path/to/Data`.

The inspector shows the stored channel order, types, bad-channel flags, saved
coordinates in metres, current EEG reference, and acquisition hardware reference.
The electrode diagram uses standard EEG1005 layout locations as a **schematic**,
not digitized participant positions. Missing/unknown coordinates are not invented
in the source data. Reference stars identify the current reference electrode(s).

## Cz To Mean Mastoid Reference

For recordings acquired with REF at Cz and TP9/TP10 as sampled input electrodes:

1. Verify the physical electrode names and hardware wiring.
2. If an older file incorrectly says TP9, enable **Correct / specify the current
   reference electrode**, enter `Cz`, and confirm the provenance checkbox. The
   original file is not edited. Unknown reference files also require this step.
3. Choose **Selected electrode(s), averaged** and check `TP9` and `TP10`.
4. Click **Save New FIF Copy** and confirm.

The original reference, when missing from the recorded channels, is added as a
zero-valued EEG channel before rereferencing. Each EEG channel is then transformed
by subtracting the mean of the selected electrodes. Thus the recovered Cz becomes
`Cz - mean(TP9, TP10)`, not an absolute potential measurement. Existing recorded
channels are never renamed/replaced with zeros. This follows MNE's documented
[reference recovery workflow](https://mne.tools/stable/auto_tutorials/preprocessing/55_setting_eeg_reference.html).
An arbitrary unmeasured scalp electrode cannot be recovered this way.

The reference electrodes must be EEG channels and must not be marked bad. All
EEG channels, including marked-bad ones, receive the same reference subtraction;
bad channels retain their flags. EOG, ECG, EMG, misc and trigger data are unchanged.
Annotations, durations, recording start/sample indices, sampling rate and audio
latency audit are retained. No filtering or resampling is performed.

Average EEG referencing includes the restored original reference and excludes
bad electrodes from the reference average. Explicit mastoid averaging uses only
the selected mastoids. Active projection operators are refused rather than
silently altering their interpretation. Missing multi-electrode references cannot
be restored as independent zero channels. Output requiring FIF splitting is
currently refused safely; ordinary eight-channel task recordings fit one FIF.

## Saved Copies And Audits

Outputs are beside their sources, for example
`subject_ref-mean_TP9_TP10_raw.fif`, with numeric disambiguation if it already exists.
The original is never overwritten. Saving uses double-precision FIF data to avoid
another float32 quantization of the transformed samples. An embedded
`TMDA_PAV_EEG_REFERENCE_JSON:` description record and `.reference.json` sidecar
track the original/current reference, source path, selected reference channels,
restored channels, explicit metadata overrides, timestamp and full conversion
history. Keep FIF files with their sidecars when sharing; the embedded audit is
sufficient for reference discovery even without the sidecar. A later rereference
to Cz can recover the original Cz-relative channel differences, subject to prior
processing and numerical precision, but cannot undo lost/clipped acquisition data.

The recording selector now has an **EEG reference** column and exact-value filter
for every analysis. A structured reference audit takes precedence over older
description text. Legacy hardware labels are shown with a provenance warning;
software-referenced files without a usable current-reference audit show Unknown.
No reference is inferred from today's montage settings or the absence of Cz.
Original and transformed recordings remain separate rows: filter/select the
desired version to avoid analysing the same recording twice.

## New Acquisition Reference Metadata

**Edit EEG montage...** in the experiment/setup console now includes a **Hardware
REF electrode** field. Set `Cz` there and assign the sampled inputs to their actual
electrodes (including both TP9 and TP10); REF is not one of those eight inputs.
This field records physical wiring; it does not electronically change the device
reference. New task snapshots preserve it, FIF exports use that saved reference,
and interrupted runs refuse a different montage/reference. Existing recordings
are not retrospectively relabelled. The default remains TP9 for other setups.

For unattended conversion with an explicit legacy correction:

```bash
python eeg_montage.py /path/to/recording_raw.fif \
    --database-dir /path/to/Data --reference TP9 TP10 \
    --source-reference Cz --confirm-source-reference
```

Only use that source override after verifying wiring. Already rereferenced files
must use their saved software reference history, not an asserted new hardware
label. CLI batch runs create isolated reports in `_derivatives/eeg_montage`;
converted FIFs remain in their original Data task folder. No dependency was added.
