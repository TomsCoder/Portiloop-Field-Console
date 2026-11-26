# Portiloop Field Console (TMDA-PAV)

## Authorship, AI Use, And License

- **Author:** Thomas M.D. Augereau
  ([ORCID 0000-0001-6175-674X](https://orcid.org/0000-0001-6175-674X)),
  CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University.
- **AI use:** the code was developed with AI-assisted code generation under
  the author's direction. The author reviewed it and validated the tasks,
  recordings, and analyses during pilot data collection; the automated tests
  in `tests/` cover the core logic.
- **License:** [PolyForm Noncommercial 1.0.0](LICENSE). The source is
  openly available and free to use, modify, and share for research,
  teaching, and other noncommercial purposes; commercial use is not
  permitted. Because of this restriction, it is source-available rather than
  OSI-approved "open source". Each script carries an
  `SPDX-License-Identifier` line.
- **Citation:** see [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this
  repository" button).

## Repository Layout

This `eLife` branch contains only the tasks and analyses used for the
published data: sensation-level (SL) calibration, computer audio-latency
calibration, active (with practice) and passive gap-deviant MMN, and
eyes-closed resting state, recorded through the experiment console, sequencer,
and Portiloop signal check; and MMN amplitude/latency, obligatory P1-N1-P2
responses, active-MMN behavior, and resting-state analyses, plus the EEG
montage/reference and audio-latency correction utilities.

The files in the repository root are **entry points**: launch them directly,
but keep reusable experiment logic in the `tmda_pav/` Python package. The
underscore is required for Python imports; the GitHub repository remains
named `tmda-pav`. This structure makes
protocol changes easier to locate, review, and test.

## Run The Experiment

- `experiment_console.py`: PySide6 experimenter interface for choosing the
  Data and Shared folders, managing recording IDs, selecting audio devices, recording an
  environment baseline, and launching tasks.
- `portiloop_setup.py`: PySide6 signal-quality console with live traces, PSD,
  montage editing, guided checks, and optional setup EEG recording.
- `sl_task.py`: determine the participant's sensation-level threshold.
- `resting_state.py`: record the eyes-closed resting state by itself.
- `oddball_active_training.py`: run examples and active response practice only.
- `oddball_active.py`: run active MMN with response collection and 3-minute blocks.
- `oddball_passive.py`: run passive MMN without responses and with 5-minute blocks.
- `audio_latency_task.py`: measure software-trigger to Portiloop electrical
  loopback latency for the selected laptop and sound output.
- `oddball_paradigm_with_lsl.py`: shared persistent engine and legacy full-sequence entry point.
- `mne_analysis.py`: produce MMN amplitude/latency, time-frequency, and
  resting-state results.
- `mmn_standard_erp_analysis.py`: obligatory P1-N1-P2 responses to standards
  and pooled stimuli.
- `mmn_behavior_analysis.py`: active-MMN hit rate, reaction time, and d-prime.
- `eeg_montage.py`: inspect the montage/reference and write rereferenced FIF copies.
- `update_audio_latency.py`: create latency-corrected copies of older MMN recordings.

## MMN Analyses

- **MMN ERP and time-frequency** adds signed area under the curve (uV ms)
  in the MMN and P3 windows and a pooled deviant-minus-standard waveform,
  weighted by retained deviant trials. Shading shows the signed integration
  regions and dotted lines connect the peaks. The paired permutation CSV
  tests each deviant and the pooled set using its own preceding retained
  standard in the same block.
- **MMN P1-N1-P2: standards and pooled stimuli** exports both the
  standards-only and all-stimuli ERPs (excluding habituation). It shows
  signed AUC and the P1-to-N1 and N1-to-P2 peak-to-peak differences; missing
  local peaks leave those differences undefined. Permutation tests use
  baseline-corrected cluster window means against zero.
- In the MMN selector, check **Create MMN grand average and matched pre/post
  CI95 plots** for one plot per deviant contrast (plus the pooled contrast).
  Repeats are averaged within participant and suffix. Only participants with
  both `pre` and `post` contribute; the pooled trace weights the two phases
  equally. Intervals are pointwise Student-t 95% intervals across participants,
  not simultaneous bands. A separate paired permutation table tests post
  minus pre within the same participants.
Permutation reports give two-sided sign-flip p-values and Benjamini-Hochberg
adjusted p-values across component/condition tests within each report (within
each context for pre/post). They assume exchangeable signs under the null;
strong serial dependence or order effects warrant caution. These are
window-level tests, not evidence that an individual peak or time point is
significant.

## EEG Montage

**Portiloop EEG** at the top of the experiment console opens a live, view-only
monitor without asking for IDs. It uses the console montage, or the selected
session's physical input map if available, without writing session files.
The **Oscillations** tab shows band RMS for the selected visible EEG channel
over the last minute, using consecutive one-second windows. This is a quick
signal view, not an impedance test or a stable estimate of slow oscillations.
It uses the optional notch but not the trace high/low-pass filters. The full
setup task still offers recording and guided checks; the launch warning for
missing guided reports is opt-in under **EEG montage**.

The electrode picker starts at **All electrodes**, which averages the band
RMS values of the visible physical EEG electrodes, not their raw voltages.
The adjacent **Scalp topography** panel shows the latest one-second window
for a selected band, with named sensor locations from the MNE EEG1005
layout (which includes standard 10-10 sites). Interpolation is restricted
to the measured sensors' convex hull inside the head outline; unmapped
labels and calculated channels are not given invented locations. Fewer
than three non-collinear sensors are displayed as points only. The standalone
monitor requires MNE only for this panel.
**Separate periodic / aperiodic** applies to PSD
and Oscillations. It shows a robust log-log 1/f background fit over 1-55 Hz
and the positive excess above it. This is an exploratory live estimate, not
the offline FOOOF peak model; excess can contain noise, especially in 1 s
windows. The split uses the optional notch, not the trace band-pass.
**Edit Montage** opens the same global editor as the experiment console.
Changes are saved to the shared local console settings and used by future
launches, without changing existing recordings.

In the experiment console, open **Edit EEG montage...**. Enter the electrode
name and signal type for each physical Portiloop input, or use the arrows to
swap two adjacent assignments. CH1-CH8 are the original LSL inputs: the tool
changes which electrode label is assigned to each input, not the order of the
samples arriving from the device. REF and BIAS are separate hardware connections.

With **Use one mapping for all EEG tasks** checked, the console saves the map
on this computer and uses it for new EEG recordings launched from the console,
including sequences, Portiloop setup, and audio-latency calibration. It takes
precedence over per-session electrode assignments. Uncheck it and save to
return to session-specific mappings. Standalone launches still use their
session mapping or the built-in default. With a console-wide map, setup can
still adjust display signals and filters, but cannot change physical assignments.

Existing data is not relabelled. Each new EEG run saves its input map in
`recording_montage.json`. To resume an interrupted run, restore the matching
physical wiring and input map; otherwise start a new run. After changing
assignments, run a new Portiloop signal check before collecting data.

## Share The Portiloop Setup Console

Development remains modular, but `dist/portiloop_setup_standalone.py` is a
generated single-file copy of the setup console and all of its local TMDA-PAV
modules. It can be shared without the repository or the `tmda_pav` package.
The receiving computer still needs Python and the five libraries listed in
`requirements_portiloop_setup.txt`:

```bash
python -m pip install numpy scipy matplotlib PySide6 pylsl
python portiloop_setup_standalone.py
```

The standalone opens directly without requesting Environment, Subject, or
Session IDs. It uses `Standalone/Setup/Setup` internally for its default output
location and report metadata. The three ID command-line options remain
available when structured saving is deliberately needed.

After changing the modular setup console or one of its dependencies, rebuild
the shareable copy and verify that it is current:

```bash
python tools/build_portiloop_setup_standalone.py
python tools/build_portiloop_setup_standalone.py --check
```

## Experiment Sequencer

The experiment console includes a **Sequence** tab for preparing and saving a
complete ordered protocol before data collection. Each step stores its task,
its own optional save suffix, and an embedded snapshot of its task parameters.
**Add step... / Edit... > Parameters...** changes that step without overwriting
its source preset. Repeated steps can use different settings. Steps can be added, edited,
duplicated, removed, and moved up or down, then saved as reusable JSON files.

When **Start sequence** is pressed, the currently selected Environment, Subject,
Session, Laptop, audio output, and microphone are fixed for the whole sequence.
The first task launches through the same calibration, baseline, signal-check,
audio-latency, and resume checks used by individual launches. A successful task
starts the next step automatically. A nonzero exit or an interrupted resumable
recording stops the sequence instead of skipping ahead. **Stop after current
task** preserves the active task and cancels only the remaining steps.

To recover after a stop, select the desired task in the Sequence list and
click **Start from selected step**. The selected task and subsequent steps
keep their saved settings and suffixes. Earlier steps are skipped for this
launch, not rerun or marked as recorded. Select the interrupted step to retry
or resume it, or the next step if you have already verified its recording.

The Portiloop signal-check console is deliberately excluded because it is a
parallel setup tool rather than a bounded experiment step. An editable sequence
example is available at `protocol_presets/sequence_example.json`. Sequence files
are saved under `Shared/protocols/sequences` by default. The saved-protocol
selector in the Sequence tab lists every valid sequence there, while **Open**
can still import a sequence from another location.

Starting a sequence does not add another identifier or directory level. Every
task is saved directly under the selected Session ID, exactly as it would be
when launched individually. The Session ID identifies the study protocol, while
the task suffix and iteration distinguish repeated measurements. Each Session ID
is associated with one saved sequence in Shared. Selecting a Session ID loads
its sequence automatically; the **Associate** button changes the link, and
starting a sequence verifies the association before launching the first task.

## Task Parameters

Every paradigm in the Experiment tab now has **Default settings**, saved presets,
**Import protocol...**, and **Edit protocol...**. Edit the settings and use **Save**
or **Save as...** to select a reusable preset. Presets live in
`Shared/protocols/<task-kind>/`; device selection, IDs, and output folders remain
console settings rather than protocol parameters.

- Active/passive MMN and training: sound type, standard sound, deviant types and
  magnitudes (including combined changes), standard-run probabilities, SOA,
  habituation, break interval, duration or trial count, response windows, and QC.
  Training has its own practice duration and example repetitions.
- Rest: recording duration, end-gong WAV and level.
- SL calibration: noise/tone/WAV stimulus, pitch, duration, ramps, RMS,
  preview interval, level limits, step size, and target sensation level.
- Audio latency: trials, pink-noise duration/amplitude, detection method,
  electrode, filters, threshold, timeout, and checkpoint frequency.

Sequences embed the actual values, so changing or deleting a source preset does
not change an already saved sequence. External WAVs must still be available;
keep them inside the synced Shared tree. Paths are saved relative to the sequence.
Old file-linked sequences remain readable and acquire snapshots when saved.
Changing a sound's spectrum, RMS, or duration can change its hearing threshold;
redo SL calibration with a representative stimulus and the same sound output.

The launcher freezes parameters before starting a child process. Recording runs
retain `task_parameters.json` alongside their existing progress/schedule files;
SL stores parameters in its calibration JSON. Resuming keeps the run's original
settings. Start a new run to apply a changed protocol. An older MMN run without
a parameter snapshot can only resume with its original defaults.

Direct launches accept the same preset with `--parameter-file /path/to/preset.json`.
For tasks with individual CLI timing options, explicit CLI values override the
file values. The Portiloop setup tool retains its own interactive controls.

## Analyze Data

The experiment console uses separate **Experiment** and **Analysis** tabs. The
analysis tab can run MMN, P1-N1-P2, active-MMN behavior, and resting-state derivatives for
chosen recordings, the selected session, or the whole database. Generated
figures and tables are stored in the database under `_derivatives`, so analysis
output remains separate from source recordings.

Every analysis invocation gets a new output folder after input confirmation:

```text
Data/_derivatives/<analysis-name>/<UTC-timestamp>_<unique-token>/
  subjects_summary.csv
  recordings.csv
  summary_columns.json
  analysis_run.json
  recordings/
    0001_P01_pre/
    0002_P01_post/
    0003_P02_post/
```

`subjects_summary.csv` has exactly one row per Subject ID, including when one
subject has multiple environments, sessions, suffixes, or source files. It is
written even for single-file analyses so downstream loading stays consistent.
Columns start with `suffix_<suffix>__environment_<environment>__session_<session>`
and also identify the task, analysis, and measurement. Thus pre/post values are
separate columns that align across participants, rather than separate rows.
Missing values are blank/NaN, never converted to zero. Every recording retains
its source filename, iteration, date and analysis status alongside measurements.
Records with the same suffix/context are sorted by recording date, iteration,
and source path; additional records receive `repeat_02`, `repeat_03`, etc. Values
are never silently averaged or overwritten. Missing suffixes are labelled
`none`, distinct from a literal suffix named `none`.

The summary includes overall metrics and block/condition measures exported by
those outcomes. Detailed MMN time-frequency
and resting time-course data remain in their original per-recording CSV files.
`summary_columns.json` maps every summary cell/column back to its source and IDs;
`recordings.csv` lists input identities and success/failure. The manifest records
settings, computer, UTC times, and per-file outputs, checkpointed after each
recording. Failed recordings remain in the subject table with an error rather
than disappearing. Folders and per-recording output directories are unique, so
neither a second analysis nor identically named input files replace earlier
results. Existing derivative folders are not moved or deleted.

Concatenate matching summary tables across cohorts by rows, or join different
analysis outcomes on `subject`. Read Subject IDs as text, e.g.
`pd.read_csv(path, dtype={"subject": str})`, to preserve leading zeroes. Subject
IDs are the row key across environments; use distinct IDs for distinct people.
Files outside a recognized Data layout receive explicit unidentified IDs and
an identity warning rather than being merged into a guessed participant.
The implementation is shared in `tmda_pav/analysis/runs.py`.

The audio-latency utility also gets an isolated report/summary folder. Its
corrected EEG copies and audit sidecars deliberately remain beside the source
recordings so they stay discoverable for subsequent analyses; original EEG
files are still preserved. Low-level analysis functions retain their explicit
output-directory behavior for programmatic callers, while all script/console
launchers allocate a new analysis run.

All console analyses now share a PySide6 recording-selection table, including
MMN/rest, P1-N1-P2, MMN behavior, and the EEG utilities. The
session/database scope limits the initial search; it no longer bypasses file
confirmation. Discovery runs in the background. The table shows Environment,
Subject and Session IDs, suffix, task/run/date, completion status, file kind,
and EEG latency audit/delay/laptop where applicable. IDs are extracted relative
to the Data root, not the narrowed session search folder. Current task folders
and older `run_XX` folders are supported; CSVs do not require an EEG header.

Use the checkboxes or **Select visible**, and filter by IDs, suffix, mode, event
timing, or text; column headings sort naturally (P2 before P10). Checked files
stay checked across filters, with a visible hidden-selection count. **Clear
selection** clears hidden selections too. **Refresh**, **Choose folder...**, and
**All Data** rescan without changing source data. Missing required companion
files are listed but cannot be checked; passive MMN is excluded from the active
behavior report. Derivatives, checkpoints, calibration folders and secondary
FIF split parts are excluded from discovery.

The reusable file rules and identity rows live in
`tmda_pav/analysis/recordings.py`; the UI is
`tmda_pav/ui/recording_selector.py`. New analysis types register a
`RecordingSource` in `SOURCES` with filename patterns, task restrictions, and any
required companion files, then call `select_recordings(...)`. This keeps file
matching out of individual windows. `discover_paths(...)` exposes the same
rules without a GUI. Explicit CLI input paths and `--all` remain suitable for
unattended scripts. `--select` forces confirmation even alongside `--all`;
cancelling never falls back to processing the latest recording.

The MMN analysis also exports `_halves_blocks.png/.svg/.csv`. Each deviant is
paired with its immediately preceding non-habituation standard; both epochs
must survive the existing EEG/EOG rejection. Reports use mean(Fz, Cz, FC1, FC2)
and the 150-250 ms MMN window, with separate first/second chronological halves
and saved blocks. The chronological cutoff is based on the original stimulus
order, not moved to compensate for rejected trials. Outputs contain clean-pair
counts, rejection fractions, amplitudes, latencies, paired-score SME, and a
bootstrap interval for the second-minus-first mean amplitude change.

Repeated random pair splits also report waveform correlation over 50-350 ms:
the median and 2.5/97.5 percentiles describe within-recording shape consistency.
These percentiles are a split distribution, not a confidence interval for a
population reliability coefficient. Correlation is not amplitude agreement,
and neither temporal halves nor single-person waveform correlation establish
test-retest/psychometric reliability. SME is the primary single-recording score
precision measure. Small groups (under 20 clean pairs) are flagged; unavailable
measures are NaN. Bootstrap/split resampling uses 500 repetitions and a fixed seed.
Block IDs come from saved behavioral rows when stimulus order matches; legacy
fallback block inference is explicitly labelled. These are descriptive measures,
not a confirmatory test of fatigue or a substitute for group-level inference.

### Auditory ERP Scoring

The P1-N1-P2 analysis shares the main MMN preprocessing through
`tmda_pav/analysis/mmn_epochs.py`: legacy timebase handling, unchanged reference,
1-25 Hz filtering, the same EOG cleanup, -200 to 600 ms epochs, linear detrend,
-200 to 0 ms baseline, then EEG/EOG rejection at 100/500 uV peak-to-peak.
The existing main MMN analysis calls the same epoch constructor.

**MMN standards: P1-N1-P2 amplitudes and latencies** pools retained `STANDARD`
and `STANDARD_PRE` trials, excluding habituation. It exports each EEG electrode
and mean(Fz, Cz, FC1, FC2), signed local-peak amplitude/latency, window means,
P1-N1 and N1-P2 peak-to-peak values, and PNG/SVG plots. Defaults are P1 30-80 ms,
N1 80-150 ms, P2 150-250 ms. These windows are configurable, not universal
physiological definitions. Following the local-peak rationale of
[McArthur et al. (2003)](https://doi.org/10.3758/BF03202561), a peak must have
two samples decreasing away on each side. A monotonic segment returns no peak,
not the largest endpoint. Peak-presence, expected-sign and edge flags are saved.
The windows, odd/even splitting and preprocessing differ from that study; this
is not an exact replication of its protocol. All non-habituation standards are
included, unlike that paper's exclusion of standards immediately after deviants.

Choose a scoring JSON with **Choose JSON...** in the console. A complete example
is `analysis_presets/mmn_erp_scoring.json`. The same file works headlessly:

```bash
python mmn_standard_erp_analysis.py --select --database-dir /path/to/Data --analysis-parameters analysis_presets/mmn_erp_scoring.json
```

## Manage Recorded Data

The experiment console's **Manage database...** button opens a guarded identity
correction tool. Select one task-run folder directly below an
Environment/Subject/Session folder, then correct its Environment ID, Subject ID,
Session ID, or optional suffix. The task type, iteration, and recording date are
preserved. Before moving anything, the dialog previews the complete destination
and refuses to overwrite an existing folder.

The move also renames artifacts containing the old subject/session/run stem,
updates identity and path fields in JSON and live SQLite metadata, and writes a
`database_management_history.json` audit file inside the relocated run. It never
moves subject-level SL calibration, environment baselines, laptop calibration,
or existing derivatives. Regenerate derivatives after correcting a recording.
Scientific samples are not rewritten; in particular, existing FIF descriptive
header text remains as originally recorded while the corrected hierarchy,
sidecars, and audit history identify the relocated run.
The manager is unavailable while a task, setup console, or analysis process is
running from the main console.

The former `oddball_paradigm_with_lsl_nonPersistent.py` entry point has been
removed. The console now always launches the persistent recorder.

Active and passive MMN recordings finish with a rapid-MMN
review. Each deviant is analyzed independently against its immediately
preceding standard. The review reports the paired mean-amplitude difference,
latency, artifact retention, and analytic SME for the selected MMN window.
SME is a precision measure rather than evidence that an MMN exists, so the
waveform/effect assessment and the SME target are displayed separately. The
experimenter can stop and save or continue recording an additional extension,
then review the updated estimates again.

## Synced Storage Layout

The console remembers two independent roots, both of which can live anywhere on
the computer. **Create Data + Shared** creates the recommended sibling folders:

- `Data` contains recordings, sound files, checkpoints, and derivatives.
- `Shared` contains ID-list operations, task protocols, and experiment sequences.

The recording hierarchy is:

```text
Data/
  _laptops/
    Laptop ID/
      audio_latency.json
      latency_runs/
  Environment ID/
    environment_baseline_YYYYMMDDTHHMMSSZ.wav
    environment_baseline_YYYYMMDDTHHMMSSZ.json
    Subject ID/
      sl_calibration.json
      Session ID/
        activemmn_001_2026-09-27/
        restingstate_pre_001_2026-09-27/
        activemmn_post_002_2026-09-27/

Shared/
  id_events/
    20260927T150000000000Z_Computer_<unique-id>.json
  participant_ids/
    laptop_letter_events/
  protocols/
    session_sequence_events/
    sequences/
```

Environment, subject, session, and laptop choices are stored as global reusable
lists in `Shared`. Each add, rename, or removal is an immutable file in
`Shared/id_events`, so simultaneous or offline computers contribute separate
changes instead of overwriting one central list. A legacy `.fatiguemmn_ids.json`
file is still read when present. The list editor contains
Add, Rename, and Remove selected controls. Command/Ctrl and Shift selection can
remove several saved IDs at once. In each dropdown, IDs with a folder under the
currently selected parent path appear first in high-contrast text; list-only IDs
follow in muted grey. Rename and removal only change the registry and never alter
recording folders. The console checks `Shared/id_events` every two seconds and
reloads the lists when Syncthing delivers a new event. The displayed Shared ID
status gives the exact directory and event count. **Reload Shared IDs + scan
Data** performs the same reload immediately and merges existing recording
folders back into the shared lists. Standalone and older task folders remain
valid.

**Generate participant ID...** creates a short random ID containing the selected
collection laptop's stable letter, such as `A7KMP`. The four random characters
exclude easily confused `I`, `O`, `0`, and `1`, and the generated ID is reserved
in the shared Subject list immediately. Laptop-letter assignments are also
append-only shared events. Assign a different letter to each collection laptop
while all computers are synchronized before taking them offline; the console
detects known duplicate assignments and will not generate another ID until they
are corrected.

SL calibration is shared by every session for the same subject in the same
environment. Tasks can still be launched without a matching calibration after
an explicit warning.

Selecting an audio output fixes the task stream gain at 50% and asks the
operating system to set its current output to 50%. The status below the selector
shows whether the computer level was verified. If verification is unavailable,
the experimenter must set it manually before continuing.
On Windows, the output list uses the same WASAPI endpoint view that PsychoPy
uses for playback. The selected audio backend is passed to every sound task and
stored with SL and laptop-latency calibrations, so a display name from another
PortAudio host API cannot be mistaken for a playable PsychoPy endpoint.

Environment baselines are recorded with the selected microphone. The WAV and
JSON metrics are saved directly in the environment folder. Reported levels are
`dBFS` (digital full scale), not absolute `dB SPL`; absolute acoustic levels
require a calibrated microphone and a measured sensitivity offset.

Every EEG task also records that microphone in parallel. The console requires
a baseline made with the selected microphone before launch. The resulting WAV
is trimmed to the first and last EEG timestamps, and its JSON sidecar records
the LSL alignment, baseline source, one-second RMS measurements, and merged
10 dB level bands. Consecutive windows in one band become a duration-bearing
FIF annotation such as `SOUND_ABOVE_BASELINE_10_20_DB`; sound at or below the
baseline is labeled `SOUND_AT_OR_BELOW_BASELINE`.

At each sound-recording save, a matching
`*_environment_audio_levels.png` overview is generated. It shows a compressed
microphone waveform and the one-second increase over baseline across the full
EEG recording. Colored backgrounds identify the merged 10 dB sound-level bands.

## Audio Latency Calibration

The experiment console shows whether the selected laptop and sound output have
a matching latency calibration. The `Computer audio latency calibration` task
plays a repeatable 1000 ms pink-noise burst and measures the first sustained
filtered electrical transient on a selected Portiloop input. Closely spaced
filter lobes are treated as one transient, and the strongest lobe's first
threshold crossing defines the delay; the transient peak is retained for QC.
The task displays the raw and optionally filtered microvolt trace beside a
raw-signal spectrogram. High-pass and low-pass values are editable, and setting
either value to zero disables that side of the filter. It saves every attempt
immediately, plus continuous raw EEG, trigger-aligned responses, a delay
histogram, per-trial delay bars, and an ERP heatmap.

This is an electrical fixture test only: no participant may be connected, and
the headphone output must be appropriately isolated or attenuated before it is
connected to an EEG input. A completed calibration with at least 10 detected
onsets becomes `_laptops/<Laptop ID>/audio_latency.json`. Active and passive MMN
load the matching laptop/output calibration and add its mean delay to auditory
event timestamps. Every new
FIF stores a machine-readable `TMDA_PAV_AUDIO_LATENCY_JSON` audit record in its
description, including the applied value, laptop, calibration source, and whether
event timestamps were corrected. NPZ and task metadata files retain the same
information. A delay range greater than 10 ms is reported as a warning.

Older MMN recordings can be corrected without replacing the original file after
a usable laptop calibration exists. In the experiment console, open **Analysis**,
select **EEG utility: apply laptop audio latency**, choose one or more FIF files,
and choose the laptop whose calibration should be applied. The console reads
calibrations from the configured Data folder, currently expected to contain
`_laptops/<Laptop ID>/audio_latency.json`.

The same operation is available from the command line:

```bash
python update_audio_latency.py recording_raw.fif \
  --database-dir /path/to/Data \
  --laptop-id GAIA \
  --assume-uncorrected
```

The command shifts the standard, habituation, and DEV5/DEV10/DEV15 annotations
and corresponding `STI 014` markers by `new correction - previously applied
correction`. It writes a new `_latency_<value>ms_raw.fif` plus a JSON audit
sidecar. Files without audit metadata require `--assume-uncorrected`; custom
paradigms require one `--label <annotation>` argument per auditory event label.

## Progressive Saving and Resume

Every EEG recording writes incoming samples and events to a live SQLite recovery
file while the task is running. A `task_state.json` file records the original
task settings or randomized plan, completed trials, completed blocks, checkpoint
files, and run status using atomic replacements.

Completed blocks are exported under `checkpoints/block_XXX/` without stopping
acquisition. Computer latency calibration checkpoints every 10 trials by
default; this block size can be changed with `--trials-per-block`. MMN uses its existing three- or five-minute blocks and also saves
each block as a standalone FIF with its synchronized microphone audio. The latency
table is additionally replaced atomically after every calibration trial.

When the experiment console finds an unfinished run for the selected identity,
it offers **Resume**, **Start new**, or **Cancel**. Resume reopens the same live EEG
database, restores the original trial plan and completed behavior, and continues
at the next unsaved trial. Start new preserves the
old folder as an abandoned run and creates a separate run. A completed run is
never reopened or overwritten. The same behavior is available to direct script
launches through `--resume` and `--no-resume`.

## Module Map

| Folder | Responsibility | Typical reason to edit it |
| --- | --- | --- |
| `tmda_pav/audio/` | Waveform generation, WAV normalization, device discovery, stream gain | Change noise, ramps, gaps, gong processing, or output selection |
| `tmda_pav/config/` | Montage defaults and session-level validation | Change electrode names/types or filter defaults |
| `tmda_pav/experiment/` | Trial sequence, response scoring, IDs | Change probabilities, blocks, habituation, or behavioral rules |
| `tmda_pav/recording/` | LSL connection and timestamp policy | Change stream discovery, buffering, or clock correction |
| `tmda_pav/analysis/` | Reusable online/offline analysis code | Change MMN or resting-state calculations |
| `tmda_pav/setup/` | Setup-console acquisition helpers | Change responsive LSL reception during electrode setup |
| `tmda_pav/tasks/` | Standalone task windows | Change the audio-latency calibration task |
| `tests/` | Fast checks that do not require EEG or audible playback | Verify protocol logic before a session |

## Sound Path

All calibration and MMN noise waveforms are created by
`tmda_pav.audio.stimuli.make_noise_burst`. Its processing order is:

1. Generate white or pink noise.
2. Apply the outside onset/offset ramp.
3. Normalize to the requested RMS.
4. Insert a deviant gap when requested.
5. Apply the participant's calibrated amplitude.

The gap is deliberately inserted after normalization. Renormalizing a deviant
after removing samples would raise the level of its remaining noise and add a
second cue besides the gap.

## Troubleshooting Order

1. Confirm the database, Environment ID, Subject ID, and Session ID.
2. Confirm that `sl_calibration.json` exists in the subject folder.
3. Confirm the selected audio endpoint and stream gain match calibration.
4. Run `portiloop_setup.py` and save its quality report.
5. Run the MMN demo before starting EEG recording.
6. Keep the operating-system and physical headphone volume unchanged.

Run the fast module checks with:

```bash
python -m unittest discover -s tests
```

Install the complete runtime, including the PySide6 console, with:

```bash
python -m pip install -r requirements.txt
```

## Coding Convention

New reusable behavior belongs in the narrowest matching `tmda_pav/`
subfolder. Root entry points should coordinate windows, task state, and calls
into those modules; they should not acquire a second implementation of sound,
trial, scoring, or stream logic.

New scripts start with the standard header block (project, author, AI-use
statement, `SPDX-License-Identifier`) used throughout the repository.
