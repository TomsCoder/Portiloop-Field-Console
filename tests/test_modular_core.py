# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fast regression checks for hardware-independent protocol components."""

import unittest
from unittest import mock
import csv
import json
import os
import sqlite3
import sys
import tempfile
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tmda_pav.audio.output import (
    DEFAULT_AUDIO_VOLUME_PCT,
    audio_volume_factor,
    configure_psychopy_audio,
    query_audio_output_devices,
    requested_audio_library,
    requested_audio_volume_pct,
)
from tmda_pav.audio.stimuli import make_noise_burst
from tmda_pav.audio.multifeature import build_multifeature_waveform
from tmda_pav.analysis.audio_latency import (
    compute_latency_spectrogram,
    detect_filtered_transient,
    detect_sustained_broadband_signal,
    detect_electrical_onset,
    filter_latency_signal,
    summarize_latency,
)
from tmda_pav.analysis.rapid_mmn import analytic_sme, compute_rapid_mmn_qc
from tmda_pav.analysis.mne_io import timestamp_derived_sfreq
from tmda_pav.analysis.erp_metrics import mmn_p3_metrics
from tmda_pav.analysis.tables import contextualize_metric_columns
from tmda_pav.audio.environment import record_environment_baseline
from tmda_pav.audio.monitoring import (
    SynchronizedSoundRecorder,
    analyze_relative_sound_levels,
    find_environment_baseline,
)
from tmda_pav.config.database import (
    IDRegistry,
    calibration_file,
    order_ids_for_display,
    session_directory,
)
from tmda_pav.config.laptop import (
    laptop_latency_file,
    laptop_latency_run_summaries,
    load_laptop_audio_latency,
)
from tmda_pav.config.multifeature import (
    default_multifeature_protocol,
    validate_multifeature_protocol,
)
from tmda_pav.config.protocol_catalog import discover_protocols, protocol_directory
from tmda_pav.config.participant_ids import (
    assign_laptop_letter,
    available_laptop_letters,
    generate_participant_id,
    load_laptop_letter_assignments,
)
from tmda_pav.config.sequencer import (
    associate_session_sequence,
    load_sequence_protocol,
    load_session_sequence_associations,
    save_sequence_protocol,
    session_sequence_path,
    validate_sequence_protocol,
)
from tmda_pav.experiment.behavior import classify_responses, summarize_blocks
from tmda_pav.experiment.entrypoints import run_oddball_component
from tmda_pav.experiment.modes import resolve_oddball_mode
from tmda_pav.experiment.session import clean_identifier
from tmda_pav.experiment.progress import (
    configure_task_plan,
    load_task_state,
    mark_task_completed,
    mark_task_interrupted,
    update_task_progress,
)
from tmda_pav.experiment.task_session import (
    build_task_run_name,
    prepare_task_session,
)
from tmda_pav.experiment.tasks import TASKS, build_task_command
from tmda_pav.experiment.analyses import (
    ANALYSES,
    ANALYSIS_SCOPE_DATABASE,
    ANALYSIS_SCOPE_SESSION,
    build_analysis_command,
)
from tmda_pav.experiment.trials import build_blocked_trial_sequence
from tmda_pav.recording.continuous import ContinuousLSLRecorder
from tmda_pav.recording.audio_latency_metadata import (
    build_audio_latency_audit,
    embed_audio_latency_audit,
    extract_audio_latency_audit,
    inspect_fif_audio_latency,
    summarize_audio_latency_audit,
)
from tmda_pav.recording.audio_latency_correction import apply_audio_latency_to_fif
from tmda_pav.recording.lsl import connect_lsl, timestamp_derived_sample_rate
from tmda_pav.setup.scaling import adaptive_axis_limits


class StimulusTests(unittest.TestCase):
    def test_multifeature_waveform_combines_deviances(self):
        protocol = default_multifeature_protocol()
        protocol["sound_type"] = "tones"
        protocol["deviants"] = [{
            "id": "combined",
            "label": "Combined",
            "features": {
                "intensity": {"delta_db": -6.0},
                "gap": {"duration_ms": 10.0, "onset_ms": 100.0},
                "pitch": {"semitones": 2.0},
            },
        }]
        protocol = validate_multifeature_protocol(protocol)
        waveform = build_multifeature_waveform(
            protocol,
            "combined",
            sample_rate=10000,
            rng=np.random.default_rng(3),
            calibrated_amplitude=0.5,
        )
        self.assertEqual(len(waveform), 2000)
        self.assertTrue(np.allclose(waveform[1010:1090], 0.0))
        protocol["deviants"][0]["features"] = {"omission": {"enabled": True}}
        omitted = build_multifeature_waveform(
            protocol,
            "combined",
            sample_rate=10000,
            rng=np.random.default_rng(3),
            calibrated_amplitude=0.5,
        )
        self.assertTrue(np.all(omitted == 0.0))

    def test_standard_has_requested_rms_and_amplitude(self):
        waveform = make_noise_burst(
            noise_type="pink",
            duration_sec=0.2,
            sample_rate=44100,
            rng=np.random.default_rng(7),
            target_rms=0.2,
            amplitude=0.25,
            outer_ramp_ms=1.0,
        )
        self.assertEqual(len(waveform), 8820)
        self.assertAlmostEqual(float(np.sqrt(np.mean(waveform ** 2))), 0.05, places=12)

    def test_deviant_gap_is_silent_and_not_renormalized(self):
        standard = make_noise_burst(
            noise_type="pink",
            duration_sec=0.2,
            sample_rate=1000,
            rng=np.random.default_rng(11),
            target_rms=0.2,
            outer_ramp_ms=1.0,
        )
        deviant = make_noise_burst(
            noise_type="pink",
            duration_sec=0.2,
            sample_rate=1000,
            rng=np.random.default_rng(11),
            target_rms=0.2,
            outer_ramp_ms=1.0,
            gap_onset_sec=0.1,
            gap_duration_sec=0.01,
            gap_ramp_ms=1.0,
        )
        np.testing.assert_array_equal(deviant[100:110], 0.0)
        self.assertLess(np.sqrt(np.mean(deviant ** 2)), np.sqrt(np.mean(standard ** 2)))


class TrialAndBehaviorTests(unittest.TestCase):
    def test_experiment_sequence_preserves_order_and_suffixes(self):
        protocol = validate_sequence_protocol({
            "schema_version": 1,
            "name": "Pre post protocol",
            "steps": [
                {"task_key": "rest", "suffix": "pre", "parameter_file": ""},
                {"task_key": "active", "suffix": "post", "parameter_file": ""},
            ],
        })
        self.assertEqual(
            [(step["task_key"], step["suffix"]) for step in protocol["steps"]],
            [("rest", "pre"), ("active", "post")],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sequence.json")
            save_sequence_protocol(path, protocol)
            loaded = load_sequence_protocol(path)
        self.assertEqual(loaded["name"], "Pre post protocol")
        self.assertEqual(loaded["steps"], protocol["steps"])

    def test_shared_catalog_tracks_multiple_sequence_protocols(self):
        with tempfile.TemporaryDirectory() as shared_dir:
            directory = protocol_directory(shared_dir, "sequences")
            for name in ("Morning protocol", "Evening protocol"):
                save_sequence_protocol(
                    os.path.join(directory, f"{name.split()[0].lower()}.json"),
                    {
                        "name": name,
                        "steps": [
                            {"task_key": "rest", "suffix": "", "parameter_file": ""}
                        ],
                    },
                )
            entries = discover_protocols(shared_dir, "sequences")
        self.assertEqual([entry.name for entry in entries], [
            "Evening protocol", "Morning protocol",
        ])

    def test_saved_sequence_uses_portable_relative_parameter_paths(self):
        with tempfile.TemporaryDirectory() as shared_dir:
            from tmda_pav.config.task_protocols import default_task_protocol, save_task_protocol
            parameter_dir = protocol_directory(shared_dir, "rest")
            sequence_dir = protocol_directory(shared_dir, "sequences")
            parameter_path = save_task_protocol("rest", os.path.join(parameter_dir, "rest.json"),
                                                default_task_protocol("rest"))
            sequence_path = os.path.join(sequence_dir, "rest_sequence.json")
            save_sequence_protocol(
                sequence_path,
                {
                    "name": "Portable rest",
                    "steps": [{
                        "task_key": "rest",
                        "suffix": "",
                        "parameter_file": parameter_path,
                    }],
                },
            )
            with open(sequence_path, encoding="utf-8") as sequence_file:
                saved = json.load(sequence_file)
            loaded = load_sequence_protocol(sequence_path)
        self.assertEqual(saved["steps"][0]["parameter_file"], "../rest/rest.json")
        self.assertEqual(loaded["steps"][0]["parameter_file"], parameter_path)

    def test_session_id_has_one_shared_sequence_association(self):
        with tempfile.TemporaryDirectory() as shared_dir:
            sequence_dir = protocol_directory(shared_dir, "sequences")
            first_path = save_sequence_protocol(
                os.path.join(sequence_dir, "first.json"),
                {
                    "name": "First protocol",
                    "steps": [{"task_key": "rest", "suffix": "", "parameter_file": ""}],
                },
            )
            second_path = save_sequence_protocol(
                os.path.join(sequence_dir, "second.json"),
                {
                    "name": "Second protocol",
                    "steps": [{"task_key": "sl", "suffix": "", "parameter_file": ""}],
                },
            )
            associate_session_sequence(shared_dir, "Study_A", first_path)
            self.assertEqual(session_sequence_path(shared_dir, "Study_A"), first_path)
            associate_session_sequence(shared_dir, "Study_A", second_path)
            self.assertEqual(session_sequence_path(shared_dir, "Study_A"), second_path)
            self.assertEqual(
                load_session_sequence_associations(shared_dir)["Study_A"],
                "protocols/sequences/second.json",
            )

            external_path = os.path.join(os.path.dirname(shared_dir), "external.json")
            save_sequence_protocol(
                external_path,
                {
                    "name": "External",
                    "steps": [{"task_key": "rest", "suffix": "", "parameter_file": ""}],
                },
            )
            with self.assertRaisesRegex(ValueError, "inside Shared"):
                associate_session_sequence(shared_dir, "Study_B", external_path)

    def test_sequence_excludes_setup_console(self):
        with self.assertRaisesRegex(ValueError, "unavailable task"):
            validate_sequence_protocol({
                "name": "Invalid setup sequence",
                "steps": [{"task_key": "setup", "suffix": "", "parameter_file": ""}],
            })

    def test_active_and_passive_modes_have_distinct_breaks_and_responses(self):
        active = resolve_oddball_mode("task", "active")
        passive = resolve_oddball_mode("task", "passive")
        self.assertTrue(active.response_enabled)
        self.assertEqual(active.break_interval_sec, 180.0)
        self.assertFalse(passive.response_enabled)
        self.assertEqual(passive.break_interval_sec, 300.0)

    @mock.patch("tmda_pav.experiment.entrypoints.runpy.run_path")
    def test_component_entrypoint_forces_requested_mode(self, run_path):
        dispatched_arguments = []
        run_path.side_effect = lambda *_args, **_kwargs: dispatched_arguments.extend(
            __import__("sys").argv
        )
        with mock.patch("sys.argv", ["oddball_passive.py", "--subject-id", "P01"]):
            run_oddball_component("task", "passive")

        run_path.assert_called_once()
        self.assertEqual(
            dispatched_arguments[-4:],
            ["--component", "task", "--task-mode", "passive"],
        )

    def test_each_block_starts_with_habituation_standards(self):
        sequence, habituation = build_blocked_trial_sequence(
            40,
            20,
            3,
            {1: 1.0},
            ["dev5", "dev10"],
            4,
            np.random.default_rng(3),
        )
        self.assertEqual(len(sequence), 40)
        for block_start in (0, 20):
            self.assertEqual(sequence[block_start:block_start + 3], ["standard"] * 3)
            self.assertEqual(habituation[block_start:block_start + 3], [True] * 3)

    def test_response_is_used_once(self):
        trials = pd.DataFrame({
            "is_deviant": [True, True],
            "actual_onset_lsl": [1.0, 1.4],
            "block_idx": [1, 1],
        })
        scored, false_alarms = classify_responses([1.5, 3.0], trials, (0.1, 0.6))
        self.assertEqual(list(scored["outcome"]), ["hit", "miss"])
        self.assertEqual(false_alarms, [3.0])
        summary = summarize_blocks(scored, false_alarms, 1.0, 1.0, 180.0, 0.6)
        self.assertEqual(int(summary.loc[0, "n_hits"]), 1)


class ValidationTests(unittest.TestCase):
    def test_luck_analytic_sme_and_deviant_specific_rapid_qc(self):
        scores = np.asarray([-2.0, -1.0, -3.0, -2.5])
        self.assertAlmostEqual(
            analytic_sme(scores),
            float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
        )

        fs = 250.0
        timestamps = np.arange(0.0, 45.0, 1.0 / fs)
        rng = np.random.default_rng(14)
        data = rng.normal(0.0, 0.08, (len(timestamps), 4))
        rows = []
        for pair_index in range(20):
            standard_onset = 1.0 + pair_index * 2.0
            deviant_onset = standard_onset + 0.8
            deviant_type = "pitch" if pair_index % 2 == 0 else "gap"
            amplitude = -2.0 if deviant_type == "pitch" else -4.0
            response = amplitude * np.exp(
                -0.5 * ((timestamps - (deviant_onset + 0.17)) / 0.035) ** 2
            )
            data += response[:, None]
            rows.extend([
                {
                    "stim_type": "standard",
                    "is_habituation": False,
                    "actual_onset_lsl": standard_onset,
                },
                {
                    "stim_type": deviant_type,
                    "is_deviant": True,
                    "actual_onset_lsl": deviant_onset,
                },
            ])
        qc = compute_rapid_mmn_qc(
            data,
            timestamps,
            rows,
            ["Fz", "Cz", "FC1", "FC2"],
            ["eeg"] * 4,
            fs,
            deviant_types=["pitch", "gap"],
            minimum_accepted_per_deviant=5,
            sme_criterion_uv=0.5,
        )
        self.assertTrue(qc["available"])
        self.assertEqual(set(qc["deviants"]), {"pitch", "gap"})
        self.assertLess(
            qc["deviants"]["gap"]["mmn_mean_amplitude_uV"],
            qc["deviants"]["pitch"]["mmn_mean_amplitude_uV"],
        )
        self.assertIn("analytic_sme_uV", qc["deviants"]["pitch"])

    def test_multifeature_protocol_validation_enforces_probability_total(self):
        protocol = validate_multifeature_protocol(default_multifeature_protocol())
        self.assertEqual(protocol["task_mode"], "passive")
        self.assertEqual(sum(protocol["standard_run_probabilities"].values()), 100.0)
        protocol["standard_run_probabilities"] = {"1": 30, "2": 30}
        with self.assertRaisesRegex(ValueError, "sum to 100"):
            validate_multifeature_protocol(protocol)

    def test_electrical_loopback_onset_and_variability_warning(self):
        sample_rate = 500.0
        timestamps = np.arange(500) / sample_rate + 99.8
        data = np.zeros((500, 2), dtype=float)
        onset_index = int(np.searchsorted(timestamps, 100.034))
        data[onset_index:onset_index + 5, 0] = 150.0
        result = detect_electrical_onset(
            data,
            timestamps,
            trigger_lsl=100.0,
            channel_index=0,
            search_end_lsl=100.2,
            minimum_threshold=20.0,
        )
        self.assertIsNotNone(result["onset_lsl"])
        self.assertAlmostEqual(result["onset_lsl"], timestamps[onset_index], places=9)
        self.assertIsNotNone(result["offset_lsl"])
        self.assertAlmostEqual(result["signal_duration_ms"], 10.0, places=6)
        self.assertEqual(result["reason"], "detected")
        stable = summarize_latency([34.0, 35.0, 36.0])
        variable = summarize_latency([30.0, 41.0])
        self.assertFalse(stable["variability_warning"])
        self.assertTrue(variable["variability_warning"])

    def test_electrical_loopback_ignores_unpaired_shift_before_pulse(self):
        sample_rate = 500.0
        timestamps = np.arange(600) / sample_rate + 199.5
        data = np.zeros((600, 1), dtype=float)
        distractor = int(np.searchsorted(timestamps, 200.012))
        data[distractor, 0] = 300.0
        onset_index = int(np.searchsorted(timestamps, 200.080))
        offset_index = onset_index + 10
        data[onset_index:offset_index, 0] = 120.0

        result = detect_electrical_onset(
            data,
            timestamps,
            trigger_lsl=200.0,
            channel_index=0,
            search_end_lsl=200.3,
            minimum_threshold=20.0,
            expected_signal_duration_sec=0.020,
        )

        self.assertAlmostEqual(result["onset_lsl"], timestamps[onset_index], places=9)
        self.assertAlmostEqual(result["offset_lsl"], timestamps[offset_index], places=9)
        self.assertAlmostEqual(result["signal_duration_ms"], 20.0, places=6)

    def test_filtered_transient_detection_tracks_first_excursion(self):
        sample_rate = 500.0
        timestamps = np.arange(600) / sample_rate + 299.5
        rng = np.random.default_rng(3)
        data = rng.normal(0.0, 0.05, (600, 1))
        onset_index = int(np.searchsorted(timestamps, 300.080))
        offset_index = onset_index + 6
        data[onset_index:offset_index, 0] -= 30.0

        result = detect_filtered_transient(
            data,
            timestamps,
            trigger_lsl=300.0,
            channel_index=0,
            search_end_lsl=300.5,
            minimum_threshold=1.0,
        )

        self.assertGreaterEqual(result["onset_lsl"], 300.0)
        self.assertLess(result["onset_lsl"], timestamps[onset_index])
        self.assertGreater(result["transient_peak_lsl"], result["onset_lsl"])
        self.assertEqual(result["transient_polarity"], "negative")
        self.assertLess(result["signal_duration_ms"], 80.0)
        self.assertEqual(
            result["detection_method"],
            "first_sustained_filtered_excursion",
        )

    def test_filtered_transient_search_ignores_later_offset_artifact(self):
        sample_rate = 500.0
        timestamps = np.arange(600) / sample_rate + 399.5
        data = np.zeros((600, 1), dtype=float)
        offset_index = int(np.searchsorted(timestamps, 400.100))
        data[offset_index:offset_index + 6, 0] = 300.0

        result = detect_filtered_transient(
            data,
            timestamps,
            trigger_lsl=400.0,
            channel_index=0,
            search_end_lsl=400.5,
            onset_search_end_lsl=400.080,
            minimum_threshold=1.0,
        )

        self.assertIsNone(result["onset_lsl"])
        self.assertEqual(result["reason"], "no_filtered_transient")

    def test_broadband_fallback_uses_other_channels_and_stimulus_duration(self):
        sample_rate = 500.0
        timestamps = np.arange(1000) / sample_rate + 499.5
        rng = np.random.default_rng(17)
        data = rng.normal(0.0, 0.08, (1000, 4))
        onset_lsl = 500.026
        offset_lsl = onset_lsl + 1.0
        signal_mask = (timestamps >= onset_lsl) & (timestamps < offset_lsl)
        broadband = rng.normal(0.0, 18.0, np.count_nonzero(signal_mask))
        data[signal_mask, 1] += broadband
        data[signal_mask, 3] += broadband * 0.65
        data[:, 0] = 0.0  # Selected cable channel is completely flat.

        result = detect_sustained_broadband_signal(
            data,
            timestamps,
            trigger_lsl=500.0,
            excluded_channel_index=0,
            search_end_lsl=501.30,
            expected_duration_sec=1.0,
            channel_names=["Cable", "Fz", "Cz", "FC2"],
            minimum_threshold=1.0,
        )

        self.assertEqual(result["reason"], "detected")
        self.assertEqual(result["detection_method"], "sustained_broadband_other_channels")
        self.assertEqual(result["source_channel_name"], "Fz")
        self.assertIn("FC2", result["contributing_channels"])
        self.assertGreaterEqual(result["onset_lsl"], 500.0)
        self.assertLess(result["onset_lsl"], 500.08)
        self.assertGreater(result["signal_duration_ms"], 800.0)

    def test_latency_filter_zero_disables_each_filter_edge(self):
        sample_rate = 500.0
        timestamps = np.arange(500) / sample_rate
        signal = np.sin(2.0 * np.pi * 10.0 * timestamps)
        unfiltered = filter_latency_signal(
            signal,
            timestamps,
            low_hz=0.0,
            high_hz=0.0,
        )
        high_pass_only = filter_latency_signal(
            signal,
            timestamps,
            low_hz=1.0,
            high_hz=0.0,
        )
        low_pass_only = filter_latency_signal(
            signal,
            timestamps,
            low_hz=0.0,
            high_hz=40.0,
        )
        np.testing.assert_allclose(unfiltered, signal)
        self.assertTrue(np.all(np.isfinite(high_pass_only)))
        self.assertTrue(np.all(np.isfinite(low_pass_only)))

    def test_latency_spectrogram_tracks_frequency_over_time(self):
        sample_rate = 500.0
        times = np.linspace(-0.2, 0.5, 351)
        signal = np.zeros_like(times)
        burst = (times >= 0.05) & (times < 0.15)
        signal[burst] = np.sin(2.0 * np.pi * 30.0 * times[burst])
        time_frequency = compute_latency_spectrogram(signal, times)
        frequency_index = int(
            np.argmin(np.abs(time_frequency["frequencies_hz"] - 30.0))
        )
        burst_time = (time_frequency["times_sec"] >= 0.05) & (
            time_frequency["times_sec"] <= 0.15
        )
        baseline_time = time_frequency["times_sec"] < 0.0
        self.assertGreater(
            float(np.max(time_frequency["power_db"][frequency_index, burst_time])),
            float(np.max(time_frequency["power_db"][frequency_index, baseline_time])),
        )

    def test_live_trace_scale_contracts_quickly_and_expands_immediately(self):
        large = np.linspace(-100.0, 100.0, 500)
        small = np.linspace(-2.0, 2.0, 500)
        initial = adaptive_axis_limits(large, None)
        contracted = initial
        for _ in range(4):
            contracted = adaptive_axis_limits(small, contracted)
        self.assertLess(contracted[1], initial[1] * 0.15)

        expanded = adaptive_axis_limits(np.linspace(-200.0, 200.0, 500), contracted)
        self.assertGreater(expanded[1], contracted[1] * 10.0)

    def test_lsl_buffer_duration_is_converted_for_strict_ctypes_binding(self):
        stream = mock.Mock()
        stream.name.return_value = "Portiloop Raw Data"
        info = mock.Mock()
        info.name.return_value = "Portiloop Raw Data"
        info.nominal_srate.return_value = 500.0
        info.channel_count.return_value = 8
        info.desc.side_effect = RuntimeError("No channel metadata")
        inlet = mock.Mock()
        inlet.info.return_value = info

        with mock.patch(
            "tmda_pav.recording.lsl.resolve_streams",
            return_value=[stream],
        ), mock.patch(
            "tmda_pav.recording.lsl.StreamInlet",
            return_value=inlet,
        ) as inlet_class:
            _inlet, sample_rate, channel_count, labels = connect_lsl(
                "Portiloop Raw Data",
                buffer_seconds=360.1,
            )

        self.assertEqual(inlet_class.call_args.kwargs["max_buflen"], 361)
        self.assertIsInstance(inlet_class.call_args.kwargs["max_buflen"], int)
        self.assertEqual(sample_rate, 500.0)
        self.assertEqual(channel_count, 8)
        self.assertEqual(labels[0], "ch0")

    def test_timestamp_rate_ignores_pause_between_resumed_segments(self):
        first = np.arange(100, dtype=float) / 500.0
        resumed = 30.0 + np.arange(100, dtype=float) / 500.0
        timestamps = np.concatenate([first, resumed])
        self.assertAlmostEqual(
            timestamp_derived_sample_rate(timestamps, 500.0),
            500.0,
            places=6,
        )

    def test_identifier_and_audio_gain_validation(self):
        self.assertEqual(clean_identifier(" P 01 "), "P_01")
        self.assertEqual(DEFAULT_AUDIO_VOLUME_PCT, 50.0)
        self.assertEqual(requested_audio_volume_pct(["--audio-volume-pct", "37"]), 37.0)
        self.assertEqual(audio_volume_factor(37.0), 0.37)
        with self.assertRaises(ValueError):
            requested_audio_volume_pct(["--audio-volume-pct", "0"])
        self.assertEqual(requested_audio_library(["--audio-library", "PTB"]), "ptb")
        with self.assertRaises(ValueError):
            requested_audio_library(["--audio-library", "unknown"])
        fake_preferences = SimpleNamespace(hardware={})
        configure_psychopy_audio(fake_preferences, "Headphones", "sounddevice")
        self.assertEqual(fake_preferences.hardware["audioLib"][0], "sounddevice")
        self.assertEqual(fake_preferences.hardware["audioDevice"], "Headphones")

    def test_windows_output_scan_matches_psychopy_wasapi_view(self):
        profiles = [{
            "DeviceName": "Headphones (Realtek Audio)",
            "NrOutputChannels": 2,
            "DefaultSampleRate": 48000,
        }]
        with mock.patch(
            "tmda_pav.audio.output.sys.platform",
            "win32",
        ), mock.patch(
            "psychtoolbox.audio.get_devices",
            return_value=profiles,
        ) as get_devices:
            devices, backend, errors = query_audio_output_devices()
        get_devices.assert_called_once_with(device_type=13)
        self.assertEqual(backend, "Psychtoolbox/WASAPI")
        self.assertEqual(devices[0]["name"], "Headphones (Realtek Audio)")
        self.assertEqual(devices[0]["library"], "ptb")
        self.assertEqual(errors, "")

    def test_task_catalog_points_to_existing_entrypoints(self):
        project_root = os.path.dirname(os.path.dirname(__file__))
        self.assertEqual(len({task.label for task in TASKS}), len(TASKS))
        for task in TASKS:
            self.assertTrue(os.path.isfile(os.path.join(project_root, task.script)))
        active_task = next(task for task in TASKS if task.key == "active")
        command = build_task_command(
            active_task,
            python_executable="python",
            script_dir=project_root,
            database_dir="/database",
            environment_id="Lab",
            subject_id="P01",
            session_id="S01",
            suffix="post",
            laptop_id="Laptop_A",
            microphone="USB mic",
            audio_device="Headphones",
            audio_library="ptb",
        )
        self.assertIn("--environment-id", command)
        self.assertIn("--microphone", command)
        self.assertIn("USB mic", command)
        self.assertIn("Laptop_A", command)
        self.assertIn("--suffix", command)
        self.assertIn("post", command)
        self.assertEqual(
            command[-7:],
            [
                "--audio-device", "Headphones", "--audio-library", "ptb",
                "--audio-volume-pct", "50", "--resume",
            ],
        )
        latency_task = next(task for task in TASKS if task.key == "audio_latency")
        latency_command = build_task_command(
            latency_task,
            python_executable="python",
            script_dir=project_root,
            database_dir="/database",
            environment_id="Lab",
            subject_id="P01",
            session_id="S01",
            laptop_id="Laptop_A",
            microphone="USB mic",
            audio_device="Headphones",
        )
        self.assertNotIn("--microphone", latency_command)
        rest_task = next(task for task in TASKS if task.key == "rest")
        rest_command = build_task_command(
            rest_task,
            python_executable="python",
            script_dir=project_root,
            database_dir="/database",
            environment_id="Lab",
            subject_id="P01",
            session_id="S01",
            laptop_id="Laptop_A",
            microphone="USB mic",
            audio_device="Headphones",
            parameter_file="/protocols/rest.json",
        )
        self.assertIn("/protocols/rest.json", rest_command)
        self.assertIn("--microphone", rest_command)

    def test_analysis_catalog_builds_scoped_derivative_commands(self):
        project_root = os.path.dirname(os.path.dirname(__file__))
        self.assertEqual(len({analysis.label for analysis in ANALYSES}), len(ANALYSES))
        for analysis in ANALYSES:
            self.assertTrue(os.path.isfile(os.path.join(project_root, analysis.script)))

        mmn = next(analysis for analysis in ANALYSES if analysis.key == "mmn")
        command = build_analysis_command(
            mmn,
            python_executable="python",
            script_dir=project_root,
            database_dir="/database",
            output_dir="/database/_derivatives",
            scope=ANALYSIS_SCOPE_SESSION,
            session_dir="/database/Lab/P01/S01",
        )
        self.assertIn("--all", command)
        self.assertEqual(command[-2:], ["--search-dir", "/database/Lab/P01/S01"])

        rest = next(analysis for analysis in ANALYSES if analysis.key == "rest")
        rest_command = build_analysis_command(
            rest,
            python_executable="python",
            script_dir=project_root,
            database_dir="/database",
            output_dir="/database/_derivatives",
            scope=ANALYSIS_SCOPE_DATABASE,
        )
        self.assertIn("--rest", rest_command)
        self.assertEqual(rest_command[-1], "--all")


class DatabaseTests(unittest.TestCase):
    def test_participant_ids_use_unique_laptop_letter_and_random_code(self):
        with tempfile.TemporaryDirectory() as shared_dir:
            self.assertEqual(assign_laptop_letter(shared_dir, "Laptop_A", "A"), "A")
            self.assertEqual(
                load_laptop_letter_assignments(shared_dir),
                {"Laptop_A": "A"},
            )
            with self.assertRaisesRegex(ValueError, "already assigned"):
                assign_laptop_letter(shared_dir, "Laptop_B", "A")
            self.assertNotIn(
                "A",
                available_laptop_letters(
                    load_laptop_letter_assignments(shared_dir),
                    "Laptop_B",
                ),
            )
            assign_laptop_letter(shared_dir, "Laptop_B", "B")
            with mock.patch(
                "tmda_pav.config.participant_ids.secrets.choice",
                side_effect=list("2222ABCD"),
            ):
                participant_id = generate_participant_id("A", {"A2222"})
        self.assertEqual(participant_id, "AABCD")

    def test_task_folder_name_includes_optional_suffix_iteration_and_date(self):
        self.assertEqual(
            build_task_run_name(
                "oddball_active",
                suffix="post",
                iteration=4,
                run_date="2026-12-25",
            ),
            "activemmn_post_004_2026-12-25",
        )
        self.assertEqual(
            build_task_run_name(
                "cmsit",
                iteration=7,
                run_date="2025-03-30",
            ),
            "cmsit_007_2025-03-30",
        )
        self.assertEqual(
            build_task_run_name(
                "sl_calibration",
                suffix="post",
                iteration=2,
                run_date="2026-12-25",
            ),
            "slcalibration_post_002_2026-12-25",
        )

    def test_interrupted_task_run_is_resumed_and_completed_run_is_immutable(self):
        with tempfile.TemporaryDirectory() as database_dir:
            args = SimpleNamespace(
                database_dir=database_dir,
                environment_id="Lab",
                subject_id="P01",
                session_id="S01",
                laptop_id="Laptop_A",
                suffix="post",
                resume=True,
            )
            first = prepare_task_session(
                args,
                task_key="pvt",
                prompt_for_ids=lambda identity: identity,
            )
            self.assertEqual(
                os.path.dirname(first.output_dir),
                session_directory(database_dir, "Lab", "P01", "S01"),
            )
            self.assertRegex(
                os.path.basename(first.output_dir),
                r"^pvt_post_001_\d{4}-\d{2}-\d{2}$",
            )
            configure_task_plan(
                first.output_dir,
                total_units=50,
                units_per_block=10,
                settings={"planned_waits_sec": [1.0] * 50},
            )
            update_task_progress(
                first.output_dir,
                completed_units=20,
                completed_blocks=2,
            )
            mark_task_interrupted(first.output_dir, reason="test")

            resumed = prepare_task_session(
                args,
                task_key="pvt",
                prompt_for_ids=lambda identity: identity,
            )
            self.assertTrue(resumed.resumed)
            self.assertEqual(resumed.output_dir, first.output_dir)
            state = load_task_state(resumed.output_dir)
            self.assertEqual(state["completed_units"], 20)
            self.assertEqual(state["completed_blocks"], 2)
            self.assertEqual(state["resume_count"], 1)

            mark_task_completed(resumed.output_dir)
            next_run = prepare_task_session(
                args,
                task_key="pvt",
                prompt_for_ids=lambda identity: identity,
            )
            self.assertFalse(next_run.resumed)
            self.assertNotEqual(next_run.output_dir, first.output_dir)
            self.assertRegex(
                os.path.basename(next_run.output_dir),
                r"^pvt_post_002_\d{4}-\d{2}-\d{2}$",
            )

    def test_environment_baseline_selection_matches_microphone(self):
        with tempfile.TemporaryDirectory() as environment_dir:
            for index, microphone in enumerate(("Built-in", "USB mic"), start=1):
                path = os.path.join(
                    environment_dir,
                    f"environment_baseline_20260914T00000{index}Z.json",
                )
                with open(path, "w", encoding="utf-8") as baseline_file:
                    json.dump({"microphone": microphone, "rms_dbfs": -40.0}, baseline_file)
                os.utime(path, (index, index))
            baseline = find_environment_baseline(environment_dir, "USB mic")
            self.assertEqual(baseline["microphone"], "USB mic")
            self.assertTrue(baseline["json_path"].endswith("000002Z.json"))

    def test_registry_tracks_planned_and_existing_ids_without_deleting_data(self):
        with tempfile.TemporaryDirectory() as database_dir:
            registry = IDRegistry(database_dir)
            registry.add("environment", "Lab")
            registry.add("subject", "P01", environment_id="Lab")
            registry.add("subject", "P02", environment_id="Field")
            registry.add("session", "S01", environment_id="Lab", subject_id="P01")
            self.assertEqual(registry.subjects("Lab"), ["P01", "P02"])
            self.assertFalse(registry.exists("environment", "Lab"))

            session_path = session_directory(database_dir, "Lab", "P01", "S01")
            os.makedirs(session_path)
            counts = registry.refresh_from_database()
            self.assertEqual(
                counts,
                {"environments": 1, "subjects": 1, "sessions": 1, "laptops": 0},
            )
            self.assertTrue(registry.exists("session", "S01", environment_id="Lab", subject_id="P01"))
            self.assertEqual(
                calibration_file(database_dir, "Lab", "P01"),
                os.path.join(database_dir, "Lab", "P01", "sl_calibration.json"),
            )
            registry.remove("session", "S01", environment_id="Lab", subject_id="P01")
            self.assertNotIn("S01", registry.sessions("Lab", "P01"))
            self.assertTrue(os.path.isdir(session_path))

    def test_shared_registry_merges_append_only_events_with_separate_data(self):
        with tempfile.TemporaryDirectory() as root:
            shared_dir = os.path.join(root, "Shared")
            data_dir = os.path.join(root, "Data")
            first = IDRegistry(shared_dir, data_dir)
            second = IDRegistry(shared_dir, data_dir)
            first.add("subject", "P01")
            second.add("subject", "P02")
            merged = IDRegistry(shared_dir, data_dir)
            self.assertEqual(merged.subjects(), ["P01", "P02"])
            merged.remove("subject", "P01")
            self.assertEqual(IDRegistry(shared_dir, data_dir).subjects(), ["P02"])

            os.makedirs(session_directory(data_dir, "Lab", "P03", "S01"))
            counts = merged.refresh_from_database()
            self.assertEqual(counts["environments"], 1)
            reloaded = IDRegistry(shared_dir, data_dir)
            self.assertIn("P03", reloaded.subjects())
            self.assertTrue(os.path.isdir(os.path.join(shared_dir, "id_events")))

    def test_shared_registry_reads_legacy_lists_from_data_root(self):
        with tempfile.TemporaryDirectory() as root:
            shared_dir = os.path.join(root, "Shared")
            data_dir = os.path.join(root, "Data")
            os.makedirs(data_dir)
            with open(
                os.path.join(data_dir, ".fatiguemmn_ids.json"),
                "w",
                encoding="utf-8",
            ) as registry_file:
                json.dump({"subjects": ["LegacyParticipant"]}, registry_file)
            registry = IDRegistry(shared_dir, data_dir)
            self.assertEqual(registry.subjects(), ["LegacyParticipant"])

    def test_laptop_latency_requires_matching_audio_configuration(self):
        with tempfile.TemporaryDirectory() as database_dir:
            registry = IDRegistry(database_dir)
            registry.add("laptop", "Laptop_A")
            path = laptop_latency_file(database_dir, "Laptop_A")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as calibration_file_handle:
                json.dump({
                    "mean_delay_ms": 23.5,
                    "successful_trials": 100,
                    "range_ms": 4.0,
                    "audio_device": "Headphones",
                    "audio_library": "ptb",
                    "audio_volume_pct": 50.0,
                }, calibration_file_handle)
            loaded = load_laptop_audio_latency(
                database_dir,
                "Laptop_A",
                audio_device="Headphones",
                audio_library="ptb",
                audio_volume_pct=50.0,
            )
            self.assertEqual(loaded["mean_delay_ms"], 23.5)
            self.assertTrue(registry.exists("laptop", "Laptop_A"))
            with self.assertRaises(ValueError):
                load_laptop_audio_latency(
                    database_dir,
                    "Laptop_A",
                    audio_device="Speakers",
                    audio_library="ptb",
                    audio_volume_pct=50.0,
                )
            with self.assertRaises(ValueError):
                load_laptop_audio_latency(
                    database_dir,
                    "Laptop_A",
                    audio_device="Headphones",
                    audio_library="sounddevice",
                    audio_volume_pct=50.0,
                )

    def test_missing_laptop_calibration_reports_failed_saved_run(self):
        with tempfile.TemporaryDirectory() as database_dir:
            run_dir = os.path.join(
                database_dir,
                "_laptops",
                "GAIA",
                "latency_runs",
                "audiolatency_001_2026-09-27",
            )
            os.makedirs(run_dir)
            with open(
                os.path.join(run_dir, "audio_latency_summary.json"),
                "w",
                encoding="utf-8",
            ) as summary_file:
                json.dump({"successful_trials": 0, "attempt_count": 9}, summary_file)
            summaries = laptop_latency_run_summaries(database_dir, "GAIA")
            self.assertEqual(len(summaries), 1)
            with self.assertRaisesRegex(FileNotFoundError, "0 electrical onsets.*9 attempts"):
                load_laptop_audio_latency(database_dir, "GAIA")

    def test_missing_laptop_calibration_detects_newer_resumed_trials(self):
        with tempfile.TemporaryDirectory() as database_dir:
            run_dir = os.path.join(
                database_dir, "_laptops", "GAIA", "latency_runs", "run_001"
            )
            os.makedirs(run_dir)
            with open(
                os.path.join(run_dir, "audio_latency_summary.json"),
                "w",
                encoding="utf-8",
            ) as summary_file:
                json.dump({"successful_trials": 0, "attempt_count": 9}, summary_file)
            with open(
                os.path.join(run_dir, "audio_latency_trials.csv"),
                "w",
                encoding="utf-8",
                newline="",
            ) as trials_file:
                writer = csv.DictWriter(trials_file, fieldnames=["delay_ms"])
                writer.writeheader()
                writer.writerows({"delay_ms": value} for value in range(20, 35))
            with open(
                os.path.join(run_dir, "task_state.json"),
                "w",
                encoding="utf-8",
            ) as state_file:
                json.dump({"status": "in_progress"}, state_file)
            with self.assertRaisesRegex(
                FileNotFoundError,
                "not finalized.*in_progress.*15 detected onsets",
            ):
                load_laptop_audio_latency(database_dir, "GAIA")

    def test_audio_latency_audit_round_trip_and_legacy_read(self):
        audit = build_audio_latency_audit(
            23.5,
            laptop_id="GAIA",
            calibration={
                "path": "/data/_laptops/GAIA/audio_latency.json",
                "successful_trials": 100,
                "range_ms": 4.0,
            },
        )
        description = embed_audio_latency_audit("Task: active MMN", audit)
        restored = extract_audio_latency_audit(description)
        self.assertEqual(restored["correction_ms"], 23.5)
        self.assertTrue(restored["event_timestamps_corrected"])
        legacy = extract_audio_latency_audit("audio latency correction: 12.250 ms")
        self.assertEqual(legacy["correction_ms"], 12.25)

    def test_audio_latency_audit_summary_distinguishes_status_and_stage(self):
        unknown = summarize_audio_latency_audit(None)
        self.assertEqual(unknown["status_label"], "Unknown (no audit)")
        self.assertEqual(unknown["correction_label"], "-")

        audit = build_audio_latency_audit(
            23.5,
            laptop_id="GAIA",
            calibration={"path": "/data/_laptops/GAIA/audio_latency.json"},
            application_stage="post_hoc",
        )
        corrected = summarize_audio_latency_audit(audit)
        self.assertEqual(corrected["status_label"], "Corrected (post hoc)")
        self.assertEqual(corrected["correction_label"], "23.500 ms")
        self.assertEqual(corrected["laptop_id"], "GAIA")

    def test_fif_audio_latency_inspection_reads_header_without_preloading(self):
        import mne

        with tempfile.TemporaryDirectory() as directory:
            fif_path = os.path.join(directory, "corrected_raw.fif")
            info = mne.create_info(["Fz"], 250.0, ["eeg"])
            info["description"] = embed_audio_latency_audit(
                "Task: test",
                build_audio_latency_audit(
                    18.25,
                    laptop_id="GAIA",
                    calibration={"path": "/calibration/audio_latency.json"},
                ),
            )
            raw = mne.io.RawArray(np.zeros((1, 100)), info, verbose=False)
            raw.save(fif_path, overwrite=False, verbose=False)

            status = inspect_fif_audio_latency(fif_path)
            self.assertEqual(status["status_label"], "Corrected (recording)")
            self.assertEqual(status["correction_label"], "18.250 ms")

    def test_registry_migrates_scoped_lists_and_orders_existing_ids_first(self):
        with tempfile.TemporaryDirectory() as database_dir:
            registry_path = os.path.join(database_dir, ".fatiguemmn_ids.json")
            with open(registry_path, "w", encoding="utf-8") as registry_file:
                json.dump({
                    "environments": ["Lab"],
                    "subjects": {"Lab": ["P02"], "Field": ["P01"]},
                    "sessions": {"Lab/P02": ["S02"], "Field/P01": ["S01"]},
                }, registry_file)
            registry = IDRegistry(database_dir)
            self.assertEqual(registry.subjects(), ["P01", "P02"])
            self.assertEqual(registry.sessions(), ["S01", "S02"])
            ordered = order_ids_for_display(
                ["P03", "P01", "P02"], lambda value: value in {"P02", "P03"}
            )
            self.assertEqual(ordered, ["P02", "P03", "P01"])

    def test_environment_baseline_saves_wav_and_dbfs_metrics(self):
        fake_sounddevice = mock.Mock()
        fake_sounddevice.query_devices.return_value = {
            "default_samplerate": 1000.0,
            "max_input_channels": 1,
        }
        fake_sounddevice.rec.return_value = np.full((1000, 1), 0.1, dtype=np.float32)
        with tempfile.TemporaryDirectory() as environment_dir:
            with mock.patch.dict(sys.modules, {"sounddevice": fake_sounddevice}):
                result = record_environment_baseline(
                    environment_dir,
                    duration_sec=1.0,
                    microphone_name="Test microphone",
                )
            self.assertTrue(os.path.isfile(result["wav_path"]))
            self.assertTrue(os.path.isfile(result["json_path"]))
            self.assertAlmostEqual(result["rms_dbfs"], -20.0, places=4)
            with open(result["json_path"], encoding="utf-8") as metrics_file:
                saved = json.load(metrics_file)
            self.assertEqual(saved["level_reference"], "dBFS")


class TaskDerivativeTests(unittest.TestCase):
    def test_mmn_p3_peaks_respect_windows_and_measure_peak_to_peak(self):
        times = np.arange(-200, 601, dtype=float) / 1000.0
        waveform = np.zeros_like(times)
        waveform[np.argmin(np.abs(times - 0.120))] = -20e-6
        waveform[np.argmin(np.abs(times - 0.200))] = -4e-6
        waveform[np.argmin(np.abs(times - 0.300))] = 6e-6
        waveform[np.argmin(np.abs(times - 0.450))] = 30e-6
        measured = mmn_p3_metrics(waveform, times)
        self.assertAlmostEqual(measured["MMN_peak_uV"], -4.0)
        self.assertAlmostEqual(measured["MMN_peak_latency_ms"], 200.0)
        self.assertAlmostEqual(measured["P3_peak_uV"], 6.0)
        self.assertAlmostEqual(measured["P3_peak_latency_ms"], 300.0)
        self.assertAlmostEqual(measured["MMN_P3_peak_to_peak_uV"], 10.0)

    def test_mmn_p3_missing_window_does_not_produce_peak_to_peak(self):
        measured = mmn_p3_metrics(np.zeros(10), np.arange(10) / 1000.0)
        self.assertTrue(np.isnan(measured["MMN_peak_uV"]))
        self.assertTrue(np.isnan(measured["P3_peak_uV"]))
        self.assertTrue(np.isnan(measured["MMN_P3_peak_to_peak_uV"]))

    def test_analysis_table_columns_keep_sessions_and_suffixes_distinct(self):
        import mne_analysis

        results = [
            {
                "environment": "Lab",
                "subject": subject,
                "session": session,
                "suffix": suffix,
                "run_dir": "run_01",
                "summary_metrics": {"Fz__MMN_P3_peak_to_peak_uV": value},
            }
            for subject, session, suffix, value in (
                ("P01", "S1", "pre", 7.0),
                ("P01", "S1", "post", 9.0),
                ("P01", "S2", "post", 8.0),
                ("P02", "S1", "post", 6.0),
            )
        ]
        table = mne_analysis.results_to_subject_wide_table(results)
        self.assertEqual(len(table), 2)
        pre = "session_S1__suffix_pre__run_01__Fz__MMN_P3_peak_to_peak_uV"
        post = "session_S1__suffix_post__run_01__Fz__MMN_P3_peak_to_peak_uV"
        other_session = "session_S2__suffix_post__run_01__Fz__MMN_P3_peak_to_peak_uV"
        self.assertEqual(table.loc[0, pre], 7.0)
        self.assertEqual(table.loc[0, post], 9.0)
        self.assertEqual(table.loc[0, other_session], 8.0)
        self.assertEqual(table.loc[1, post], 6.0)

        original = pd.DataFrame({"subject": ["P01"], "P3_peak_uV": [6.0]})
        contextual = contextualize_metric_columns(
            original, {"session": "S1", "suffix": "", "subject": "P01"}
        )
        self.assertEqual(
            list(contextual.columns),
            ["subject", "session_S1__suffix_none__P3_peak_uV"],
        )
        self.assertEqual(list(original.columns), ["subject", "P3_peak_uV"])

    def test_mne_analysis_imports_legacy_sampling_rate_helper(self):
        import mne_analysis

        self.assertIs(mne_analysis.timestamp_derived_sfreq, timestamp_derived_sfreq)

    def test_mne_analysis_metadata_includes_audio_latency_status(self):
        import mne
        import mne_analysis

        with tempfile.TemporaryDirectory() as directory:
            fif_path = os.path.join(directory, "P01_S01_run01_raw.fif")
            info = mne.create_info(["Fz"], 250.0, ["eeg"])
            info["description"] = embed_audio_latency_audit(
                "Task: test",
                build_audio_latency_audit(
                    21.75,
                    laptop_id="GAIA",
                    calibration={"path": "/calibration/audio_latency.json"},
                ),
            )
            mne.io.RawArray(
                np.zeros((1, 100)), info, verbose=False
            ).save(fif_path, overwrite=False, verbose=False)

            with mock.patch.object(mne_analysis, "PROTOCOL_DIR", directory):
                metadata = mne_analysis.parse_protocol_metadata(fif_path)
            self.assertEqual(
                metadata["audio_event_timing_status"], "Corrected (recording)"
            )
            self.assertEqual(metadata["audio_latency_correction_ms"], 21.75)
            self.assertEqual(metadata["audio_latency_laptop_id"], "GAIA")

    def test_mne_analysis_selector_rows_filter_and_sort(self):
        import mne_analysis

        rows = [
            {
                "path": "/data/Lab/P02/S1/run_10/b_raw.fif",
                "environment": "Lab",
                "subject": "P02",
                "session": "S1",
                "run": "run_10",
                "mode": "MMN",
                "event_timing": "Corrected (recording)",
                "delay": "23.500 ms",
                "delay_ms": 23.5,
                "laptop": "GAIA",
                "recording": "b_raw.fif",
            },
            {
                "path": "/data/Field/P01/S2/run_2/a_rest_raw.fif",
                "environment": "Field",
                "subject": "P01",
                "session": "S2",
                "run": "run_2",
                "mode": "rest",
                "event_timing": "Unknown (no audit)",
                "delay": "-",
                "delay_ms": None,
                "laptop": "-",
                "recording": "a_rest_raw.fif",
            },
            {
                "path": "/data/Lab/P01/S1/run_2/c_raw.fif",
                "environment": "Lab",
                "subject": "P01",
                "session": "S1",
                "run": "run_2",
                "mode": "MMN",
                "event_timing": "Corrected (post hoc)",
                "delay": "18.000 ms",
                "delay_ms": 18.0,
                "laptop": "ORION",
                "recording": "c_raw.fif",
            },
        ]

        filtered = mne_analysis.filter_sort_analysis_rows(
            rows,
            query="lab p01",
            mode="MMN",
            sort_column="run",
        )
        self.assertEqual([row["recording"] for row in filtered], ["c_raw.fif"])
        corrected = mne_analysis.filter_sort_analysis_rows(
            rows,
            event_timing="Corrected (recording)",
        )
        self.assertEqual([row["recording"] for row in corrected], ["b_raw.fif"])
        by_delay = mne_analysis.filter_sort_analysis_rows(
            rows,
            sort_column="delay",
        )
        self.assertEqual(
            [row["recording"] for row in by_delay],
            ["c_raw.fif", "b_raw.fif", "a_rest_raw.fif"],
        )

    def test_task_named_timestamp_backup_is_used_for_sampling_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            fif_path = os.path.join(directory, "P01_S01_pvt_001_raw.fif")
            backup_path = os.path.join(directory, "P01_S01_pvt_001_eeg_raw.npz")
            np.savez_compressed(backup_path, timestamps=np.arange(501) / 500.0)
            self.assertAlmostEqual(timestamp_derived_sfreq(fif_path), 500.0)

class ContinuousRecorderExportTests(unittest.TestCase):
    def test_committed_eeg_and_events_are_restored_for_resume(self):
        with tempfile.TemporaryDirectory() as output_dir:
            live_path = os.path.join(output_dir, "pvt_eeg_live.sqlite3")
            data = np.arange(12, dtype=np.float64).reshape(6, 2)
            timestamps = np.linspace(10.0, 10.05, 6, dtype=np.float64)
            with sqlite3.connect(live_path) as connection:
                connection.execute(
                    "CREATE TABLE eeg_chunks (chunk_id INTEGER PRIMARY KEY, "
                    "n_samples INTEGER, n_channels INTEGER, first_timestamp REAL, "
                    "last_timestamp REAL, data_float64 BLOB, timestamps_float64 BLOB)"
                )
                connection.execute(
                    "CREATE TABLE events (event_id INTEGER PRIMARY KEY, label TEXT, "
                    "timestamp_lsl REAL, details_json TEXT)"
                )
                connection.execute(
                    "INSERT INTO eeg_chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (1, 6, 2, 10.0, 10.05, data.tobytes(), timestamps.tobytes()),
                )
                connection.execute(
                    "INSERT INTO events VALUES (?, ?, ?, ?)",
                    (1, "BLOCK_END", 10.05, '{"block_index": 1}'),
                )

            recorder = ContinuousLSLRecorder.__new__(ContinuousLSLRecorder)
            recorder.live_path = live_path
            recorder.channel_count = 2
            recorder._data_chunks = []
            recorder._timestamp_chunks = []
            recorder._events = []
            recorder._load_existing_recording()
            np.testing.assert_array_equal(recorder._data_chunks[0], data)
            np.testing.assert_array_equal(recorder._timestamp_chunks[0], timestamps)
            self.assertEqual(recorder._events[0]["label"], "BLOCK_END")
            self.assertEqual(recorder._events[0]["details"]["block_index"], 1)

    def test_sound_windows_are_merged_into_relative_level_spans(self):
        samples = np.concatenate([
            np.full(20, 0.01),
            np.full(10, 0.02),
            np.full(10, 0.20),
        ])
        windows, spans = analyze_relative_sound_levels(
            samples,
            sample_rate=10.0,
            start_lsl=100.0,
            baseline_dbfs=-40.0,
        )
        self.assertEqual(len(windows), 4)
        self.assertEqual(
            [span["label"] for span in spans],
            [
                "SOUND_AT_OR_BELOW_BASELINE",
                "SOUND_ABOVE_BASELINE_00_10_DB",
                "SOUND_ABOVE_BASELINE_20_30_DB",
            ],
        )
        self.assertEqual(spans[0]["duration_sec"], 2.0)

    def test_sound_wav_is_trimmed_to_eeg_timestamps(self):
        baseline = {
            "microphone": "Test mic",
            "rms_dbfs": -40.0,
            "json_path": "/baseline.json",
        }
        recorder = SynchronizedSoundRecorder(
            microphone_name="Test mic",
            baseline=baseline,
        )
        recorder.sample_rate = 10.0
        recorder._chunks = [np.full(50, 0.02, dtype=np.float32)]
        recorder._chunk_start_times = [99.0]
        with tempfile.TemporaryDirectory() as output_dir:
            result = recorder.save_for_eeg(
                output_dir,
                "test",
                eeg_start_lsl=100.0,
                eeg_end_lsl=103.0,
            )
            self.assertEqual(result["sample_count"], 30)
            self.assertEqual(result["audio_start_lsl"], 100.0)
            self.assertEqual(result["audio_end_lsl"], 103.0)
            self.assertTrue(os.path.isfile(result["wav_path"]))
            self.assertTrue(os.path.isfile(result["figure_path"]))
            self.assertGreater(os.path.getsize(result["figure_path"]), 1000)
            with open(result["json_path"], encoding="utf-8") as sidecar_file:
                saved = json.load(sidecar_file)
            self.assertEqual(saved["figure_path"], result["figure_path"])
            self.assertIsNone(saved["figure_error"])

    def test_events_are_embedded_in_fif_annotations_and_stim_channel(self):
        recorder = ContinuousLSLRecorder.__new__(ContinuousLSLRecorder)
        recorder.task_name = "test"
        recorder.channel_names = ["Fz", "Cz"]
        recorder.channel_types = ["eeg", "eeg"]
        recorder.channel_count = 2
        recorder.nominal_rate = 100.0
        recorder.correction_factor = 1.0
        recorder.sound_recorder = None
        recorder.metadata = {
            "laptop_id": "GAIA",
            "audio_latency_audit": build_audio_latency_audit(
                23.5,
                laptop_id="GAIA",
                calibration={
                    "path": "/data/_laptops/GAIA/audio_latency.json",
                    "successful_trials": 100,
                },
            ),
        }
        recorder._data_lock = threading.Lock()
        recorder._events_lock = threading.Lock()
        recorder._data_chunks = [np.zeros((101, 2), dtype=float)]
        recorder._timestamp_chunks = [np.linspace(10.0, 11.0, 101)]
        recorder._events = [
            {"label": "TARGET", "timestamp_lsl": 10.2, "details": {}},
            {"label": "PRESS", "timestamp_lsl": 10.5, "details": {}},
            {
                "label": "SOUND_ABOVE_BASELINE_10_20_DB",
                "timestamp_lsl": 10.6,
                "duration_sec": 0.3,
                "details": {},
            },
        ]

        with tempfile.TemporaryDirectory() as output_dir:
            recorder.output_dir = output_dir
            recorder.live_path = os.path.join(output_dir, "test_live.sqlite3")
            paths = recorder.save(
                "test_run01",
                event_codes={"TARGET": 1, "PRESS": 2},
            )
            import mne

            raw = mne.io.read_raw_fif(paths["fif_path"], preload=True, verbose=False)
            latency_audit = extract_audio_latency_audit(raw.info["description"])
            self.assertEqual(latency_audit["correction_ms"], 23.5)
            self.assertEqual(latency_audit["laptop_id"], "GAIA")
            self.assertEqual(
                set(raw.annotations.description),
                {"TARGET", "PRESS", "SOUND_ABOVE_BASELINE_10_20_DB"},
            )
            sound_annotation = next(
                annotation
                for annotation in raw.annotations
                if annotation["description"] == "SOUND_ABOVE_BASELINE_10_20_DB"
            )
            self.assertAlmostEqual(sound_annotation["duration"], 0.3, places=2)
            events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
            self.assertEqual(list(events[:, 2]), [1, 2])

    def test_legacy_fif_latency_correction_shifts_audio_only_and_records_delta(self):
        import mne

        info = mne.create_info(["Fz", "STI 014"], 1000.0, ["eeg", "stim"])
        data = np.zeros((2, 1000), dtype=float)
        data[1, 100] = 1.0
        data[1, 300] = 2.0
        raw = mne.io.RawArray(data, info, verbose=False)
        raw.set_annotations(mne.Annotations(
            onset=[0.1, 0.3],
            duration=[0.0, 0.0],
            description=["STANDARD", "HIT"],
        ))
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "legacy_raw.fif")
            raw.save(source, verbose=False)
            result = apply_audio_latency_to_fif(
                source,
                target_correction_ms=20.0,
                calibration={
                    "laptop_id": "GAIA",
                    "path": "/data/_laptops/GAIA/audio_latency.json",
                    "mean_delay_ms": 20.0,
                    "successful_trials": 100,
                },
                auditory_labels=["STANDARD"],
                assume_uncorrected=True,
            )
            corrected = mne.io.read_raw_fif(
                result["fif_path"], preload=True, verbose=False
            )
            annotation_onsets = dict(zip(
                corrected.annotations.description,
                corrected.annotations.onset,
            ))
            self.assertAlmostEqual(annotation_onsets["STANDARD"], 0.12, places=6)
            self.assertAlmostEqual(annotation_onsets["HIT"], 0.3, places=6)
            events = mne.find_events(corrected, stim_channel="STI 014", verbose=False)
            self.assertEqual(list(events[:, 0]), [120, 300])
            audit = extract_audio_latency_audit(corrected.info["description"])
            self.assertEqual(audit["previous_correction_ms"], 0.0)
            self.assertEqual(audit["correction_delta_ms"], 20.0)

    def test_latency_correction_supports_numpy_variable_width_annotation_strings(self):
        import mne

        string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
        if string_dtype is None:
            self.skipTest("NumPy StringDType is unavailable in this version")

        info = mne.create_info(["Fz", "STI 014"], 1000.0, ["eeg", "stim"])
        data = np.zeros((2, 1000), dtype=float)
        data[1, 100] = 1.0
        data[1, 300] = 2.0
        raw = mne.io.RawArray(data, info, verbose=False)
        raw.set_annotations(mne.Annotations(
            onset=[0.1, 0.3],
            duration=[0.0, 0.05],
            description=["STANDARD", "HIT"],
        ))
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "legacy_raw.fif")
            raw.save(source, verbose=False)
            raw.annotations.description = np.asarray(
                ["STANDARD", "HIT"], dtype=string_dtype()
            )
            with mock.patch.object(mne.io, "read_raw_fif", return_value=raw):
                result = apply_audio_latency_to_fif(
                    source,
                    target_correction_ms=20.0,
                    calibration={"laptop_id": "GAIA", "mean_delay_ms": 20.0},
                    assume_uncorrected=True,
                )

            corrected = mne.io.read_raw_fif(
                result["fif_path"], preload=True, verbose=False
            )
            self.assertEqual(list(corrected.annotations.description), ["STANDARD", "HIT"])
            np.testing.assert_allclose(corrected.annotations.onset, [0.12, 0.3])
            np.testing.assert_allclose(
                corrected.annotations.duration, [0.0, 0.05], atol=1e-6
            )
            events = mne.find_events(corrected, stim_channel="STI 014", verbose=False)
            self.assertEqual(list(events[:, 0]), [120, 300])
            with open(result["sidecar_path"], encoding="utf-8") as sidecar:
                audit = json.load(sidecar)
            self.assertEqual(audit["corrected_annotation_labels"], ["STANDARD"])
            self.assertEqual(audit["correction_ms"], 20.0)
            original = mne.io.read_raw_fif(source, preload=False, verbose=False)
            np.testing.assert_allclose(original.annotations.onset, [0.1, 0.3])


if __name__ == "__main__":
    unittest.main()
