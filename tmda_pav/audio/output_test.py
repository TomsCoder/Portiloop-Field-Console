# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Short output check in an isolated process; never fall back to another device."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .generation import SoundSpec, generate_sound
from .output import audio_volume_factor


def make_output_test_waveform(sample_rate, channels, volume_pct):
    """A gentle 440 Hz tone on both available headphone channels, not SL calibrated."""
    mono = generate_sound(SoundSpec(duration_sec=.6, frequency_hz=440, target_rms=.04,
                                    onset_ramp_ms=20, offset_ramp_ms=20),
                          sample_rate=sample_rate, amplitude=audio_volume_factor(volume_pct))
    return np.repeat(mono[:, None], channels, axis=1).astype(np.float32)


def play_output_test(device_name, library, *, volume_pct=50.):
    if not str(device_name).strip():
        raise ValueError("Select an audio output first.")
    if library == "ptb":
        from psychtoolbox import audio
        options = {"device_type": 13} if sys.platform == "win32" else {}
        matches = [device for device in audio.get_devices(**options)
                   if str(device.get("DeviceName", "")).strip() == device_name
                   and device.get("NrOutputChannels", 0) > 0]
        if len(matches) != 1:
            raise ValueError("Selected output is missing or ambiguous in Psychtoolbox. Refresh outputs and select again.")
        device = matches[0]
        rate = int(device.get("DefaultSampleRate") or 48000)
        channels = min(2, int(device["NrOutputChannels"]))
        wave = make_output_test_waveform(rate, channels, volume_pct)
        stream = audio.Stream(device_id=int(device["DeviceIndex"]), mode=1, freq=rate,
                              channels=channels, latency_class=1)
        try:
            stream.fill_buffer(wave)
            stream.start(repetitions=1, wait_for_start=1)
            stream.stop(wait_for_end_playback=1, block_until_stopped=1)
        finally:
            stream.close()
    elif library == "sounddevice":
        import sounddevice as sd
        matches = [(index, device) for index, device in enumerate(sd.query_devices())
                   if str(device.get("name", "")).strip() == device_name
                   and device.get("max_output_channels", 0) > 0]
        if len(matches) != 1:
            raise ValueError("Selected output is missing or ambiguous in sounddevice. Refresh outputs and select again.")
        index, device = matches[0]
        rate = int(device.get("default_samplerate") or 48000)
        channels = min(2, int(device["max_output_channels"]))
        wave = make_output_test_waveform(rate, channels, volume_pct)
        # Own only this stream; sd.stop()/sd.play() could affect another caller.
        with sd.OutputStream(device=index, samplerate=rate, channels=channels, dtype="float32") as stream:
            stream.write(wave)
    else:
        raise ValueError("Output test requires the selected ptb or sounddevice backend.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-device", required=True)
    parser.add_argument("--audio-library", required=True, choices=("ptb", "sounddevice"))
    parser.add_argument("--audio-volume-pct", type=float, default=50.)
    args = parser.parse_args(argv)
    try:
        play_output_test(args.audio_device, args.audio_library, volume_pct=args.audio_volume_pct)
    except Exception as exc:
        print(f"Audio output test failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
