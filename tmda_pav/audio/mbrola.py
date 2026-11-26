# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Recorded-diphone CV synthesis with MBROLA (Dutoit et al., 1996).

MBROLA supplies transitions from a voice database. This adapter writes its
documented phoneme/duration/F0 controls, removes explicit guard silences, and
resamples without changing pitch. It does not invent formant trajectories.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


MBROLA_METHOD = "MBROLA recorded-diphone synthesis; CV adapter v1"
MBROLA_REFERENCES = [
    "Dutoit et al. (1996), ICSLP, 1393-1396. doi:10.21437/ICSLP.1996-356",
    "https://github.com/numediart/MBROLA",
    "https://github.com/numediart/MBROLA-voices",
]
CONSONANTS = ("b", "d", "g", "p", "t", "k", "s", "f")
VOWELS = ("a", "e", "i", "o", "u")
GUARD_MS = 50.


def installation_directory() -> Path:
    """Keep native binaries/voices local to this computer, outside datasets."""
    override = os.environ.get("TMDA_PAV_MBROLA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "tmda-pav" / "mbrola"


def resolve_resources(executable: str = "", voice_path: str = "") -> tuple[Path, Path]:
    root = installation_directory()
    requested = executable or os.environ.get("TMDA_PAV_MBROLA_EXECUTABLE", "")
    if requested:
        engine = Path(shutil.which(requested) or requested).expanduser()
    else:
        local = root / "bin" / ("mbrola.exe" if os.name == "nt" else "mbrola")
        engine = local if local.is_file() else Path(shutil.which("mbrola") or local)
    voice = voice_path or os.environ.get("TMDA_PAV_MBROLA_VOICE", "")
    if voice:
        database = Path(voice).expanduser()
    else:
        candidates = [root / "voices" / "fr1", Path("/usr/share/mbrola/fr1/fr1"), Path("/usr/share/mbrola/fr1")]
        database = next((path for path in candidates if path.is_file()), candidates[0])
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise FileNotFoundError("MBROLA executable not found. Install MBROLA with the FR1 voice, "
                                "or select an installed executable.")
    if not database.is_file():
        raise FileNotFoundError("MBROLA voice database not found. Install FR1 or select its database file (not its folder).")
    return engine.resolve(), database.resolve()


def phoneme_controls(*, consonant: str, vowel: str, fundamental_hz: float,
                     duration_sec: float, consonant_duration_ms: float) -> str:
    """Return a .pho score with native, independent duration and F0 targets.

    Consonant duration is the phoneme's allocated duration, not voice-onset time.
    The bundled FR1 voice uses these SAMPA labels. Custom voices must use a
    compatible inventory; missing diphones remain fatal MBROLA errors.
    """
    if consonant not in ("", *CONSONANTS) or vowel not in VOWELS:
        raise ValueError("MBROLA supports vowels a/e/i/o/u and consonants b/d/g/p/t/k/s/f or none.")
    numbers = (fundamental_hz, duration_sec, consonant_duration_ms)
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError("MBROLA pitch and durations must be finite.")
    if not 40 <= fundamental_hz <= 500 or not .05 <= duration_sec <= 30:
        raise ValueError("MBROLA CVs require F0 40-500 Hz and duration 50 ms to 30 s.")
    duration_ms = duration_sec * 1000
    consonant_ms = consonant_duration_ms if consonant else 0.
    if consonant and not 0 < consonant_ms < duration_ms:
        raise ValueError("Consonant duration must be positive and shorter than the full syllable.")
    lines = [f"_ {GUARD_MS:g} 0 {fundamental_hz:.9g} 100 {fundamental_hz:.9g}"]
    for phoneme, length in ((consonant, consonant_ms), (vowel, duration_ms - consonant_ms)):
        if phoneme:
            lines.append(f"{phoneme} {length:.9g} 0 {fundamental_hz:.9g} 100 {fundamental_hz:.9g}")
    lines.append(f"_ {GUARD_MS:g} 0 {fundamental_hz:.9g} 100 {fundamental_hz:.9g}")
    return "\n".join(lines) + "\n"


def synthesize_syllable(*, consonant: str, vowel: str, fundamental_hz: float,
                        duration_sec: float, sample_rate: float,
                        consonant_duration_ms: float = 20., executable: str = "", voice_path: str = "") -> np.ndarray:
    controls = phoneme_controls(consonant=consonant, vowel=vowel, fundamental_hz=fundamental_hz,
                                duration_sec=duration_sec, consonant_duration_ms=consonant_duration_ms)
    engine, database = resolve_resources(executable, voice_path)
    with tempfile.TemporaryDirectory(prefix="tmda-mbrola-") as folder:
        output = Path(folder) / "token.wav"
        try:
            result = subprocess.run([str(engine), str(database), "-", str(output)], input=controls,
                                    text=True, capture_output=True, timeout=30, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("MBROLA synthesis timed out after 30 seconds.") from exc
        if result.returncode or not output.is_file():
            detail = (result.stderr or result.stdout).strip()[-2000:]
            raise RuntimeError(f"MBROLA failed ({result.returncode}): {detail}")
        native_rate, samples = wavfile.read(output)
    if samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("Expected a mono, 16-bit PCM WAV from MBROLA.")
    start = round(GUARD_MS / 1000 * native_rate)
    count = round(duration_sec * native_rate)
    if len(samples) < start + count:
        raise ValueError("MBROLA output is shorter than the requested phoneme score.")
    # Trim only the known guards; amplitude-based trimming could remove a stop.
    samples = samples[start:start + count].astype(float) / 32768.
    ratio = Fraction(float(sample_rate) / native_rate).limit_denominator(10000)
    values = resample_poly(samples, ratio.numerator, ratio.denominator)
    count = round(duration_sec * sample_rate)
    values = np.pad(values, (0, max(0, count - len(values))))[:count]
    return values - np.mean(values)


@lru_cache(maxsize=32)
def _file_hash(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(executable: str = "", voice_path: str = "") -> dict:
    engine, database = resolve_resources(executable, voice_path)
    result = {"method": MBROLA_METHOD, "references": MBROLA_REFERENCES,
              "voice": database.name, "engine_path": str(engine), "voice_path": str(database)}
    for key, path in (("engine_sha256", engine), ("voice_sha256", database)):
        stat = path.stat()
        result[key] = _file_hash(str(path), stat.st_size, stat.st_mtime_ns)
    return result
