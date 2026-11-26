# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Audio-device selection and stimulus generation."""

from .stimuli import load_normalized_wav, make_noise_burst
from .generation import SoundSpec, generate_sound

__all__ = ["SoundSpec", "generate_sound", "load_normalized_wav", "make_noise_burst"]

