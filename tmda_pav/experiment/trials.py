# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Construct balanced oddball trial sequences."""

from __future__ import annotations

import numpy as np


def build_trial_sequence(
    n_trials_target: int,
    run_probabilities: dict[int, float],
    deviant_types: list[str],
    deviant_balance_block_size: int,
    rng: np.random.Generator,
) -> list[str]:
    """Build standards and balanced deviants with no adjacent deviants."""
    type_count = len(deviant_types)
    if type_count == 0:
        raise ValueError("At least one deviant type is required.")
    if deviant_balance_block_size % type_count:
        raise ValueError("Deviant balance block size must divide evenly by type count.")
    run_options = list(run_probabilities)
    run_weights = list(run_probabilities.values())

    def make_deviant_block() -> list[str]:
        block = []
        for deviant_type in deviant_types:
            block.extend([deviant_type] * (deviant_balance_block_size // type_count))
        rng.shuffle(block)
        return block

    sequence: list[str] = []
    pool: list[str] = []
    while len(sequence) < n_trials_target:
        if not pool:
            pool = make_deviant_block()
            if sequence and sequence[-1] == pool[0]:
                for index in range(1, len(pool)):
                    if pool[index] != pool[0]:
                        pool[0], pool[index] = pool[index], pool[0]
                        break
        run_length = int(rng.choice(run_options, p=run_weights))
        sequence.extend(["standard"] * run_length)
        sequence.append(pool.pop(0))
    return sequence[:n_trials_target]


def build_blocked_trial_sequence(
    n_trials_target: int,
    trials_per_block: int,
    habituation_standards: int,
    run_probabilities: dict[int, float],
    deviant_types: list[str],
    deviant_balance_block_size: int,
    rng: np.random.Generator,
) -> tuple[list[str], list[bool]]:
    """Build timed blocks, each beginning with excluded habituation standards."""
    sequence: list[str] = []
    habituation_flags: list[bool] = []
    while len(sequence) < n_trials_target:
        block_length = min(trials_per_block, n_trials_target - len(sequence))
        habituation_count = min(habituation_standards, block_length)
        oddball_count = block_length - habituation_count
        sequence.extend(["standard"] * habituation_count)
        habituation_flags.extend([True] * habituation_count)
        if oddball_count:
            oddball_sequence = build_trial_sequence(
                oddball_count,
                run_probabilities,
                deviant_types,
                deviant_balance_block_size,
                rng,
            )
            sequence.extend(oddball_sequence)
            habituation_flags.extend([False] * len(oddball_sequence))
    return sequence, habituation_flags
