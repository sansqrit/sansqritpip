"""Teleport a random qubit state with feed-forward corrections.

Bob undoes the preparation after correcting; every shot must then read 0.
"""
import numpy as np

from sansqrit.quantum.textbook import teleport_state

rng = np.random.default_rng(53)
state = rng.normal(size=2) + 1j * rng.normal(size=2)
result = teleport_state(state, shots=500, seed=53)

assert result.answer == 1.0
assert len(result.counts) == 4  # all four measurement outcomes of Alice occur
print("fidelity", result.answer, "over", sum(result.counts.values()), "shots")
