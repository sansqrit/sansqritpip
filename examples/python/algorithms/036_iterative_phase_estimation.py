"""Iterative phase estimation with a single ancilla.

Six bits of a phase are read one by one, each corrected by the bits already known.
"""
import numpy as np

from sansqrit.quantum.textbook import iterative_phase_estimation

phase = 0b101101 / 64
U = np.diag([np.exp(2j * np.pi * phase), 1])
result = iterative_phase_estimation(U, [1, 0], n_bits=6, shots=32, seed=36)

assert result.answer == phase
assert len(result.counts) == 6
print("bits read:", result.counts, "-> phase", result.answer)
