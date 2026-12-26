"""Inexact phases spread over neighbouring readings.

The exact output distribution of the circuit follows the Fejer kernel of the textbook analysis.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator
from sansqrit.quantum.textbook import phase_estimation

phase, m = 0.3, 4
U = np.diag([1, np.exp(2j * np.pi * phase)])
result = phase_estimation(U, [0, 1], n_counting=m, shots=200, seed=34)
probabilities = StatevectorSimulator().probabilities(result.circuit)
read = probabilities.reshape(2, 2**m).sum(axis=0)

delta = phase - np.arange(2**m) / 2**m
kernel = (np.sin(np.pi * delta * 2**m) / (2**m * np.sin(np.pi * delta))) ** 2

assert np.allclose(read, kernel)
assert result.answer == 5 / 16  # nearest grid point
assert read.max() > 4 / np.pi**2
print("best reading %.4f with probability %.3f" % (result.answer, read.max()))
