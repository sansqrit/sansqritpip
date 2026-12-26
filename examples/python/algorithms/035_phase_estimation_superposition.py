"""A superposition of eigenstates samples several phases.

Each phase appears with the squared overlap of the input with its eigenvector.
"""
import numpy as np

from sansqrit.quantum.textbook import phase_estimation

U = np.diag([1, np.exp(2j * np.pi * 0.25)])
state = [np.sqrt(0.8), np.sqrt(0.2)]
result = phase_estimation(U, state, n_counting=2, shots=5000, seed=35)

assert set(result.counts) == {"00", "01"}
assert abs(result.counts["00"] / 5000 - 0.8) < 0.03
print("phase weights:", {k: v / 5000 for k, v in sorted(result.counts.items())})
