"""Phase estimation reads an exactly representable phase.

The T gate has eigenphase 1/8 on |1>, which three counting qubits hold without error.
"""
import numpy as np

from sansqrit.quantum.textbook import phase_estimation

T = np.diag([1, np.exp(1j * np.pi / 4)])
result = phase_estimation(T, [0, 1], n_counting=3, shots=100, seed=33)

assert result.answer == 0.125
assert result.counts == {"001": 100}
print("phase of T:", result.answer)
