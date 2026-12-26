"""Quantum relative entropy of two thermal-like qubits.

For commuting states it reduces to the classical Kullback-Leibler divergence, and it is not symmetric.
"""
import numpy as np
from sansqrit.quantum.info_a7 import relative_entropy

a, b = np.array([0.8, 0.2]), np.array([0.5, 0.5])
forward = relative_entropy(np.diag(a), np.diag(b))
backward = relative_entropy(np.diag(b), np.diag(a))
assert abs(forward - np.sum(a * np.log2(a / b))) < 1e-9
assert abs(backward - np.sum(b * np.log2(b / a))) < 1e-9
assert abs(forward - backward) > 0.01
print("D(a||b) =", round(float(forward), 4), "D(b||a) =", round(float(backward), 4))
