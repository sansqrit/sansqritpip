"""Entropy of a mixed qubit is the binary entropy of its eigenvalues.

The answer does not depend on the basis the mixture is written in.
"""
import numpy as np
from sansqrit.quantum.information import entropy

p = 0.11
binary = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
rho = np.diag([p, 1 - p])
hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
assert abs(entropy(rho) - binary) < 1e-10
assert abs(entropy(hadamard @ rho @ hadamard) - binary) < 1e-10
assert abs(entropy(np.array([1, 0]))) < 1e-10
print("S =", round(float(binary), 4), "bits")
