"""Classify XOR-like data with a quantum kernel.

A fidelity kernel from a feature-map circuit separates classes that no straight line can separate.
"""
import numpy as np

from sansqrit.quantum import QuantumKernelClassifier, quantum_kernel_matrix

rng = np.random.default_rng(104)
centres = np.array([[0.5, 0.5], [2.0, 2.0], [0.5, 2.0], [2.0, 0.5]])
labels = np.array([0, 0, 1, 1])
X = np.vstack([c + rng.normal(0, 0.05, (5, 2)) for c in centres])
y = np.repeat(labels, 5)

K = quantum_kernel_matrix(X)
model = QuantumKernelClassifier().fit(X, y)

assert np.allclose(np.diag(K), 1) and np.linalg.eigvalsh(K).min() > -1e-10
assert model.score(centres, labels) == 1.0
print("kernel %s, accuracy on the four centres: %.0f%%" % (K.shape, 100 * model.score(centres, labels)))
