"""Quasi-probabilities that invert Pauli noise.

Applying the noise and then the signed mixture of Paulis returns any state unchanged.
"""
import numpy as np
from sansqrit.cancel_a33 import inverse_weights

paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
errors = {"X": 0.05, "Y": 0.02, "Z": 0.08}
weights = inverse_weights(errors, 1)
rho = np.array([[0.8, 0.3 - 0.2j], [0.3 + 0.2j, 0.2]])
noisy = (1 - sum(errors.values())) * rho + sum(p * paulis[k] @ rho @ paulis[k] for k, p in errors.items())
restored = sum(w * paulis[k] @ noisy @ paulis[k] for k, w in weights.items())
assert np.allclose(restored, rho)
assert abs(sum(weights.values()) - 1) < 1e-12 and min(weights.values()) < 0
print("sampling cost:", round(sum(abs(w) for w in weights.values()), 4))
