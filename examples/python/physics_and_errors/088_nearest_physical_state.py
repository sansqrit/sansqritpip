"""Repair a matrix that is not a valid density matrix.

Noisy reconstructions can have negative eigenvalues; projecting onto the states removes them.
"""
import numpy as np
from sansqrit.tomography_a34 import nearest_state

assert np.allclose(nearest_state(np.diag([1.2, -0.2])), np.diag([1.0, 0.0]))
assert np.allclose(nearest_state(np.diag([0.7, 0.5, -0.2])), np.diag([0.6, 0.4, 0.0]))
rng = np.random.default_rng(6)
raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
raw = (raw + raw.conj().T) / 2
fixed = nearest_state(raw)
assert abs(np.trace(fixed) - 1) < 1e-9 and np.linalg.eigvalsh(fixed).min() > -1e-9
best = np.linalg.norm(fixed - raw)
for _ in range(200):
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    other = a @ a.conj().T
    assert np.linalg.norm(other / np.trace(other) - raw) >= best - 1e-9
print("distance to nearest state:", round(float(best), 4))
