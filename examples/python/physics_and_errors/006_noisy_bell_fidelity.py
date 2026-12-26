"""Fidelity of a Bell pair after depolarizing one half.

Every single-qubit Pauli maps the Bell state to an orthogonal one, so the fidelity is exactly 1 - p.
"""
import numpy as np
from sansqrit.density import DensityMatrixEngine
from sansqrit.quantum.information import fidelity

p = 0.09
engine = DensityMatrixEngine(2)
engine.H(0)
engine.CNOT(0, 1)
engine.depolarize(1, p)
rho = np.zeros((4, 4), complex)
for (i, j), value in engine.rho.items():
    rho[i, j] = value
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
assert abs(np.vdot(bell, rho @ bell).real - (1 - p)) < 1e-12
assert abs(fidelity(bell, rho) - (1 - p)) < 1e-7
print("fidelity:", round(1 - p, 4))
