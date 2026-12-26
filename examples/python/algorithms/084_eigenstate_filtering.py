"""Filter a state down to the ground state with a Chebyshev polynomial.

A rough guess state is projected with high fidelity using only a block encoding of H.
"""
import numpy as np

from sansqrit.algorithms_a22 import eigenvalue_filter
from sansqrit.quantum import PauliSum

H = PauliSum(1, {"Z": 1.0, "X": 0.6})
energies, vectors = np.linalg.eigh(H.to_matrix())
guess = np.array([0.0, 1.0])
result = eigenvalue_filter(H, energies[0], gap=energies[1] - energies[0], degree=20, state=guess)

fidelity = abs(np.vdot(vectors[:, 0], result["state"])) ** 2
assert fidelity > 0.999
assert fidelity > abs(np.vdot(vectors[:, 0], guess)) ** 2
print("fidelity %.6f, success probability %.3f" % (fidelity, result["success_probability"]))
