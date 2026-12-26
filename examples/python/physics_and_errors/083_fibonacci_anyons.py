"""Fibonacci anyons count states in a Fibonacci sequence.

The fusion space of n anyons grows by the golden ratio and the braid matrices are unitary.
"""
import numpy as np
from sansqrit.anyons_a36 import Braids, fibonacci

model = fibonacci()
sizes = [Braids(model, ["tau"] * n, "tau").dimension for n in range(3, 10)]
assert all(sizes[k] == sizes[k - 1] + sizes[k - 2] for k in range(2, len(sizes)))
assert abs(sizes[-1] / sizes[-2] - (1 + 5 ** 0.5) / 2) < 0.05
braids = Braids(model, ["tau"] * 3, "tau")
for gate in braids.generators:
    assert np.allclose(gate @ gate.conj().T, np.eye(braids.dimension))
a, b = braids.generators[0], braids.generators[1]
assert np.allclose(a @ b @ a, b @ a @ b)
print(sizes)
