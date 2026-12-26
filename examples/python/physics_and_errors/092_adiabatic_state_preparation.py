"""Slow changes keep a system in its ground state.

Longer sweeps from a transverse field to an Ising coupling end closer to the true ground state.
"""
import numpy as np
from sansqrit.quantum.observables import PauliSum
from sansqrit.science_a9 import adiabatic_evolve

start = PauliSum(2, {"XI": -1.0, "IX": -1.0}).to_matrix()
end = PauliSum(2, {"ZZ": -1.0, "IZ": -0.5}).to_matrix()
initial = np.full(4, 0.5)
values, vectors = np.linalg.eigh(end)
overlap = [abs(np.vdot(vectors[:, 0], adiabatic_evolve(initial, start, end, t, steps=300))) ** 2
           for t in (0.5, 3.0, 25.0)]
assert overlap[0] < overlap[1] < overlap[2]
assert overlap[2] > 0.99
print([round(float(v), 4) for v in overlap])
