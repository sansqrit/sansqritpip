"""Gate by gate on a sparse state of 500 qubits.

Structure used: the state never has more than two amplitudes.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
h = np.array([[1, 1], [1, -1]]) / 2**0.5
cnot = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
state = engine.apply_sparse({0: 1.0}, h, [0])
for q in range(499):
    state = engine.apply_sparse(state, cnot, [q, q + 1])

assert set(state) == {0, 2**500 - 1}
assert all(abs(v - 2**-0.5) < 1e-12 for v in state.values())
assert engine.stats["recipe_misses"] == 2
print("amplitudes:", len(state), "gate recipes:", engine.stats["recipe_misses"])
