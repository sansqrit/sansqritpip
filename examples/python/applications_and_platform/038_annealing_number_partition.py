"""Splitting weights into two equal halves by simulated annealing.

The found split is checked by adding up both sides.
"""
import numpy as np
import sansqrit as sq
from sansqrit.solvers.qubo_solvers import solve_qubo_annealing

w = np.array([23, 31, 17, 8, 14, 29, 6, 12])
total = int(w.sum())
# (sum of chosen - half)^2 written as x'Qx + offset
Q = np.outer(w, w).astype(float) - total * np.diag(w)
q = sq.QUBO(Q, offset=total ** 2 / 4)
result = solve_qubo_annealing(q, sweeps=300, restarts=4, seed=5)

bits = [int(result.x[f"x{i}"]) for i in range(len(w))]
side = int(w @ bits)
assert side == total // 2
assert abs(q.energy(bits)) < 1e-9
print([int(v) for v, b in zip(w, bits) if b], "=", side)
