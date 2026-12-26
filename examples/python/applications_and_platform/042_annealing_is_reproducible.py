"""Simulated annealing with a seed gives the same answer every time.

The solution's energy is also recomputed by hand and against all bit strings.
"""
import itertools

import numpy as np
import sansqrit as sq
from sansqrit.solvers.qubo_solvers import solve_qubo_annealing

rng = np.random.default_rng(21)
Q = np.triu(rng.integers(-4, 5, size=(8, 8))).astype(float)
first, second = (solve_qubo_annealing(sq.QUBO(Q), sweeps=200, restarts=3, seed=9) for _ in range(2))

x = np.array([first.x[f"x{i}"] for i in range(8)])
assert first.x == second.x and first.objective == second.objective
assert abs(x @ Q @ x - first.objective) < 1e-9
lowest = min(float(np.array(b) @ Q @ np.array(b)) for b in itertools.product((0, 1), repeat=8))
assert first.objective >= lowest - 1e-9
assert first.status == "feasible"  # annealing never claims to have proven the minimum
assert first.extra == {"sweeps": 200, "restarts": 3}
print(first.objective, "found;", lowest, "is the true minimum")
