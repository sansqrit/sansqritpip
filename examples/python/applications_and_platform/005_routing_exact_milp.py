"""A single-vehicle tour solved exactly with the MILP solver.

The optimum is confirmed by trying every visiting order.
"""
import itertools

import numpy as np
import sansqrit as sq

rng = np.random.default_rng(7)
points = rng.integers(0, 50, size=(6, 2))
D = np.round(np.linalg.norm(points[:, None] - points[None], axis=2), 2)
r = sq.run("logistics.vehicle_routing", distance_matrix=D.tolist(), vehicles=1, solver="highs")

best = min(sum(D[a, b] for a, b in zip((0,) + p, p + (0,)))
           for p in itertools.permutations(range(1, 6)))
assert r.passport.solver == "highs"
assert abs(r.objective - best) < 1e-6
print(round(float(best), 2))
