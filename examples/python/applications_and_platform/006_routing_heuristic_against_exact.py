"""The savings heuristic compared with the exact answer on the same stops.

A heuristic may be equal or worse, never better than a proven optimum.
"""
import itertools

import numpy as np
import sansqrit as sq

rng = np.random.default_rng(3)
points = rng.uniform(0, 100, size=(7, 2))
D = np.linalg.norm(points[:, None] - points[None], axis=2)
quick = sq.run("logistics.vehicle_routing", distance_matrix=D.tolist(), vehicles=1,
               solver="heuristic-savings")
exact = min(sum(D[a, b] for a, b in zip((0,) + p, p + (0,)))
            for p in itertools.permutations(range(1, 7)))
assert quick.passport.solver == "heuristic-savings"
assert quick.objective >= exact - 1e-9
print(f"gap {quick.objective / exact - 1:.2%}")
