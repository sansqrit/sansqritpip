"""Blending stocks into a product that meets quality limits.

Octane, sulphur, volume and cost are recomputed from the quantities.
"""
import numpy as np
import sansqrit as sq

cost = [50, 70, 90]
quality = [[86, 92, 98], [0.9, 0.5, 0.1]]  # octane, sulphur
low, high, total = [91, 0.0], [99, 0.6], 1000
r = sq.run("energy.refinery_blending", costs=cost, quality=quality, quality_min=low,
           quality_max=high, total=total, available=[600, 700, 500])

q = np.array(r.solution["quantities"])
mixed = np.array(quality) @ q / total
assert abs(q.sum() - total) < 1e-6
assert np.all(q >= -1e-9) and np.all(q <= np.array([600, 700, 500]) + 1e-6)
assert np.all(mixed >= np.array(low) - 1e-6) and np.all(mixed <= np.array(high) + 1e-6)
assert abs(np.dot(cost, q) - r.objective) < 1e-6
print(np.round(q, 2).tolist(), np.round(mixed, 3).tolist())
