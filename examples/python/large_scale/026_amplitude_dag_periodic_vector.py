"""A periodic vector shares all its repeated halves.

Structure used: period 4 in a vector of length 4096.
"""
import numpy as np
from sansqrit.decision_diagram import AmplitudeDAG

v = np.tile([1, 0, 0, -1], 1024) / np.sqrt(2048)
d = AmplitudeDAG.from_dense(v)

assert len(d.nodes) < 20
assert all(d.amplitude(i) == v[i] for i in range(0, 4096, 37))
assert abs(d.norm_squared() - 1) < 1e-12
print("4096 amplitudes,", len(d.nodes), "nodes")
