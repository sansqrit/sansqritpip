"""Converting a QUBO to Ising spins keeps every energy.

All 16 assignments are compared after the change of variables.
"""
import itertools

import numpy as np
import sansqrit as sq

rng = np.random.default_rng(11)
q = sq.QUBO(rng.integers(-5, 6, size=(4, 4)).astype(float), offset=2.5)
h, J, offset = q.to_ising()

for x in itertools.product((0, 1), repeat=4):
    z = [1 - 2 * b for b in x]
    ising = offset + h @ z + np.array(z) @ J @ z
    assert abs(ising - q.energy(x)) < 1e-9
print("16 assignments agree")
