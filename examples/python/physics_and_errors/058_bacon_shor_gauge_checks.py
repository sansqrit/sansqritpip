"""Get stabilizers from two-body measurements only.

On a Bacon-Shor grid the product of gauge outcomes gives the stabilizer value of the underlying error.
"""
import numpy as np
from sansqrit.qec_a22 import bacon_shor, gauge_syndrome

code = bacon_shor(3, 3)
assert (code.n, code.k) == (9, 1)
assert set(code.gauge_x.sum(1)) == {2}
rng = np.random.default_rng(0)
for _ in range(50):
    error = rng.integers(0, 2, code.n)
    outcomes = code.gauge_x @ error % 2
    assert np.array_equal(gauge_syndrome(code, outcomes, "X"), code.hx @ error % 2)
print("gauge operators:", len(code.gauge_x), "+", len(code.gauge_z))
