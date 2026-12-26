"""Sums of roots of unity vanish exactly.

Structure used: cyclotomic arithmetic with fraction coefficients.
"""
import numpy as np
from sansqrit.exactforms_a35 import Cyclo

total = sum((Cyclo.root(12, k) for k in range(12)), Cyclo(1, [0]))
thirds = 1 + Cyclo.root(3, 1) + Cyclo.root(3, 2)
rounded = sum(np.exp(2j * np.pi * k / 12) for k in range(12))

assert total == 0 and thirds == 0
assert Cyclo.root(12, 3) * Cyclo.root(12, 3) == -1
assert Cyclo.root(12, 5).conjugate() == Cyclo.root(12, 7)
assert 0 < abs(rounded) < 1e-12
print("floating point leftover:", f"{abs(rounded):.1e}")
