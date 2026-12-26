"""Square roots as exact numbers.

Structure used: square roots of whole numbers are sums of roots of unity.
"""
from sansqrit.exactforms_a35 import Cyclo

r2, r3, r12 = Cyclo.sqrt(2), Cyclo.sqrt(3), Cyclo.sqrt(12)

assert r2 * r2 == 2 and r3 * r3 == 3
assert r12 == 2 * r3
assert (r2 * r3) * (r2 * r3) == 6
assert (r2 + r3) * (r3 - r2) == 1
assert (2**0.5) ** 2 != 2  # the floating point version is not exact
print("sqrt(12) = 2 sqrt(3), exactly")
