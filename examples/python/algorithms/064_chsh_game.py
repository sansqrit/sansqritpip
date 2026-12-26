"""Win the CHSH game more often than any classical strategy.

Measuring a Bell pair at the right angles wins with probability cos^2(pi/8).
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR

alice = [0.0, math.pi / 2]
bob = [math.pi / 4, -math.pi / 4]
win = 0.0
for x in (0, 1):
    for y in (0, 1):
        c = CircuitIR(2).h(0).cx(0, 1).ry(-alice[x], 0).ry(-bob[y], 1)
        p = np.abs(c.statevector()) ** 2
        win += sum(p[i] for i in range(4) if (i & 1) ^ (i >> 1) == (x & y)) / 4

classical = max(
    sum((a[x] ^ b[y]) == (x & y) for x in (0, 1) for y in (0, 1)) / 4
    for a in ((0, 0), (0, 1), (1, 0), (1, 1))
    for b in ((0, 0), (0, 1), (1, 0), (1, 1))
)
assert math.isclose(win, math.cos(math.pi / 8) ** 2)
assert classical == 0.75 < win
print("quantum %.4f, classical %.2f" % (win, classical))
