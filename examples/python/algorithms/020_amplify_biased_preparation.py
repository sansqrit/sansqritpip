"""Amplitude amplification of a biased state preparation.

The Grover iterate reflects about A|0> instead of the uniform state, boosting a rare outcome.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR

angles = [0.9, 0.7, 0.8, 0.6]
prepare = CircuitIR(4)
for q, angle in enumerate(angles):
    prepare.ry(angle, q)
psi = prepare.statevector()
a = abs(psi[15]) ** 2
theta = math.asin(math.sqrt(a))

mark = CircuitIR(4).mcz([0, 1, 2, 3])
about_zero = CircuitIR(4)
for q in range(4):
    about_zero.x(q)
about_zero.mcz([0, 1, 2, 3])
for q in range(4):
    about_zero.x(q)
step = mark.compose(prepare.inverse()).compose(about_zero).compose(prepare)

k = int(math.pi / (4 * theta))
circuit = prepare.copy()
for _ in range(k):
    circuit = circuit.compose(step)
p = abs(circuit.statevector()[15]) ** 2

assert np.isclose(p, math.sin((2 * k + 1) * theta) ** 2)
assert p > 100 * a
print("rare outcome: %.5f -> %.4f after %d rounds" % (a, p, k))
