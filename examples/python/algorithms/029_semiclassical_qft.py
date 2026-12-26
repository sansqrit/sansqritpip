"""Semiclassical QFT: measure one qubit at a time and feed the result forward.

With mid-circuit measurement, no two-qubit gate is needed and the statistics match the full QFT.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR, StatevectorSimulator, qft_circuit

angles = [0.4, 1.3, 2.2]
prepare = CircuitIR(3)
for q, t in enumerate(angles):
    prepare.ry(t, q)

dynamic = CircuitIR(3, 3)
dynamic.instructions.extend(prepare.instructions)
# the most significant qubit goes first; its outcome becomes output bit 0
for step, q in enumerate([2, 1, 0]):
    for earlier in range(step):
        dynamic.append("Phase", [q], [math.pi / 2 ** (step - earlier)], condition=(earlier, 1))
    dynamic.h(q)
    dynamic.measure(q, step)

shots = 2000
counts = StatevectorSimulator(seed=29).run(dynamic, shots)
exact = np.abs(StatevectorSimulator().statevector(prepare.compose(qft_circuit(3)))) ** 2
measured = np.array([counts.get(format(y, "03b"), 0) for y in range(8)]) / shots

assert np.abs(measured - exact).sum() / 2 < 0.06
print("total variation distance: %.3f" % (np.abs(measured - exact).sum() / 2))
