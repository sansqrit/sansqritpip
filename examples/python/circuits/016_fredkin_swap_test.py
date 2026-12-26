"""The swap test with a Fredkin gate measures the overlap of two states.
The ancilla reads 0 with probability (1 + |<a|b>|^2) / 2.
"""
import numpy as np
from sansqrit import CircuitIR

ta, tb = 0.5, 1.9
c = CircuitIR(3).ry(ta, 1).ry(tb, 2).h(0).cswap(0, 1, 2).h(0)
probabilities = c.probabilities()
p0 = sum(p for bits, p in probabilities.items() if bits[-1] == "0")
overlap = np.cos((ta - tb) / 2)

assert np.isclose(p0, (1 + overlap ** 2) / 2)
print(f"P(ancilla=0) = {p0:.6f}")
