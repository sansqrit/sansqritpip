"""Count what is expensive under error correction.

Cliffords are free, odd multiples of pi/4 cost one T gate and other angles need synthesis.
"""
import math
from sansqrit.estimate_a24 import logical_counts, shot_budget
from sansqrit.quantum.circuit_ir import CircuitIR

circuit = CircuitIR(2).h(0).cx(0, 1).rz(math.pi / 4, 0).rz(math.pi / 2, 1).rz(0.3, 1)
counts = logical_counts(circuit)
assert counts["t_gates"] == 1 and counts["rotations"] == 1
assert shot_budget(0.01)["shots"] == math.ceil(math.log(2 / 0.05) * 4 / (2 * 0.01 ** 2))
print(counts)
