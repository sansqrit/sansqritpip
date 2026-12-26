"""Amplitudes of a 40-qubit circuit from two halves of 20.

Structure used: only one gate connects the halves.
"""
import math
from sansqrit.partition_a31 import amplitudes, plan_partition
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(40).h(0)
for q in range(39):
    c.cx(q, q + 1)
plan = plan_partition(c, groups=[range(20), range(20, 40)])
result = amplitudes(c, [0, 2**40 - 1, 2**20 - 1], plan=plan)

assert len(plan.cuts) == 1
assert abs(result.values[0] - math.sqrt(0.5)) < 1e-9
assert abs(result.values[1] - math.sqrt(0.5)) < 1e-9
assert abs(result.values[2]) < 1e-9
print("cuts:", len(plan.cuts))
