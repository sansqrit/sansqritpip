"""A correlation across two groups of a cut circuit.

Structure used: two chains of 12 qubits joined by one controlled phase.
"""
from sansqrit.partition_a31 import mean, plan_partition
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(24)
for start in (0, 12):
    c.ry(0.7, start)
    for q in range(start, start + 11):
        c.cx(q, q + 1)
c.cz(11, 12)
plan = plan_partition(c, groups=[range(12), range(12, 24)])
value = mean(c, {0: "Z", 11: "Z"}, plan=plan).value

assert len(plan.cuts) == 1
assert abs(value - 1) < 1e-9  # qubits of one chain agree
print("value:", round(float(value.real), 6))
