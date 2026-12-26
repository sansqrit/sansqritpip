"""Count the logical resources that fault-tolerant hardware pays for.
Each Toffoli costs 7 T gates on top of the explicit ones; an arbitrary rotation is listed separately.
"""
from sansqrit import CircuitIR
from sansqrit.estimate_a24 import logical_counts

c = CircuitIR(3).h(0).t(0).t(1).rz(0.3, 2).ccx(0, 1, 2)
counts = logical_counts(c)

assert counts["qubits"] == 3
assert counts["t_gates"] == 2 + 7
assert counts["rotations"] == 1
assert counts["measurements"] == 0
print(counts)
