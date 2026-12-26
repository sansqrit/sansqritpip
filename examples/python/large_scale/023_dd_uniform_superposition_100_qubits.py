"""The equal superposition of 100 qubits as a decision diagram.

Structure used: product state with equal branches, one node per qubit.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.structures_a29 import circuit_diagram

c = CircuitIR(100)
for q in range(100):
    c.h(q)
d = circuit_diagram(c, reorder=False)

assert d.node_count == 100
for index in (0, 7, 2**100 - 1):
    assert abs(d.entry(index) * 2.0**50 - 1) < 1e-9
print("2**100 amplitudes, nodes:", d.node_count)
