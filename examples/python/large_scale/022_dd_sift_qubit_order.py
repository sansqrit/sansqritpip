"""Reordering qubits makes a diagram smaller.

Structure used: four Bell pairs (q, q+4). The natural order keeps the pairs far
apart; sifting moves partners together.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.structures_a29 import circuit_diagram, sift

c = CircuitIR(8)
for q in range(4):
    c.h(q).cx(q, q + 4)
plain = circuit_diagram(c, reorder=False)
better = sift(plain)
reference = c.statevector()

assert better.node_count < plain.node_count
assert all(abs(better.entry(i) - reference[i]) < 1e-9 for i in range(256))
print("nodes before:", plain.node_count, "after:", better.node_count)
