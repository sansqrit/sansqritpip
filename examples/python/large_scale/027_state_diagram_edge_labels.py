"""Edge factors let a diagram share halves that differ only by a number.

Structure used: a product state with different phases per qubit.
"""
import numpy as np
from sansqrit.diagrams_a35 import run_diagram
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(10)
for q in range(10):
    c.h(q).rz(0.1 * (q + 1), q)
weighted = run_diagram(c, labels="numbers")
plain = run_diagram(c, labels="none")
reference = c.statevector()

assert weighted.nodes < plain.nodes
assert all(abs(weighted.amplitude(i) - reference[i]) < 1e-9 for i in range(0, 1024, 41))
assert all(abs(plain.amplitude(i) - reference[i]) < 1e-9 for i in range(0, 1024, 41))
print("nodes with factors:", weighted.nodes, "without:", plain.nodes)
