"""Simulate a 14-qubit Fourier transform as a decision diagram.
On a basis input all output probabilities are uniform.
"""
from sansqrit import circuit_diagram
from sansqrit.quantum.circuit_ir import qft_circuit

n = 14
c = qft_circuit(n)
diagram = circuit_diagram(c)
values = [diagram.entry(i) for i in (0, 77, 2**n - 1)]

assert all(abs(abs(v) - 2 ** (-n / 2)) < 1e-10 for v in values)
assert diagram.node_count < 2**n
print(diagram.node_count, "nodes for", 2**n, "amplitudes")
