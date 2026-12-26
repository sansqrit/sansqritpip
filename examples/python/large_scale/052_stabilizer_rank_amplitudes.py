"""Amplitudes of a Clifford+T circuit as a sum of stabilizer states.

Structure used: few T gates; the cost grows with their number, not with qubits.
"""
from sansqrit.magic_a33 import amplitudes, rank_terms
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(8)
for q in range(8):
    c.h(q)
for q in range(0, 6):
    c.t(q).cx(q, q + 2).h(q + 1)
wanted = [0, 5, 200, 255]
result = amplitudes(c, wanted)
reference = c.statevector()

assert rank_terms(c)["t_gates"] == 6
assert all(abs(a - reference[i]) < 1e-9 for a, i in zip(result.amplitudes, wanted))
print("terms used:", result.terms)
