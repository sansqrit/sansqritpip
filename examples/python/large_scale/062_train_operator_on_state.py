"""Apply a sum of bit flips to a 50-qubit state in train form.

Structure used: the result is a sum of 50 basis states with bond 2.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.structures_a29 import Train

n = 50
flips = Train.from_terms(n, [(1.0, {q: "X"}) for q in range(n)])
zeros = Train.from_circuit(CircuitIR(n))
out = flips @ zeros

assert abs(out.norm() - n**0.5) < 1e-9
assert abs(out.entry(1 << 7) - 1) < 1e-9
assert abs(out.entry(0)) < 1e-9
assert abs(out.entry(0b11)) < 1e-9
print("norm squared:", round(out.norm() ** 2))
