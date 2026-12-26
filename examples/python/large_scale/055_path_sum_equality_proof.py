"""Prove that two circuits are equal for every input without matrices.

Structure used: the path sums reduce by algebraic rules.
"""
from sansqrit.pathsum_a40 import prove_equal
from sansqrit.quantum.circuit_ir import CircuitIR

n = 30
a, b = CircuitIR(n), CircuitIR(n)
for q in range(n - 1):
    a.cx(q, q + 1)
    b.h(q + 1).cz(q, q + 1).h(q + 1)
same = prove_equal(a, b)
other = prove_equal(a, CircuitIR(n).cx(0, 1))

assert same.status == "equal" and bool(same)
assert other.status == "different" and not bool(other)
print(same.status, "/", other.status)
