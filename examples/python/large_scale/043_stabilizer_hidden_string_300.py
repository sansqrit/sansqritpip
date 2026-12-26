"""Find a hidden 300-bit string with one phase query.

Structure used: the Bernstein-Vazirani circuit is Clifford.
"""
import random
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sampler_a29 import StabilizerState

n = 300
secret = random.Random(12).getrandbits(n)
c = CircuitIR(n)
for q in range(n):
    c.h(q)
for q in range(n):
    if secret >> q & 1:
        c.z(q)
for q in range(n):
    c.h(q)
counts = StabilizerState.from_circuit(c).sample(16, seed=1).counts()

assert list(counts) == [format(secret, f"0{n}b")]
print("recovered all", n, "bits in every shot")
