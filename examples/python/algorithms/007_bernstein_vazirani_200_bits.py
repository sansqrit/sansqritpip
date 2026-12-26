"""Bernstein-Vazirani on 200 qubits with the stabilizer simulator.

The circuit is Clifford, so a tableau recovers a 200-bit secret without any state vector.
"""
import random

from sansqrit.stabilizer import StabilizerEngine

n = 200
rng = random.Random(7)
secret = [rng.randrange(2) for _ in range(n)]

engine = StabilizerEngine(n + 1, seed=7)
engine.X(n)
engine.H_all()
for q, bit in enumerate(secret):
    if bit:
        engine.CNOT(q, n)
engine.H_all(range(n))
found = [engine.measure(q) for q in range(n)]

assert found == secret
print("recovered a secret with", sum(secret), "ones out of", n, "bits")
