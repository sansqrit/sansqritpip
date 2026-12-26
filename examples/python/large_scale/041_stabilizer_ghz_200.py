"""Measure a 200-qubit GHZ state.

Structure used: the circuit is Clifford, so a table of Pauli operators suffices.
"""
from sansqrit.stabilizer import StabilizerEngine

n = 200
engine = StabilizerEngine(n, seed=7)
engine.H(0)
for q in range(n - 1):
    engine.CNOT(q, q + 1)
counts = engine.measure_all(12)

assert set(counts) == {"0" * n, "1" * n}
assert sum(counts.values()) == 12
print(sorted(counts.values()))
