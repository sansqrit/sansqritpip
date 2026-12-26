"""Run a Clifford circuit on 1000 qubits with the stabilizer tableau.
Measuring a GHZ state gives all zeros or all ones, never a mixture.
"""
from sansqrit import StabilizerEngine

engine = StabilizerEngine(1000, seed=8)
engine.H(0)
for q in range(999):
    engine.CNOT(q, q + 1)

first = engine.measure(0)
assert engine.measure(500) == first
assert engine.measure(999) == first
print("all 1000 qubits read", first)
