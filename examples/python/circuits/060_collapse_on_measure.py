"""Measuring one half of a Bell pair fixes the other half.
The engine state collapses to a single amplitude.
"""
from sansqrit import QuantumEngine

outcomes = set()
for seed in range(20):
    engine = QuantumEngine.create(2, seed=seed)
    engine.H(0)
    engine.CNOT(0, 1)
    assert engine.nnz == 2
    bit = engine.measure(0)
    assert engine.nnz == 1
    assert engine.measure(1) == bit
    outcomes.add(bit)
assert outcomes == {0, 1}
print("both outcomes seen, always correlated")
