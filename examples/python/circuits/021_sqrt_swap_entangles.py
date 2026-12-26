"""Square root of SWAP leaves an excitation shared between two qubits.
One application entangles, two applications give a full SWAP.
"""
from sansqrit import QuantumEngine

engine = QuantumEngine.create(2)
engine.X(0)
engine.SqrtSWAP(0, 1)
half = engine.probabilities()
assert set(half) == {"01", "10"}
assert all(abs(p - 0.5) < 1e-12 for p in half.values())

engine.SqrtSWAP(0, 1)
assert abs(engine.probabilities()["10"] - 1.0) < 1e-12
print(half)
