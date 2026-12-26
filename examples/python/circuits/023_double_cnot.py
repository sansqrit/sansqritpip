"""DCX is two opposite CNOTs and permutes basis states in a 3-cycle.
Applying it three times returns every input.
"""
from sansqrit import QuantumEngine

def step(index, times):
    engine = QuantumEngine.create(2)
    for q in range(2):
        if index >> q & 1:
            engine.X(q)
    for _ in range(times):
        engine.DCX(0, 1)
    (out,) = engine.amplitudes()
    return out

assert step(0, 1) == 0
assert sorted(step(i, 1) for i in range(4)) == [0, 1, 2, 3]
assert all(step(i, 1) != i and step(i, 3) == i for i in (1, 2, 3))
print([step(i, 1) for i in range(4)])
