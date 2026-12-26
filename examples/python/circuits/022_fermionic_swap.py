"""The fermionic SWAP adds a minus sign when both modes are occupied.
This sign keeps fermion anticommutation when modes are reordered.
"""
from sansqrit import QuantumEngine

signs = {}
for start in range(4):
    engine = QuantumEngine.create(2)
    for q in range(2):
        if start >> q & 1:
            engine.X(q)
    engine.fSWAP(0, 1)
    (index, amp), = engine.amplitudes().items()
    assert index == ((start & 1) << 1 | start >> 1)
    signs[start] = round(amp.real)
assert signs == {0: 1, 1: 1, 2: 1, 3: -1}
print(signs)
