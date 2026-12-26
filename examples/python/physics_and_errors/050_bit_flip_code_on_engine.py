"""Run one full correction cycle of the three-qubit code.

An injected X error is found from two ancilla measurements and undone.
"""
from sansqrit.qec import encode, inject_error, logical_qubit, syndrome_and_correct
from sansqrit.stabilizer import StabilizerEngine

syndromes = []
for bad in range(3):
    engine = StabilizerEngine(5)
    logical = logical_qubit("bit_flip")
    encode(engine, logical)
    inject_error(engine, logical, "X", bad)
    result = syndrome_and_correct(engine, logical)
    assert result.corrections == [("X", bad)]
    assert all(engine.measure(q) == 0 for q in range(3))
    syndromes.append(result.syndrome)
assert syndromes == [(1, 0), (1, 1), (0, 1)]
print(syndromes)
