"""Limit: the exact folding lane refuses decimals that have no exact meaning.

The same numbers are accepted in the rounded lane.
"""
from sansqrit.errors import SansqritError
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

engine = MatrixEngine()
refusals = 0
for attempt in (lambda: engine.fold([[0.1]], exact=True),
                lambda: engine.fold_circuit(CircuitIR(1).ry(0.3, 0), exact=True)):
    try:
        attempt()
    except SansqritError:
        refusals += 1
rounded = engine.fold([[0.1]])

assert refusals == 2
assert rounded.entry(0, 0) == 0.1
print("exact lane refused twice, rounded lane accepted")
