"""A flip with many controls, applied without any matrix.

Structure used: controlled permutations act on basis labels only.
"""
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
controls = tuple(range(0, 400, 2))
ready = sum(1 << q for q in controls)
missing_one = ready - 1
state = {ready: 0.6, missing_one: 0.8}
out = engine.apply_structured(500, state, kind="flip", wires=(499,), controls=controls)
back = engine.apply_structured(500, out, kind="flip", wires=(499,), controls=controls)

assert out == {ready | 1 << 499: 0.6, missing_one: 0.8}
assert back == state
print("controls:", len(controls))
