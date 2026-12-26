"""Simulate a 100-qubit GHZ state with the sparse backend.
Only two amplitudes are non-zero, so memory does not depend on 2^100.
"""
from sansqrit import ghz_state

engine = ghz_state(100)
amps = engine.amplitudes()

assert engine.nnz == 2
assert set(amps) == {0, 2**100 - 1}
assert all(abs(a - 2**-0.5) < 1e-12 for a in amps.values())
assert abs(engine.expectation_zz(0, 99) - 1.0) < 1e-12
print("100-qubit GHZ uses", engine.nnz, "amplitudes")
