"""Parities of measured bits across many shots of a long GHZ state.

Structure used: Clifford state with perfectly correlated bits.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.sampler_a29 import StabilizerState

table = StabilizerState.from_circuit(ghz_circuit(150)).sample(1000, seed=5)
pair = table.parity([0, 149])
odd = table.parity([0, 1, 2])

assert table.n_bits == 150 and table.shots == 1000
assert not pair.any()
assert (odd == table.bits()[:, 77]).all()
assert 400 < odd.sum() < 600
print("ones:", int(odd.sum()), "of 1000")
