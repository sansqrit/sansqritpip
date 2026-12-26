"""Save a train to bytes; a damaged copy is refused.

Structure used: the stored size follows the bond, not the 2**80 amplitudes.
"""
from sansqrit.errors import ValidationError
from sansqrit.quantum.circuit_ir import qft_circuit, CircuitIR
from sansqrit.structures_a29 import Train

c = CircuitIR(80).h(0).cx(0, 79)
state = Train.from_circuit(c)
data = state.to_bytes()
back = Train.from_bytes(data)
try:
    Train.from_bytes(data[:-5] + b"xxxxx")
    accepted = True
except ValidationError:
    accepted = False

assert not accepted
assert abs(back.overlap(state) - 1) < 1e-9
assert abs(back.entry((1 << 79) | 1) - 2**-0.5) < 1e-9
assert len(data) < 100_000
print("bytes:", len(data))
