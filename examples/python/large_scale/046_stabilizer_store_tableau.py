"""Store a 600-qubit stabilizer state and detect damage.

Structure used: a tableau needs under 200 kilobytes before compression.
"""
from sansqrit.errors import ValidationError
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.sampler_a29 import StabilizerState

state = StabilizerState.from_circuit(ghz_circuit(600))
data = state.to_bytes()
back = StabilizerState.from_bytes(data)
damaged = data[:100] + bytes([data[100] ^ 1]) + data[101:]
try:
    StabilizerState.from_bytes(damaged)
    accepted = True
except ValidationError:
    accepted = False

assert back == state and not accepted
assert back.expectation({0: "Z", 599: "Z"}) == 1
assert len(data) < 200_000
print("bytes:", len(data))
