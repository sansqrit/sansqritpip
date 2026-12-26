"""A 64-qubit GHZ state written to bytes and read back.

Structure used: a diagram with two branches per level is a few kilobytes.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.weighted_dd import circuit_state, decode_dd, encode_dd

state = circuit_state(ghz_circuit(64))
data = encode_dd(state)
back = decode_dd(data)

assert len(data) < 8000
assert back.width == 64 and back.node_count == state.node_count
for index in (0, 2**64 - 1):
    assert abs(back.entry(index, 0) - 2**-0.5) < 1e-12
assert back.entry(5, 0) == 0
print("bytes for 64 qubits:", len(data))
