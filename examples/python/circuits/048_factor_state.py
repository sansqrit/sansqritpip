"""Keep unentangled parts of a register as separate small blocks.
Three Bell pairs need 3 blocks of 4 amplitudes, not 64 amplitudes.
"""
from sansqrit import CircuitIR, FactorState

c = CircuitIR(6)
for q in (0, 2, 4):
    c.h(q).cx(q, q + 1)
state = FactorState.from_circuit(c)

assert state.stored_amplitudes == 12
assert abs(state.amplitude(0b111111) - 2**-1.5) < 1e-12
assert abs(state.amplitude(0b000001)) < 1e-12
print(state.stored_amplitudes, "amplitudes stored")
