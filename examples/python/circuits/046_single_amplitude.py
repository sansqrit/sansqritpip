"""Compute one amplitude of a 60-qubit circuit without building the state.
The all-ones amplitude of a GHZ state is 1/sqrt(2).
"""
from sansqrit import CircuitIR, Emulator

n = 60
c = CircuitIR(n).h(0)
for q in range(n - 1):
    c.cx(q, q + 1)
emulator = Emulator()
one = emulator.amplitude(c, 2**n - 1)
other = emulator.amplitude(c, 1)

assert abs(one.amplitude - 2**-0.5) < 1e-12
assert abs(other.amplitude) < 1e-12
print(abs(one.amplitude), "peak tensor", one.peak_tensor_elements)
