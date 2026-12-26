"""Syndromes of a three-bit repetition code with and without a flipped qubit.

Structure used: Clifford circuit with measurements.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sampler_a29 import PauliNoise, frame_sample


def code(flip):
    c = CircuitIR(5, 2)
    if flip is not None:
        c.x(flip)
    c.cx(0, 3).cx(1, 3).cx(1, 4).cx(2, 4)
    return c.measure(3, 0).measure(4, 1)


assert frame_sample(code(None), 100, seed=1).counts() == {"00": 100}
assert frame_sample(code(0), 100, seed=1).counts() == {"01": 100}
assert frame_sample(code(1), 100, seed=1).counts() == {"11": 100}
assert frame_sample(code(2), 100, seed=1).counts() == {"10": 100}
noisy = frame_sample(code(None), 1000, noise=PauliNoise(readout=0.1), seed=2)
assert 40 < noisy.parity([0]).sum() < 180
print("each error has its own syndrome")
