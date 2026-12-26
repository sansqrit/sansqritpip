"""Sample a noisy Clifford circuit in bulk with Pauli frames.
With only readout noise, each output bit of an idle register flips at the chosen rate.
"""
from sansqrit import CircuitIR, frame_sample
from sansqrit.sampler_a29 import PauliNoise

c = CircuitIR(3, 3).measure_all()
table = frame_sample(c, 40000, noise=PauliNoise(readout=0.1), seed=4)
bits = table.bits()

assert bits.shape == (40000, 3)
assert abs(bits.mean() - 0.1) < 0.01
print(round(float(bits.mean()), 4), "flip rate")
