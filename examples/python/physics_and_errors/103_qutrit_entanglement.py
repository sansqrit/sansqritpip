"""A maximally entangled pair of qutrits.

A Fourier gate and a controlled shift give three equally likely correlated outcomes.
"""
import numpy as np
from sansqrit.qudit_a8 import QuditState, clock, fourier, shift

controlled = sum(np.kron(np.diag(np.eye(3)[k]), np.linalg.matrix_power(shift(3), k)) for k in range(3))
pair = QuditState((3, 3))
pair.apply(fourier(3), (0,))
pair.apply(controlled, (0, 1))
probs = np.abs(pair.state) ** 2
assert np.allclose(probs[[0, 4, 8]], 1 / 3)
assert abs(probs.sum() - 1) < 1e-12
omega = np.exp(2j * np.pi / 3)
assert np.allclose(clock(3) @ shift(3), omega * shift(3) @ clock(3))
print("outcomes 00, 11, 22 with probability", round(float(probs[0]), 4))
