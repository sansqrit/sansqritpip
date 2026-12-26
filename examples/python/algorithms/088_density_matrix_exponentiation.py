"""Use copies of a state as a Hamiltonian.

Repeated partial swaps with rho implement exp(-i rho t), with error proportional to 1/copies.
"""
import numpy as np

from sansqrit.algorithms_a36 import exponentiate_density

rho = np.array([[0.7, 0.2], [0.2, 0.3]])
sigma = np.array([[1.0, 0.0], [0.0, 0.0]])
few = exponentiate_density(rho, sigma, 1.0, 20)
many = exponentiate_density(rho, sigma, 1.0, 200)

assert many["error"] <= many["limit"]
assert 8 < few["error"] / many["error"] < 12
print("error %.4f with 20 copies, %.5f with 200" % (few["error"], many["error"]))
