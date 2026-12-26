"""The Hadamard test estimates a complex overlap <psi|U|psi>.

Two runs of one ancilla give the real and the imaginary part.
"""
import numpy as np

from sansqrit.quantum.textbook import hadamard_test

theta = 1.1
U = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ np.diag([1, 1j])
psi = np.array([1, 1]) / np.sqrt(2)
exact = np.vdot(psi, U @ psi)

real = hadamard_test(U, psi, shots=40000, seed=39)
imag = hadamard_test(U, psi, imaginary=True, shots=40000, seed=40)

assert np.isclose(real.details["exact"], exact.real)
assert abs(real.answer - exact.real) < 0.02 and abs(imag.answer - exact.imag) < 0.02
print("estimate %.3f %+.3fi, exact %.3f %+.3fi" % (real.answer, imag.answer, exact.real, exact.imag))
