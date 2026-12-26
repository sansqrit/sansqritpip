"""The Fourier basis diagonalises modular addition.

The adder |x> -> |x+1 mod 16> equals QFT, a layer of single-qubit phases, and the inverse QFT.
"""
import math

from sansqrit.quantum import CircuitIR, equivalent, qft_circuit
from sansqrit.quantum.protocols import increment

n = 4
phases = CircuitIR(n)
for q in range(n):
    phases.p(2 * math.pi * 2**q / 2**n, q)
spectral = qft_circuit(n).compose(phases).compose(qft_circuit(n, inverse=True))

assert equivalent(spectral, increment(n, 1), up_to_global_phase=False)
print("increment =", "QFT + %d phase gates + inverse QFT" % n)
