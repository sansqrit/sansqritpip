"""The inverse QFT undoes the QFT.

A random state is transformed and back; the composed circuit is also the identity matrix.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator, equivalent, qft_circuit, CircuitIR

rng = np.random.default_rng(24)
state = rng.normal(size=32) + 1j * rng.normal(size=32)
state /= np.linalg.norm(state)

both = qft_circuit(5).compose(qft_circuit(5, inverse=True))
back = StatevectorSimulator().statevector(both, state)

assert np.allclose(back, state)
assert equivalent(qft_circuit(5).inverse(), qft_circuit(5, inverse=True), up_to_global_phase=False)
assert equivalent(both, CircuitIR(5))
print("round trip error: %.1e" % np.linalg.norm(back - state))
