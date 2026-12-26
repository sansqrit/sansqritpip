"""Start a simulation from a state other than all zeros.
A circuit applied to a random state equals its matrix times that vector.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import StatevectorSimulator

rng = np.random.default_rng(2)
start = rng.normal(size=8) + 1j * rng.normal(size=8)
start /= np.linalg.norm(start)
c = CircuitIR(3).h(2).cry(0.8, 2, 0).ccx(0, 2, 1).t(1)

out = StatevectorSimulator().statevector(c, initial=start)
assert np.allclose(out, c.unitary_matrix() @ start)
assert np.isclose(np.linalg.norm(out), 1.0)
print("norm preserved")
