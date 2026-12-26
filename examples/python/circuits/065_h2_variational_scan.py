"""Find the ground energy of the small hydrogen Hamiltonian with a one-parameter circuit.
The scan reaches the value from exact diagonalisation.
"""
import numpy as np
from sansqrit import CircuitIR, Parameter
from sansqrit.quantum.observables import h2_hamiltonian_sto3g
from sansqrit.quantum.primitives import expectation

h = h2_hamiltonian_sto3g()
exact = float(np.linalg.eigvalsh(h.to_matrix())[0])
t = Parameter("t")
ansatz = CircuitIR(2).x(0).ry(t, 1).cx(1, 0)
best = min(expectation(ansatz, h, [x]) for x in np.linspace(-np.pi, np.pi, 721))

assert np.isclose(h.ground_energy(), exact)
assert exact - 1e-9 <= best < exact + 1e-4
print(round(best, 5), "vs exact", round(exact, 5))
