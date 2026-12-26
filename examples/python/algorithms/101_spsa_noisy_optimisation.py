"""SPSA optimises with two evaluations per step, even with noisy values.

It minimises the energy of a circuit whose measurements carry random errors.
"""
import numpy as np

from sansqrit.quantum import PauliSum, expectation, minimize, real_amplitudes

circuit = real_amplitudes(2, 1)
H = PauliSum(2, {"ZI": 1.0, "IZ": 1.0, "XX": 0.5})
rng = np.random.default_rng(101)


def noisy_energy(x):
    return expectation(circuit, H, x) + rng.normal(0, 0.02)


start = rng.uniform(-0.5, 0.5, circuit.num_parameters)
result = minimize(noisy_energy, start, method="spsa", maxiter=250, learning_rate=0.2, seed=101)
final = expectation(circuit, H, result.x)

assert result.nfev < 4 * 250
assert final - H.ground_energy() < 0.1
print("energy %.3f, exact %.3f" % (final, H.ground_energy()))
