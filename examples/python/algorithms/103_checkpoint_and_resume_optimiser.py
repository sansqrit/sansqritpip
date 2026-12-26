"""Stop a variational optimisation and resume it exactly.

The optimiser state is serialised to JSON; the resumed run equals an unbroken one.
"""
import numpy as np

from sansqrit.quantum import OptimizerState, PauliSum, expectation, minimize, parameter_shift_gradient, real_amplitudes

circuit = real_amplitudes(2, 1)
H = PauliSum(2, {"ZZ": 1.0, "XI": 0.5, "IX": 0.5})
x0 = np.linspace(0.1, 0.7, circuit.num_parameters)


def run(maxiter, state=None):
    return minimize(lambda x: expectation(circuit, H, x), x0, method="adam", maxiter=maxiter, state=state,
                    jac=lambda x: parameter_shift_gradient(circuit, H, x).gradient)


whole = run(30)
saved = OptimizerState(**run(12).state).to_json()
resumed = run(30, OptimizerState.from_json(saved))

assert np.allclose(resumed.x, whole.x, rtol=0, atol=1e-12)
assert resumed.history == whole.history
print("energy after 30 steps: %.5f (checkpoint %d bytes)" % (resumed.fun, len(saved)))
