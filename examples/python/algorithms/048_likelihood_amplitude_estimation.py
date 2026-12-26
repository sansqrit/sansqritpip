"""Maximum-likelihood amplitude estimation.

Measurements after 0, 1, 2, 4, 8 and 16 Grover steps are combined into one estimate with an error bar.
"""
from sansqrit.algorithms_a22 import AmplitudeProblem, likelihood_amplitude
from sansqrit.quantum import CircuitIR

circuit = CircuitIR(1).ry(0.7, 0)
true_value = abs(circuit.statevector()[1]) ** 2

result = likelihood_amplitude(AmplitudeProblem(circuit), powers=(0, 1, 2, 4, 8, 16), shots=200, seed=48)

assert abs(result["estimate"] - true_value) < 4 * result["standard_error"]
assert result["oracle_queries"] == 200 * 31
assert result["standard_error"] < (true_value * (1 - true_value) / result["preparations"]) ** 0.5
print("estimate %.5f +- %.5f, true %.5f" % (result["estimate"], result["standard_error"], true_value))
