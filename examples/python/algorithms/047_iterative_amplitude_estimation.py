"""Iterative amplitude estimation with a confidence interval.

No Fourier transform or counting register is needed; the interval must contain the true value.
"""
from sansqrit.algorithms_a22 import AmplitudeProblem, iterative_amplitude
from sansqrit.quantum import CircuitIR

circuit = CircuitIR(2).ry(1.0, 0).ry(0.8, 1)
true_value = circuit.statevector()
true_value = float((abs(true_value[2:]) ** 2).sum())  # flag = highest wire

result = iterative_amplitude(AmplitudeProblem(circuit), epsilon=0.005, shots=100, seed=47)
low, high = result["interval"]

assert low <= true_value <= high
assert high - low < 0.011
print("a in [%.4f, %.4f], true %.4f" % (low, high, true_value))
