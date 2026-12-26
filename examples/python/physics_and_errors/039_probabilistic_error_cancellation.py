"""Probabilistic error cancellation on a noisy GHZ circuit.

The cancelled estimate is unbiased but costs more variance than the raw one.
"""
from sansqrit.cancel_a33 import cancel_errors, depolarizing
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.quantum.observables import PauliSum

circuit = ghz_circuit(3)
errors = depolarizing(circuit, 0.01, 0.06)
result = cancel_errors(circuit, PauliSum(3, {"XXX": 1.0}), errors, samples=40000, seed=8)
assert abs(result["ideal"] - 1) < 1e-9
assert result["raw"] < 0.93
assert abs(result["cancelled"] - 1) < 5 * result["cancelled_error"]
assert result["cost"] > 1 and result["variance_growth"] > 1
print("raw:", round(result["raw"], 3), "cancelled:", round(result["cancelled"], 3))
