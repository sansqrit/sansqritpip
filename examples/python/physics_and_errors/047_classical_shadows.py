"""Many observables from one set of random measurements.

Local random bases give unbiased estimates of low-weight Pauli expectations.
"""
from sansqrit.quantum.advanced import classical_shadows
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.quantum.observables import PauliSum

circuit = ghz_circuit(3)
labels = ["IZZ", "ZZI", "XXX", "IIZ"]
estimates = classical_shadows(circuit, labels, shots=20000, seed=9)
state = circuit.statevector()
for label in labels:
    exact = PauliSum(3, {label: 1.0}).expectation(state)
    got = estimates[label]
    assert abs(got["mean"] - exact.real) < 5 * got["standard_error"] + 1e-9
print({k: round(v["mean"], 2) for k, v in estimates.items()})
