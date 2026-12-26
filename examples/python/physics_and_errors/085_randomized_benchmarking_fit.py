"""Randomized benchmarking recovers a known error rate.

The random Clifford sequences undo themselves, and counts drawn from an exponential decay are fitted back.
"""
import numpy as np
from sansqrit.noise_lab_a34 import analyse, benchmarking_experiment
from sansqrit.quantum.circuit_ir import CircuitIR

lengths, samples, shots, decay = [1, 4, 16, 48, 96], 8, 2000, 0.98
experiment = benchmarking_experiment(lengths, samples, seed=1)
circuits = experiment["circuits"]
assert len(circuits) == len(lengths) * samples
rng = np.random.default_rng(3)
counts = []
for index, circuit in enumerate(circuits):
    ideal = CircuitIR(1)
    for op in circuit:
        if op.name != "measure":
            ideal.append(op.name, op.qubits)
    assert abs(abs(ideal.statevector()[0]) - 1) < 1e-9
    survive = 0.5 + 0.5 * decay ** lengths[index // samples]
    zeros = int(rng.binomial(shots, survive))
    counts.append({"0": zeros, "1": shots - zeros})
result = analyse(experiment, counts, shots)
assert abs(result["decay"]["value"] - decay) < 0.004
assert abs(result["error_per_clifford"]["value"] - (1 - decay) / 2) < 0.002
print("error per Clifford:", round(result["error_per_clifford"]["value"], 4))
