"""Correct readout and gate errors with your own runner.

The runner is any function that returns counts; here it is a noisy simulation with a seeded sampler.
"""
import numpy as np
from sansqrit.cancel_a33 import depolarizing
from sansqrit.noise_a11 import NoiseModel, exact_noisy
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.suppress_a32 import corrected_averages

p = 0.06
paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
two = [np.sqrt(1 - p if i == j == 0 else p / 15) * np.kron(a, b) for i, a in enumerate(paulis) for j, b in enumerate(paulis)]
flip = np.array([[0.97, 0.06], [0.03, 0.94]])
model = NoiseModel(calibration_id="toy", source="synthetic", gate_channels={"CNOT": two}, readout={0: flip, 1: flip})
rng = np.random.default_rng(0)


def run(circuits, shots):
    out = []
    for circuit in circuits:
        probs = exact_noisy(circuit, model)["probabilities"]
        keys = sorted(probs)
        chance = np.array([probs[k] for k in keys])
        counts = rng.multinomial(shots, chance / chance.sum())
        out.append({k: int(c) for k, c in zip(keys, counts) if c})
    return out


result = corrected_averages(bell_circuit(), {"ZZ": {0: "Z", 1: "Z"}}, run, shots=20000, resamples=50)
zz = result["averages"]["ZZ"]
assert abs(zz["corrected"]["value"] - 1) < abs(zz["readout"]["value"] - 1) < abs(zz["raw"]["value"] - 1)
print({k: round(v["value"], 3) for k, v in zz.items()}, result["shots"]["total"])
