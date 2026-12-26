"""Single-qubit process tomography recovers a known noise channel.

Four input states are enough to rebuild the Choi matrix of amplitude damping after an identity-like gate.
"""
import numpy as np
from sansqrit.noise_a11 import NoiseModel, process_tomography_1q
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.information import amplitude_damping

kraus = amplitude_damping(0.3)
model = NoiseModel(calibration_id="ad", source="synthetic", gate_channels={"z": kraus}, readout={})
result = process_tomography_1q(CircuitIR(1).z(0), model)
z = np.diag([1, -1])
reference = [np.asarray(k) @ z for k in kraus]
probe = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]])
want = sum(k @ probe @ k.conj().T for k in reference)
got = sum(np.asarray(k) @ probe @ np.asarray(k).conj().T for k in result["kraus"])
assert np.allclose(got, want, atol=1e-9)
assert abs(np.trace(result["choi"]) - 2) < 1e-9
print("smallest Choi eigenvalue:", float(result["min_eigenvalue"]))
