"""Stabilizer tracking scales to hundreds of qubits.

A 300-qubit GHZ state gives all zeros or all ones, never a mixture.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.sampler_a29 import frame_sample

n = 300
circuit = ghz_circuit(n).measure_all()
table = frame_sample(circuit, 500, seed=10)
counts = table.counts()
assert set(counts) == {"0" * n, "1" * n}
assert sum(counts.values()) == 500
assert 180 < counts["0" * n] < 320
print({k[0]: v for k, v in counts.items()})
