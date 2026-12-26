"""Verify all four branches of teleportation exactly.

Each classical outcome has probability 1/4 and leaves Bob with the input density matrix.
"""
import numpy as np

from sansqrit.science_a18 import teleport_report

state = [0.6, 0.8j]
report = teleport_report(state, shots=2000, seed=54)

assert len(report["branches"]) == 4
assert all(np.isclose(b["probability"], 0.25) for b in report["branches"])
assert all(np.isclose(b["fidelity"], 1.0) for b in report["branches"])
assert report["sampled_fidelity"] == 1.0
print("branch fidelities:", [round(b["fidelity"], 6) for b in report["branches"]])
