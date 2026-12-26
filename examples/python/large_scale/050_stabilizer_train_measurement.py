"""Measuring one qubit of a large entangled state fixes the others.

Structure used: GHZ state held as Clifford frame plus tensor train.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.stabilizer_train_a40 import StabilizerTrain

state = StabilizerTrain.from_circuit(ghz_circuit(60))
assert abs(state.probability("1" * 60) - 0.5) < 1e-9
assert state.probability("1" + "0" * 59) < 1e-12

outcome, p = state.measure(0, rng=np.random.default_rng(3))
assert abs(p - 0.5) < 1e-9
assert abs(state.expectation({59: "Z"}) - (1 - 2 * outcome)) < 1e-9
assert abs(state.probability(str(outcome) * 60) - 1) < 1e-9
print("qubit 0 gave", outcome, "and the rest follow")
