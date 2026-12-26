"""Rz and Phase differ only by a global phase.
A controlled version of the two gates is no longer equivalent, because the phase becomes relative.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.quantum.simulator import equivalent

t = 0.9
assert equivalent(CircuitIR(1).rz(t, 0), CircuitIR(1).p(t, 0))
assert not equivalent(CircuitIR(1).rz(t, 0), CircuitIR(1).p(t, 0), up_to_global_phase=False)
assert not equivalent(CircuitIR(2).crz(t, 0, 1), CircuitIR(2).cp(t, 0, 1))
ratio = CircuitIR(1).p(t, 0).unitary_matrix() @ CircuitIR(1).rz(t, 0).unitary_matrix().conj().T
assert np.allclose(ratio, np.exp(1j * t / 2) * np.eye(2))
print("global phase is exp(i t/2)")
