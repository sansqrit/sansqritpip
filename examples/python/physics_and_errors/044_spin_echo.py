"""A spin echo cancels any constant detuning.

A pi pulse in the middle of the wait makes the two halves of the phase undo each other.
"""
import numpy as np
from sansqrit.dynamics_a8 import piecewise_evolution, spin_echo

z = np.diag([1, -1])
for detuning in (0.3, 2.7, 11.0):
    echo = spin_echo(detuning, 1.9)
    assert np.allclose(echo, np.eye(2))
    free = piecewise_evolution([(1.9, detuning * z / 2)])
    assert np.allclose(free, np.diag(np.exp([-0.95j * detuning, 0.95j * detuning])))
print("echo restores the identity")
