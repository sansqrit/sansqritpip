"""Entanglement makes conditional entropy negative.

For a Bell pair S(A|B) is -1 bit, while for two independent mixed qubits it is +1 bit.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.info_a7 import conditional_entropy

bell = conditional_entropy(bell_circuit().statevector(), [0])
noise = conditional_entropy(np.eye(4) / 4, [0])
assert abs(bell + 1) < 1e-9
assert abs(noise - 1) < 1e-9
print("Bell:", round(float(bell), 3), "maximally mixed:", round(float(noise), 3))
