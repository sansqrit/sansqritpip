"""Learn the bit order: qubit 0 is the rightmost character and the lowest index bit.
Setting qubits 0 and 2 of four gives index 5.
"""
import numpy as np
from sansqrit import CircuitIR

c = CircuitIR(4).x(0).x(2)
psi = c.statevector()

assert int(np.argmax(np.abs(psi))) == 2**0 + 2**2
assert c.probabilities() == {"0101": 1.0}
print(c.probabilities())
