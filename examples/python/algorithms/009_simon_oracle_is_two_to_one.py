"""Check the promise of Simon's problem on the oracle itself.

Each input is simulated; f(x) must equal f(x xor s) and take exactly half as many values as inputs.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator
from sansqrit.quantum.textbook import simon_oracle

secret, n = "101", 3
s = int(secret, 2)
oracle = simon_oracle(secret)
sim = StatevectorSimulator()

values = []
for x in range(2**n):
    start = np.zeros(2 ** (2 * n))
    start[x] = 1
    values.append(int(np.argmax(np.abs(sim.statevector(oracle, start)))) >> n)

assert all(values[x] == values[x ^ s] for x in range(2**n))
assert len(set(values)) == 2 ** (n - 1)
print("f =", values)
