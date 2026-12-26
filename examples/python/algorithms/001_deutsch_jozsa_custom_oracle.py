"""Deutsch-Jozsa with your own oracle.

A function passed as oracle writes gates into the circuit; one query tells constant from balanced.
"""
from sansqrit.quantum.textbook import deutsch_jozsa


def parity_of_outer_bits(circuit):
    circuit.cx(0, 3)
    circuit.cx(2, 3)


balanced = deutsch_jozsa(3, parity_of_outer_bits, shots=16, seed=1)
constant = deutsch_jozsa(3, "constant_one", shots=16, seed=1)

assert balanced.answer == "balanced"
assert constant.answer == "constant"
# f = x0 xor x2, so the input register always reads the mask 101
assert set(balanced.counts) == {"101"}
print("balanced oracle read", balanced.counts)
