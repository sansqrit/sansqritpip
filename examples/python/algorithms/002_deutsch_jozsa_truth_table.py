"""Deutsch-Jozsa from a truth table.

The oracle is synthesised from the table of f, here the majority of three bits (balanced).
"""
from sansqrit.quantum.protocols import deutsch_jozsa_table

majority = [int(bin(x).count("1") >= 2) for x in range(8)]
result = deutsch_jozsa_table(majority, shots=64, seed=2)
zero = deutsch_jozsa_table([0] * 8, shots=64, seed=2)

assert sum(majority) == 4
assert result["answer"] == "balanced" and "000" not in result["counts"]
assert zero["answer"] == "constant" and zero["counts"] == {"000": 64}
print("majority is", result["answer"], "; zero function is", zero["answer"])
