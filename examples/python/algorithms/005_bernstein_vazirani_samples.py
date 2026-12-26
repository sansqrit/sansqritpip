"""Bernstein-Vazirani: one query reveals a hidden bit mask.

The secret is decoded from measurement samples of the textbook circuit, not from the input.
"""
from sansqrit.quantum.textbook import bernstein_vazirani

secret = "1011001"
result = bernstein_vazirani(secret, shots=32, seed=4)

assert result.answer == secret
assert result.success_probability == 1.0
assert result.circuit.count_ops()["CNOT"] == secret.count("1")
print("recovered", result.answer, "with one oracle call per shot")
