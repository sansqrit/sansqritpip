"""Grover search over four items succeeds with certainty.

With N = 4 and one marked item a single iteration rotates the state exactly onto the answer.
"""
from sansqrit.quantum.textbook import grover_search

for target in range(4):
    result = grover_search(2, target, shots=100, seed=target, iterations=1)
    assert result.answer == target
    assert abs(result.success_probability - 1.0) < 1e-12

print("all four targets found with probability 1")
