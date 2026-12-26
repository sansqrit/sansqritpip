"""Factor 15 with a quantum order-finding circuit.

Phase estimation on modular multiplication, continued fractions and a gcd give the factors.
"""
from sansqrit.quantum.algorithms_a7 import shor_order_demo

result = shor_order_demo(15, 7, shots=256, seed=42)

assert sorted(result["factors"]) == [3, 5]
assert result["order_candidate"] == 4
assert result["circuit"].n_qubits == 12
print("15 =", result["factors"][0], "x", result["factors"][1], "from order", result["order_candidate"])
