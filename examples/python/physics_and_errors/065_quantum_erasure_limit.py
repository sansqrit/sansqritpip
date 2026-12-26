"""Where the erasures are decides what can be recovered.

The five-qubit code survives any two lost qubits and no three, as no-cloning requires.
"""
from itertools import combinations
from sansqrit.qec_a14 import erasure_check

two = [erasure_check("five_qubit", pair)["correctable"] for pair in combinations(range(5), 2)]
three = [erasure_check("five_qubit", trio) for trio in combinations(range(5), 3)]
assert all(two) and len(two) == 10
assert not any(r["correctable"] for r in three)
assert all(r["logical_witness"] for r in three)
print("example logical operator:", three[0]["logical_witness"])
