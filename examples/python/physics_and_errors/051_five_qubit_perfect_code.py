"""The five-qubit code is perfect.

Its 16 syndromes are used up exactly by no error and the 15 single-qubit Paulis.
"""
from sansqrit.qec import get_code

code = get_code("five_qubit")
checks = [{int(t[1:]): t[0] for t in s.split()} for s in code.stabilizers]


def syndrome(pauli, qubit):
    return tuple(int(qubit in c and c[qubit] != pauli) for c in checks)


found = {syndrome(p, q) for p in "XYZ" for q in range(5)}
found.add((0, 0, 0, 0))
assert len(found) == 16 == 2 ** (code.n - code.k)
print("distinct syndromes:", len(found))
