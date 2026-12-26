"""A reversible multiply-accumulate circuit from X, CNOT and Toffoli gates.

Every input of |a>|b>|p> is checked to give p + a*b modulo 8 with clean ancillas.
"""
from sansqrit.science_a18 import arithmetic

result = arithmetic(3, "multiply")
circuit = result["circuit"]


def run(bits):
    for gate in circuit:
        if all(bits >> q & 1 for q in gate.qubits[:-1]):
            bits ^= 1 << gate.qubits[-1]
    return bits


for x in range(2**9):
    a, b, p = x & 7, x >> 3 & 7, x >> 6
    assert run(x) == a | b << 3 | ((p + a * b) % 8) << 6  # ancilla bits stay zero

print(result["native_gates"], "gates,", result["clean_ancillas"], "clean ancillas")
