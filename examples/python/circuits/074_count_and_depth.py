"""Count gates of a QFT and compare with the textbook formula.
An n-qubit QFT uses n Hadamards, n(n-1)/2 controlled phases and n//2 swaps.
"""
from sansqrit.quantum.circuit_ir import qft_circuit

for n in (3, 6, 11):
    counts = qft_circuit(n).count_ops()
    assert counts["H"] == n
    assert counts["CP"] == n * (n - 1) // 2
    assert counts["SWAP"] == n // 2
    assert "SWAP" not in qft_circuit(n, swaps=False).count_ops()
print(qft_circuit(6).count_ops())
