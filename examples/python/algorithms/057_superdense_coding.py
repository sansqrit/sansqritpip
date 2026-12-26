"""Superdense coding sends two bits with one qubit.

All four messages are decoded from measurement samples of the shared Bell pair.
"""
from sansqrit.quantum.textbook import superdense_coding

sent = [(0, 0), (0, 1), (1, 0), (1, 1)]
received = [superdense_coding(b1, b0, shots=20, seed=57).answer for b1, b0 in sent]

assert received == sent
print("received:", received)
