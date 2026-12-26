"""Certify the distance of triangular color codes.

Exhaustive search shows no logical operator below d, and finds one of weight d.
"""
from sansqrit.qec_a22 import certify_distance, color_code

for distance, qubits in ((3, 7), (5, 19)):
    code = color_code(distance)
    assert (code.n, code.k) == (qubits, 1)
    assert certify_distance(code, distance)
    assert not certify_distance(code, distance + 1)
    print(code.parameters()["name"], code.n, code.k, distance)
