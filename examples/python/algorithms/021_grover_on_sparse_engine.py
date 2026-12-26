"""Grover written gate by gate on the QuantumEngine.

A 6-qubit search uses only engine gates; the peak matches the rotation formula.
"""
import math

from sansqrit import QuantumEngine

n, target = 6, 0b101101
# use_lookup=False computes gate matrices instead of loading packaged tables
engine = QuantumEngine.create(n, seed=21, use_lookup=False)
engine.H_all()
rounds = int(math.pi / 4 * math.sqrt(2**n))
for _ in range(rounds):
    zeros = [q for q in range(n) if not target >> q & 1]
    for q in zeros:
        engine.X(q)
    engine.MCZ(*range(n))
    for q in zeros:
        engine.X(q)
    engine.H_all()
    for q in range(n):
        engine.X(q)
    engine.MCZ(*range(n))
    for q in range(n):
        engine.X(q)
    engine.H_all()

p = abs(engine.amplitudes()[target]) ** 2
theta = math.asin(2 ** (-n / 2))
assert abs(p - math.sin((2 * rounds + 1) * theta) ** 2) < 1e-9
print("target probability %.5f after %d rounds" % (p, rounds))
