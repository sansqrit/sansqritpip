"""Seeded random circuits for the Alpha 41 tests."""
import random

from sansqrit.quantum.circuit_ir import CircuitIR

GATES = "H X Z S Sdg T Tdg Rz Rx CNOT CZ CNOT CNOT".split()


def random_circuit(n, m, seed, gates=GATES, measure=False):
    r = random.Random(seed)
    c = CircuitIR(n, n)
    for _ in range(m):
        g = r.choice(gates)
        k = {"CNOT": 2, "CZ": 2, "CP": 2, "SWAP": 2, "RZZ": 2, "Toffoli": 3}.get(g, 1)
        if k > n:
            continue
        c.append(g, r.sample(range(n), k), [r.choice([0.3, -0.3, 1.1, 1.5707963267948966])] if g in ("Rz", "Rx", "Ry", "CP", "RZZ") else [])
    if measure:
        for q in range(n):
            c.append("measure", [q], clbits=[q])
    return c
