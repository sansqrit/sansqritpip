"""Seeded random circuits and matrix comparison shared by the A40 tests."""
import numpy as np

from sansqrit.quantum import CircuitIR

ONE = ["h", "s", "sdg", "x", "y", "z", "sx", "t", "tdg"]
TWO = ["cx", "cz", "swap", "cy", "ch"]
MORE = ["iSWAP", "fSWAP", "DCX", "ECR", "CSX"]
ROT = ["rx", "ry", "rz", "p"]
ROT2 = ["crx", "cry", "crz", "cp", "rxx", "ryy", "rzz"]


def random_circuit(rng, n, depth, params=None, kinds=5):
    """``kinds`` 1..5 opens up: one qubit, two qubits, three qubits, rotations, rotations on two qubits."""
    c = CircuitIR(n)

    def angle():
        if params is None:
            return float(rng.uniform(-7, 7))
        return params[int(rng.integers(len(params)))] * float(rng.integers(1, 4)) + float(rng.integers(8)) * np.pi / 4

    for _ in range(depth):
        k = int(rng.integers(kinds))
        q = [int(x) for x in rng.permutation(n)]
        if k == 0:
            getattr(c, ONE[int(rng.integers(len(ONE)))])(q[0])
        elif k == 1 and n > 1 and params is None and rng.random() < 0.3:
            c.append(MORE[int(rng.integers(len(MORE)))], q[:2])
        elif k == 1 and n > 1:
            getattr(c, TWO[int(rng.integers(len(TWO)))])(q[0], q[1])
        elif k == 2 and n > 2:
            getattr(c, ["ccx", "ccz", "cswap"][int(rng.integers(3))])(*q[:3])
        elif k == 3:
            getattr(c, ROT[int(rng.integers(len(ROT)))])(angle(), q[0])
        elif k == 4 and n > 1:
            getattr(c, ROT2[int(rng.integers(len(ROT2)))])(angle(), q[0], q[1])
    return c


def distance(u, v):
    """Largest difference of two matrices after the best common phase."""
    i = np.unravel_index(abs(v).argmax(), v.shape)
    return float(abs(u - v * (u[i] / v[i])).max())


def cuccaro(n):
    """b += a with a carry out; wires: carry, b0, a0, b1, a1, ..., out."""
    c = CircuitIR(2 * n + 2)
    a, b = [2 + 2 * i for i in range(n)], [1 + 2 * i for i in range(n)]
    prev = 0
    for i in range(n):
        c.cx(a[i], b[i])
        c.cx(a[i], prev)
        c.ccx(prev, b[i], a[i])
        prev = a[i]
    c.cx(prev, 2 * n + 1)
    for i in reversed(range(n)):
        p = a[i - 1] if i else 0
        c.ccx(p, b[i], a[i])
        c.cx(a[i], p)
        c.cx(p, b[i])
    return c


def increments(n):
    """The same sum as ``cuccaro``, made of controlled increments."""
    c = CircuitIR(2 * n + 2)
    b = [1 + 2 * i for i in range(n)] + [2 * n + 1]
    for i, control in [(i, 2 + 2 * i) for i in reversed(range(n))] + [(0, 0)]:
        for k in reversed(range(i + 1, n + 1)):
            c.mcx([control] + b[i:k], b[k])
        c.cx(control, b[i])
    return c
