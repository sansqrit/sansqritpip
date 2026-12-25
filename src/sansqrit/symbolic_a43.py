"""Exact symbolic matrices and expectation values of small circuits, with SymPy (AR-300).

    u = symbolic_unitary(circuit)                      # entries are formulas in the circuit's parameters
    f = symbolic_expectation(circuit, "ZZ")            # <0| U' P U |0>, simplified
    prove_equivalent(a, b)                             # True only when the difference simplifies to zero

Angles that are simple multiples of pi are read as exact; other numbers stay as written. ``prove_equivalent`` returning
False means "not shown": simplification may fail although the circuits are equal. The classical reference is the numerical
matrix (``check_numeric``). Meant for up to 4 qubits, because the formulas grow quickly.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import ParameterExpression

__all__ = ["check_numeric", "prove_equivalent", "symbolic_expectation", "symbolic_unitary"]


def _sympy():
    try:
        import sympy
    except ImportError:
        raise FeatureNotAvailableError("this needs the package sympy") from None
    return sympy


def _angle(value: Any, symbols: dict):
    sp = _sympy()
    if not isinstance(value, ParameterExpression):
        ratio = float(value) / np.pi
        exact = sp.Rational(round(ratio * 48), 48)
        return exact * sp.pi if abs(float(exact) - ratio) < 1e-12 else sp.Float(float(value))

    def walk(d):
        op = d["op"]
        if op == "const":
            return _angle(d["value"], symbols)
        if op == "sym":
            return symbols.setdefault(d["name"], sp.Symbol(d["name"], real=True))
        args = [walk(a) for a in d["args"]]
        if op in ("+", "-", "*", "/", "**"):
            a, b = args
            return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b, "**": lambda: a ** b}[op]()
        return getattr(sp, op)(args[0])

    return walk(value.to_dict())


def _gate(name: str, p: list):
    sp = _sympy()
    i, r = sp.I, 1 / sp.sqrt(2)
    M = sp.Matrix
    fixed = {"I": M.eye(2), "X": M([[0, 1], [1, 0]]), "Y": M([[0, -i], [i, 0]]), "Z": M([[1, 0], [0, -1]]), "H": M([[r, r], [r, -r]]),
             "S": M([[1, 0], [0, i]]), "Sdg": M([[1, 0], [0, -i]]), "T": M([[1, 0], [0, sp.exp(i * sp.pi / 4)]]), "Tdg": M([[1, 0], [0, sp.exp(-i * sp.pi / 4)]])}
    if name in fixed:
        return fixed[name]
    if name in ("Rx", "Ry", "Rz"):
        c, s = sp.cos(p[0] / 2), sp.sin(p[0] / 2)
        return {"Rx": M([[c, -i * s], [-i * s, c]]), "Ry": M([[c, -s], [s, c]]), "Rz": M([[c - i * s, 0], [0, c + i * s]])}[name]
    if name == "Phase":
        return M([[1, 0], [0, sp.exp(i * p[0])]])
    # two qubits: the first listed qubit is the lowest bit of the matrix index
    if name == "CNOT":
        return M([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    if name == "CZ":
        return sp.diag(1, 1, 1, -1)
    if name == "CP":
        return sp.diag(1, 1, 1, sp.exp(i * p[0]))
    if name == "SWAP":
        return M([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    if name == "RZZ":
        a, b = sp.exp(-i * p[0] / 2), sp.exp(i * p[0] / 2)
        return sp.diag(a, b, b, a)
    raise FeatureNotAvailableError(f"the gate {name} has no symbolic form here")


def symbolic_unitary(circuit: CircuitIR, *, max_qubits: int = 4, max_gates: int = 60):
    sp = _sympy()
    if not isinstance(circuit, CircuitIR):
        raise ValidationError("a CircuitIR is needed")
    if circuit.n_qubits > max_qubits or len(circuit) > max_gates:
        raise ResourceLimitExceeded(f"at most {max_qubits} qubits and {max_gates} gates")
    n, symbols = circuit.n_qubits, {}
    u = sp.eye(2 ** n)
    for op in circuit:
        if op.name == "barrier":
            continue
        if not op.is_gate or op.condition is not None:
            raise FeatureNotAvailableError("only circuits of gates have a matrix")
        g = _gate(op.name, [_angle(v, symbols) for v in op.params])
        full = sp.zeros(2 ** n, 2 ** n)
        mask = sum(1 << q for q in op.qubits)
        for column in range(2 ** n):
            local = sum((column >> q & 1) << k for k, q in enumerate(op.qubits))
            for row_local in range(g.rows):
                if g[row_local, local] != 0:
                    row = (column & ~mask) | sum((row_local >> k & 1) << q for k, q in enumerate(op.qubits))
                    full[row, column] = g[row_local, local]
        u = (full * u).applyfunc(sp.expand)
    if circuit.global_phase:
        u = u * sp.exp(sp.I * _angle(circuit.global_phase, symbols))
    return u


def _zero(expression) -> bool:
    sp = _sympy()
    return sp.simplify(sp.expand(expression.rewrite(sp.exp), power_exp=True)) == 0 or sp.simplify(sp.trigsimp(expression)) == 0


def prove_equivalent(a: CircuitIR, b: CircuitIR, *, up_to_phase: bool = True, **limits: int) -> bool:
    sp = _sympy()
    if a.n_qubits != b.n_qubits:
        return False
    u, v = symbolic_unitary(a, **limits), symbolic_unitary(b, **limits)
    if up_to_phase:  # u v' must be a multiple of the identity
        w = u * v.H
        first = w[0, 0]
        return all(_zero(w[i, j] - (first if i == j else 0)) for i in range(w.rows) for j in range(w.cols))
    return all(_zero(x - y) for x, y in zip(u, v))


def symbolic_expectation(circuit: CircuitIR, pauli: str, **limits: int):
    """The expectation of a Pauli string (leftmost letter on the highest qubit) after the circuit, starting from zero."""
    sp = _sympy()
    if len(pauli) != circuit.n_qubits or set(pauli) - set("IXYZ"):
        raise ValidationError("one letter of I, X, Y, Z for each qubit")
    state = symbolic_unitary(circuit, **limits)[:, 0]
    observable = sp.eye(1)
    for letter in pauli:
        observable = sp.Matrix(sp.kronecker_product(observable, _gate(letter, [])))
    value = (state.H * observable * state)[0, 0]
    return sp.simplify(sp.trigsimp(sp.expand(value, complex=True)))


def check_numeric(circuit: CircuitIR, *, samples: int = 5, seed: int = 0, tol: float = 1e-9, **limits: int) -> dict[str, Any]:
    """Compare the formulas with the numerical matrix at random parameter values."""
    sp = _sympy()
    u = symbolic_unitary(circuit, **limits)
    names = sorted(p.name for p in circuit.parameters)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(samples if names else 1):
        values = {name: float(rng.uniform(-3, 3)) for name in names}
        numeric = (circuit.bind(values) if names else circuit).unitary_matrix()
        found = np.array(u.subs({sp.Symbol(k, real=True): v for k, v in values.items()}).evalf(), dtype=complex)
        worst = max(worst, float(np.abs(found - numeric).max()))
    if worst > tol:
        raise VerificationError(f"the formulas differ from the numerical matrix by {worst}")
    return {"largest_difference": worst, "samples": samples if names else 1, "operations": int(sp.count_ops(u))}
