"""QUBO and Ising models with constraint-preserving conversion (V2-139, COM-003, GL-012, GL-013).

Energy convention: E(x) = x^T Q x + offset with x in {0,1}^n and Q upper triangular
(diagonal terms are linear coefficients because x_i^2 = x_i). Minimisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..errors import ResourceLimitExceeded, ValidationError

if TYPE_CHECKING:  # pragma: no cover
    from .ir import ProblemIR

MAX_EXACT_QUBO_VARS = 24


@dataclass
class QUBO:
    """Quadratic unconstrained binary optimisation model."""

    Q: np.ndarray
    offset: float = 0.0
    names: list[str] = field(default_factory=list)
    original_names: list[str] = field(default_factory=list)  # decision variables (rest are slack bits)
    penalty: float = 0.0
    sense_sign: float = 1.0  # +1 if original problem was minimisation, -1 for maximisation

    def __post_init__(self) -> None:
        Q = np.asarray(self.Q, dtype=float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1] or not np.isfinite(Q).all() or not math.isfinite(self.offset):
            raise ValidationError("Q must be a finite square matrix with finite offset")
        self.Q = np.triu(Q) + np.triu(Q.T, 1)  # fold lower triangle into the upper one
        if not self.names:
            self.names = [f"x{i}" for i in range(Q.shape[0])]
        if not self.original_names:
            self.original_names = list(self.names)

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    @classmethod
    def from_dict(cls, terms: Mapping[tuple[int, int], float], n: int | None = None, offset: float = 0.0) -> "QUBO":
        n = n if n is not None else (max(max(k) for k in terms) + 1 if terms else 0)
        Q = np.zeros((n, n))
        for (i, j), v in terms.items():
            a, b = (i, j) if i <= j else (j, i)
            Q[a, b] += v
        return cls(Q, offset)

    def energy(self, x: Sequence[int] | np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(x @ self.Q @ x + self.offset)

    def energies(self, X: np.ndarray) -> np.ndarray:
        """Vectorised energies for a (m, n) array of bit rows."""
        X = np.asarray(X, dtype=float)
        return np.einsum("ij,jk,ik->i", X, self.Q, X) + self.offset

    def to_ising(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (h, J, offset) with x = (1 - z)/2, E = sum h_i z_i + sum_{i<j} J_ij z_i z_j + offset."""
        n = self.n
        h = np.zeros(n)
        J = np.zeros((n, n))
        off = self.offset
        for i in range(n):
            q = self.Q[i, i]
            off += q / 2
            h[i] -= q / 2
            for j in range(i + 1, n):
                q = self.Q[i, j]
                if q == 0:
                    continue
                off += q / 4
                h[i] -= q / 4
                h[j] -= q / 4
                J[i, j] += q / 4
        return h, J, off

    def to_pauli_sum(self):
        """Ising Hamiltonian as a :class:`sansqrit.quantum.observables.PauliSum` (qubit i = variable i)."""
        from ..quantum.observables import PauliSum
        h, J, off = self.to_ising()
        n = self.n
        terms: dict[str, float] = {}
        if off:
            terms["I" * n] = off
        for i in range(n):
            if h[i]:
                s = ["I"] * n; s[n - 1 - i] = "Z"
                terms["".join(s)] = terms.get("".join(s), 0.0) + h[i]
            for j in range(i + 1, n):
                if J[i, j]:
                    s = ["I"] * n; s[n - 1 - i] = "Z"; s[n - 1 - j] = "Z"
                    terms["".join(s)] = terms.get("".join(s), 0.0) + J[i, j]
        return PauliSum.from_dict(terms, n_qubits=n)

    def brute_force(self, *, max_vars: int = MAX_EXACT_QUBO_VARS) -> tuple[np.ndarray, float]:
        """Exact minimum by enumeration (refuses above ``max_vars`` instead of hanging)."""
        n = self.n
        if n > max_vars:
            raise ResourceLimitExceeded(f"exact QUBO enumeration needs 2^{n} states (limit 2^{max_vars})",
                                        details={"variables": n, "alternatives": ["simulated_annealing", "highs (original problem)"]})
        best_x, best_e = None, math.inf
        chunk = 1 << min(n, 16)
        idx_bits = np.arange(n)
        for start in range(0, 1 << n, chunk):
            ints = np.arange(start, min(start + chunk, 1 << n))
            X = ((ints[:, None] >> idx_bits) & 1).astype(float)
            e = self.energies(X)
            k = int(np.argmin(e))
            if e[k] < best_e - 1e-12:
                best_e, best_x = float(e[k]), X[k].astype(int)
        return best_x, best_e  # type: ignore[return-value]

    def decode(self, x: Sequence[int]) -> dict[str, float]:
        """Map a bit vector back to the original decision variables (slack bits dropped)."""
        values = {name: float(x[i]) for i, name in enumerate(self.names)}
        return {k: values[k] for k in self.original_names}

    def to_dict(self) -> dict[str, Any]:
        return {"Q": self.Q.tolist(), "offset": self.offset, "names": self.names,
                "original_names": self.original_names, "penalty": self.penalty}


def problem_to_qubo(problem: "ProblemIR", *, penalty: float | None = None, slack: bool = True) -> QUBO:
    """Convert a binary ProblemIR (linear constraints, linear/quadratic objective) to a QUBO.

    Equality constraints become P*(a.x - b)^2. Inequalities a.x <= b get binary slack
    bits s with a.x + sum 2^k s_k == b (integer coefficients required). Soft
    constraints are added with their own weight instead of the hard penalty. If
    ``penalty`` is None it is calibrated as 1 + sum |objective coefficients|, which
    guarantees any constraint violation costs more than the whole objective range.
    """
    from .ir import BINARY
    if not problem.is_binary():
        bad = [v.name for v in problem.variables.values() if v.vtype != BINARY][:5]
        raise ValidationError(f"QUBO conversion needs binary variables; non-binary: {bad}",
                              remediation="Binary-encode integer variables or solve the original problem with HiGHS.")
    sign = 1.0 if problem.sense == "min" else -1.0
    names = list(problem.names)
    if penalty is None:
        penalty = 1.0 + sum(abs(c) for c in problem.linear.values()) + sum(abs(c) for c in problem.quadratic.values())
    # collect constraint rows with slack variables
    rows: list[tuple[dict[str, float], float, float]] = []  # (coeffs, rhs, weight)
    for con in problem.constraints:
        coeffs = dict(con.coeffs)
        rhs = con.rhs
        weight = penalty if con.hard else con.weight
        if con.sense in {"<=", ">="}:
            if con.sense == ">=":
                coeffs = {k: -v for k, v in coeffs.items()}
                rhs = -rhs
            lo = sum(min(0.0, v) for v in coeffs.values())
            span = rhs - lo
            if span < -1e-9:
                raise ValidationError(f"constraint {con.name!r} cannot be satisfied by any binary assignment")
            if not slack:
                raise ValidationError(f"inequality {con.name!r} needs slack bits; call with slack=True")
            if any(abs(v - round(v)) > 1e-9 for v in coeffs.values()) or abs(rhs - round(rhs)) > 1e-9:
                raise ValidationError(f"inequality {con.name!r} needs integer coefficients for slack encoding")
            span_i = int(round(span))
            if span_i > 0:
                nbits = int(math.floor(math.log2(span_i))) + 1
                remaining = span_i
                for k in range(nbits):
                    w = min(1 << k, remaining - ((1 << k) - 1) if k == nbits - 1 else 1 << k)
                    if k == nbits - 1:
                        w = span_i - ((1 << k) - 1)
                    sname = f"_slack_{con.name}_{k}"
                    if sname in names:raise ValidationError("duplicate slack name")
                    names.append(sname)
                    coeffs[sname] = float(w)
                    remaining -= w
        rows.append((coeffs, rhs, weight))
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    if n>4096:raise ResourceLimitExceeded("dense QUBO allocation budget; use original MILP")
    Q = np.zeros((n, n))
    offset = sign * problem.constant
    for v, c in problem.linear.items():
        Q[idx[v], idx[v]] += sign * c
    for (a, b), c in problem.quadratic.items():
        i, j = sorted((idx[a], idx[b]))
        Q[i, j] += sign * c
    for coeffs, rhs, weight in rows:
        items = [(idx[k], v) for k, v in coeffs.items()]
        # weight * (sum a_i x_i - rhs)^2
        offset += weight * rhs * rhs
        for i, ai in items:
            Q[i, i] += weight * (ai * ai - 2 * rhs * ai)
        for p in range(len(items)):
            for q in range(p + 1, len(items)):
                (i, ai), (j, aj) = items[p], items[q]
                a, b = (i, j) if i <= j else (j, i)
                Q[a, b] += weight * 2 * ai * aj
    return QUBO(Q, offset, names, list(problem.names), float(penalty), sign)


def maxcut_qubo(n_nodes: int, edges: Sequence[tuple[int, int] | tuple[int, int, float]]) -> QUBO:
    """MaxCut as a minimisation QUBO: E = -cut(x)."""
    Q = np.zeros((n_nodes, n_nodes))
    for e in edges:
        a, b = int(e[0]), int(e[1])
        w = float(e[2]) if len(e) > 2 else 1.0
        if a == b:
            raise ValidationError("self loops are not allowed in MaxCut")
        i, j = sorted((a, b))
        Q[i, i] -= w
        Q[j, j] -= w
        Q[i, j] += 2 * w
    return QUBO(Q, 0.0, [f"x{i}" for i in range(n_nodes)])
