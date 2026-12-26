"""QUBO solvers: exact enumeration, simulated annealing and QAOA (register V2-139, GL-012, IND rows' QUBO paths).

The quantum path (QAOA on the statevector simulator) is always run next to an
exact or classical baseline; see :func:`sansqrit.evidence.compare_with_baseline`.
"""
from __future__ import annotations

import math

import numpy as np

from ..errors import ResourceLimitExceeded
from ..problem.qubo import MAX_EXACT_QUBO_VARS, QUBO
from .base import SolveOutcome, timed


@timed
def solve_qubo_exact(q: QUBO, *, max_vars: int = MAX_EXACT_QUBO_VARS) -> SolveOutcome:
    x, e = q.brute_force(max_vars=max_vars)
    return SolveOutcome("exact-enumeration", "optimal", {n: float(v) for n, v in zip(q.names, x)}, e, e)


@timed
def solve_qubo_annealing(q: QUBO, *, sweeps: int = 2000, restarts: int = 8, t_start: float | None = None,
                         t_end: float = 1e-3, seed: int | None = 0) -> SolveOutcome:
    """Single-flip Metropolis simulated annealing with a geometric schedule (classical heuristic)."""
    rng = np.random.default_rng(seed)
    n = q.n
    Q = q.Q
    S = Q + Q.T - np.diag(np.diag(Q))  # symmetric couplings; diagonal holds linear terms
    scale = float(np.max(np.abs(Q))) if n else 1.0
    t0 = t_start if t_start is not None else max(1e-6, 2.0 * scale)
    best_x, best_e = None, math.inf
    for _ in range(max(1, restarts)):
        x = rng.integers(0, 2, n).astype(float)
        e = q.energy(x)
        temps = t0 * (t_end / t0) ** (np.arange(sweeps) / max(1, sweeps - 1))
        for t in temps:
            for i in rng.permutation(n):
                # delta energy for flipping bit i
                d = (1 - 2 * x[i]) * (S[i, i] + (S[i] @ x - S[i, i] * x[i]))
                if d <= 0 or rng.random() < math.exp(-d / t):
                    x[i] = 1 - x[i]
                    e += d
            if e < best_e - 1e-12:
                best_e, best_x = e, x.copy()
    assert best_x is not None
    best_e = q.energy(best_x)
    return SolveOutcome("simulated-annealing", "feasible", {n_: float(v) for n_, v in zip(q.names, best_x)}, best_e,
                        extra={"sweeps": sweeps, "restarts": restarts})


@timed
def solve_qubo_qaoa(q: QUBO, *, p: int = 2, shots: int = 2048, seed: int | None = 0, restarts: int = 3,
                    max_qubits: int = 16) -> SolveOutcome:
    """QAOA on the exact statevector simulator; returns the lowest-energy sampled bitstring."""
    if q.n > max_qubits:
        raise ResourceLimitExceeded(f"QAOA on {q.n} qubits refused (limit {max_qubits} for this path)",
                                    details={"qubits": q.n, "alternatives": ["simulated-annealing", "exact-enumeration"]})
    from ..quantum.variational import qaoa
    ham = q.to_pauli_sum()

    def bit_cost(b: str) -> float:
        bits = [int(ch) for ch in reversed(b)]
        return q.energy(bits)

    res = qaoa(ham, p, shots=shots, seed=seed, restarts=restarts, bit_cost=bit_cost)
    bits = [int(ch) for ch in reversed(res.best_bitstring)]
    return SolveOutcome("qaoa-statevector", "feasible", {n: float(b) for n, b in zip(q.names, bits)},
                        q.energy(bits), extra={"p": p, "shots": shots, "expected_energy": res.expected_cost,
                                               "gammas": res.gammas, "betas": res.betas, "qubits": q.n,
                                               "execution_mode": "simulator"})


QUBO_SOLVERS = {"exact-enumeration": solve_qubo_exact, "simulated-annealing": solve_qubo_annealing,
                "qaoa-statevector": solve_qubo_qaoa}


def solve_qubo(q: QUBO, method: str = "auto", **kwargs) -> SolveOutcome:
    if method == "auto":
        method = "exact-enumeration" if q.n <= 20 else "simulated-annealing"
    if method not in QUBO_SOLVERS:
        raise ValueError(f"unknown QUBO method {method!r}; choose from {sorted(QUBO_SOLVERS)}")
    return QUBO_SOLVERS[method](q, **kwargs)
