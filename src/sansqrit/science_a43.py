"""Four small scientific workloads, each with a classical reference, stated assumptions and its cost.

    model_report(qubo)                    # QUBO and Ising: exact optimum, resources, truncation error (AR-176, AR-177)
    schwinger_study(sites=4)              # lattice gauge theory by Trotter circuits against the matrix exponential (AR-293)
    robust_pulse_study()                  # optimised X pulse against a square pulse over a range of detunings (AR-298)
    sensing_study(qubits=4)               # phase sensing: entangled against single probes, with dephasing (AR-301)

All are ideal or simple noise models on a few qubits; none describes a particular device.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from .control_a9 import pulse_gradient
from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .problem.qubo import MAX_EXACT_QUBO_VARS, QUBO
from .quantum.circuit_ir import CircuitIR

__all__ = ["ising_energy", "ising_to_qubo", "model_report", "robust_pulse_study", "schwinger_circuit", "schwinger_hamiltonian",
           "schwinger_study", "sensing_study", "truncate_qubo"]

_X = np.array([[0, 1], [1, 0]], complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1.0, -1.0]).astype(complex)


# ---------------------------------------------------------------- QUBO and Ising
def ising_energy(h: Sequence[float], J: np.ndarray, offset: float, z: Sequence[int]) -> float:
    """sum h_i z_i + sum_{i<j} J_ij z_i z_j + offset with every z_i = +1 or -1."""
    z = np.asarray(z, float)
    if z.shape != (len(h),) or not np.all(np.abs(z) == 1):
        raise ValidationError("every spin is +1 or -1, one for each variable")
    return float(np.dot(h, z) + z @ np.triu(J, 1) @ z + offset)


def ising_to_qubo(h: Sequence[float], J: np.ndarray, offset: float = 0.0) -> QUBO:
    """The inverse of ``QUBO.to_ising`` (z = 1 - 2x). J is read above the diagonal; anything below it is refused."""
    h, J = np.asarray(h, float), np.asarray(J, float)
    n = len(h)
    if h.ndim != 1 or J.shape != (n, n) or not np.isfinite(h).all() or not np.isfinite(J).all() or np.any(np.tril(J)):
        raise ValidationError("h is a vector and J a matching upper triangular matrix")
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = -2 * h[i] - 2 * (J[i].sum() + J[:, i].sum())
        Q[i, i + 1:] = 4 * J[i, i + 1:]
    return QUBO(Q, offset + h.sum() + J.sum())


def truncate_qubo(q: QUBO, bits: int) -> tuple[QUBO, float]:
    """Round the coefficients to ``bits`` bits of the largest one. The second value bounds the change of any energy."""
    if type(bits) is not int or not 2 <= bits <= 52:
        raise ValidationError("bits lies between 2 and 52")
    top = float(np.abs(q.Q).max()) if q.n else 0.0
    step = top / (2 ** (bits - 1) - 1) if top else 1.0
    rounded = np.round(q.Q / step) * step
    return QUBO(rounded, q.offset, list(q.names)), float(np.abs(rounded - q.Q).sum())


def model_report(q: QUBO, *, bits: int | None = None, max_variables: int = 2000) -> dict[str, Any]:
    """Size, resources and, up to the exact limit, the optimum checked in both forms."""
    if not isinstance(q, QUBO):
        raise ValidationError("a QUBO is needed")
    if q.n > max_variables:
        raise ResourceLimitExceeded(f"at most {max_variables} variables")
    h, J, offset = q.to_ising()
    pairs = int(np.count_nonzero(J))
    out: dict[str, Any] = {"variables": q.n, "quadratic_terms": pairs, "linear_fields": int(np.count_nonzero(h)),
                           "qaoa_qubits": q.n, "qaoa_two_qubit_gates_per_layer": pairs,
                           "statevector_bytes": 16 * 2 ** q.n, "exact_limit_variables": MAX_EXACT_QUBO_VARS, "optimum": None}
    if bits is not None:
        rounded, bound = truncate_qubo(q, bits)
        out["truncation"] = {"bits": bits, "energy_error_bound": bound, "model": rounded}
    if 0 < q.n <= MAX_EXACT_QUBO_VARS:
        start = time.perf_counter()
        x, energy = q.brute_force()
        spins = 1 - 2 * np.asarray(x)
        if not math.isclose(ising_energy(h, J, offset, spins), energy, abs_tol=1e-7 * max(1.0, abs(energy))):
            raise VerificationError("the QUBO and Ising energies of the optimum differ")
        out["optimum"] = {"x": [int(v) for v in x], "energy": float(energy), "seconds": time.perf_counter() - start}
    return out


# ---------------------------------------------------------------- lattice gauge
def _on(sites: int, ops: Mapping[int, np.ndarray]) -> np.ndarray:
    out = np.eye(1)
    for k in reversed(range(sites)):  # qubit 0 is the lowest bit
        out = np.kron(out, ops.get(k, np.eye(2)))
    return out


def _schwinger_terms(sites: int, hopping: float, mass: float, coupling: float):
    """H = sum hopping/2 (XX + YY) + mass/2 sum (-1)^n Z_n + coupling sum L_n^2 with L_n = sum_{k<=n} (Z_k + (-1)^k)/2."""
    if type(sites) is not int or not 2 <= sites <= 10 or not all(map(math.isfinite, (hopping, mass, coupling))):
        raise ValidationError("sites lies between 2 and 10 and the couplings are finite")
    z = [mass / 2 * (-1) ** n for n in range(sites)]
    zz: dict[tuple[int, int], float] = {}
    constant = 0.0
    for n in range(sites - 1):
        background = sum((-1) ** k for k in range(n + 1)) / 2
        constant += coupling * (background ** 2 + (n + 1) / 4)
        for k in range(n + 1):
            z[k] += coupling * background
            for other in range(k + 1, n + 1):
                zz[k, other] = zz.get((k, other), 0.0) + coupling / 2
    return z, zz, constant


def schwinger_hamiltonian(sites: int, *, hopping: float = 1.0, mass: float = 0.5, coupling: float = 0.5) -> np.ndarray:
    """The lattice Schwinger model with open ends and the gauge field solved away (Gauss law, no background field)."""
    z, zz, constant = _schwinger_terms(sites, hopping, mass, coupling)
    H = constant * np.eye(2 ** sites, dtype=complex)
    for n in range(sites - 1):
        H += hopping / 2 * (_on(sites, {n: _X, n + 1: _X}) + _on(sites, {n: _Y, n + 1: _Y}))
    for n, a in enumerate(z):
        H += a * _on(sites, {n: _Z})
    for (a, b), c in zz.items():
        H += c * _on(sites, {a: _Z, b: _Z})
    return H


def schwinger_circuit(sites: int, time_: float, steps: int, *, hopping: float = 1.0, mass: float = 0.5, coupling: float = 0.5) -> CircuitIR:
    """Second-order Trotter circuit from the state with the odd sites filled (the bare vacuum)."""
    z, zz, constant = _schwinger_terms(sites, hopping, mass, coupling)
    if type(steps) is not int or not 1 <= steps <= 10_000 or not math.isfinite(time_):
        raise ValidationError("steps lies between 1 and 10,000 and the time is finite")
    c = CircuitIR(sites)
    for n in range(1, sites, 2):
        c.x(n)
    dt = time_ / steps
    bonds = [n for n in range(sites - 1) if n % 2 == 0], [n for n in range(sites - 1) if n % 2 == 1]

    def diagonal(part: float) -> None:
        for n, a in enumerate(z):
            c.rz(2 * a * part, n)
        for (a, b), w in zz.items():
            c.append("RZZ", [a, b], [2 * w * part])

    def hop(group, part: float) -> None:
        for n in group:
            c.append("RXX", [n, n + 1], [hopping * part])
            c.append("RYY", [n, n + 1], [hopping * part])

    for _ in range(steps):
        diagonal(dt / 2)
        hop(bonds[0], dt / 2)
        hop(bonds[1], dt)
        hop(bonds[0], dt / 2)
        diagonal(dt / 2)
    c.global_phase = -constant * time_
    return c


def schwinger_study(sites: int = 4, *, time_: float = 1.0, steps: Sequence[int] = (2, 4, 8, 16), **couplings: float) -> dict[str, Any]:
    """Particle density after ``time_``: Trotter circuits against the exact matrix exponential."""
    H = schwinger_hamiltonian(sites, **couplings)
    start_state = np.zeros(2 ** sites, complex)
    start_state[sum(1 << n for n in range(1, sites, 2))] = 1
    t0 = time.perf_counter()
    exact = expm(-1j * H * time_) @ start_state
    exact_seconds = time.perf_counter() - t0
    bare = [1 - 2 * (n % 2) for n in range(sites)]

    def density(state) -> float:
        p = np.abs(state) ** 2
        index = np.arange(p.size)
        return float(sum((1 - p @ (1 - 2 * ((index >> n) & 1)) * bare[n]) / 2 for n in range(sites)) / sites)

    rows = []
    for k in steps:
        circuit = schwinger_circuit(sites, time_, k, **couplings)
        state = circuit.statevector()
        rows.append({"steps": k, "gates": len(circuit), "state_error": float(np.linalg.norm(state - exact)), "particle_density": density(state)})
    return {"qubits": sites, "exact_particle_density": density(exact), "exact_seconds": exact_seconds, "trotter": rows,
            "assumptions": ["open boundaries, no background field", "no noise", "classical reference: dense matrix exponential"]}


# ---------------------------------------------------------------- control
def robust_pulse_study(*, detunings: Sequence[float] = (-0.2, -0.1, 0.0, 0.1, 0.2), duration: float = 6.0, steps: int = 12,
                       bound: float = 2.0, maxiter: int = 200, seed: int = 0) -> dict[str, Any]:
    """An X gate on a qubit whose frequency is off by an unknown amount: optimised two-axis pulse against a square pulse."""
    detunings = [float(d) for d in detunings]
    if not 1 <= len(detunings) <= 21 or not all(map(math.isfinite, detunings)) or type(steps) is not int or not 2 <= steps <= 64:
        raise ValidationError("1 to 21 finite detunings and 2 to 64 steps")
    if not duration > 0 or not bound > 0 or math.pi / duration > bound:
        raise ValidationError("the square pulse pi / duration must stay below the bound")
    dt = duration / steps
    controls = [_X / 2, _Y / 2]
    square = np.zeros((steps, 2))
    square[:, 0] = math.pi / duration
    evaluations = 0

    def cost(flat: np.ndarray):
        nonlocal evaluations
        value, gradient = 0.0, np.zeros((steps, 2))
        for d in detunings:
            loss, g, _ = pulse_gradient(d * _Z / 2, controls, flat.reshape(steps, 2), dt, _X)
            value += loss / len(detunings)
            gradient += g / len(detunings)
            evaluations += 1
        return value, gradient.ravel()

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    first = np.clip(square + rng.normal(0, 0.3, square.shape), -bound, bound).ravel()
    best = minimize(cost, first, jac=True, method="L-BFGS-B", bounds=[(-bound, bound)] * first.size, options={"maxiter": maxiter})

    def infidelities(amplitudes):
        return [pulse_gradient(d * _Z / 2, controls, amplitudes, dt, _X)[0] for d in detunings]

    optimised = best.x.reshape(steps, 2)
    a, b = infidelities(square), infidelities(optimised)
    return {"detunings": detunings, "square_mean_infidelity": float(np.mean(a)), "optimised_mean_infidelity": float(np.mean(b)),
            "square_worst": float(max(a)), "optimised_worst": float(max(b)), "amplitudes": optimised.tolist(), "dt": dt,
            "evaluations": evaluations, "seconds": time.perf_counter() - start,
            "assumptions": ["a two-level system, no decay or leakage", "piecewise constant amplitudes without rise time", "baseline: square pulse of area pi"]}


# ---------------------------------------------------------------- sensing
def _fisher(rho: np.ndarray, generator: np.ndarray) -> float:
    values, vectors = np.linalg.eigh(rho)
    g = vectors.conj().T @ generator @ vectors
    total = values[:, None] + values[None]
    weight = np.where(total > 1e-12, (values[:, None] - values[None]) ** 2 / np.where(total > 1e-12, total, 1), 0)
    return float(2 * np.sum(weight * np.abs(g) ** 2))


def sensing_study(qubits: int = 4, *, dephasing: float = 0.0, phase: float = 0.3, shots: int = 2000, repeats: int = 200,
                  seed: int = 0) -> dict[str, Any]:
    """Estimate a phase that rotates every qubit. Quantum Fisher information of single probes and of a GHZ state after
    independent dephasing, and a seeded parity experiment with the GHZ state."""
    if type(qubits) is not int or not 1 <= qubits <= 8 or not 0 <= dephasing <= 0.5:
        raise ValidationError("1 to 8 qubits and a dephasing probability up to one half")
    n = qubits
    visibility = (1 - 2 * dephasing) ** n
    if type(shots) is not int or not 1 <= shots <= 10**7 or type(repeats) is not int or not 2 <= repeats <= 10_000 or not 0 < n * phase < math.pi:
        raise ValidationError("positive shots and repeats, and n * phase between 0 and pi so that the parity fixes the phase")
    index = np.arange(2 ** n)
    generator = np.diag(sum((1 - 2 * ((index >> q) & 1)) for q in range(n)) / 2).astype(complex)

    def dephased(state: np.ndarray) -> np.ndarray:
        rho = np.outer(state, state.conj())
        distance = sum(((index[:, None] ^ index[None]) >> q) & 1 for q in range(n))
        return rho * (1 - 2 * dephasing) ** distance

    plus = np.full(2 ** n, 2 ** (-n / 2), complex)
    ghz = np.zeros(2 ** n, complex)
    ghz[0] = ghz[-1] = 1 / math.sqrt(2)
    single, entangled = _fisher(dephased(plus), generator), _fisher(dephased(ghz), generator)
    rng = np.random.default_rng(seed)
    rmse = None
    if visibility > 0.05:
        even = rng.binomial(shots, (1 + visibility * math.cos(n * phase)) / 2, size=repeats)
        parity = np.clip((2 * even / shots - 1) / visibility, -1, 1)
        rmse = float(np.sqrt(np.mean((np.arccos(parity) / n - phase) ** 2)))
    return {"qubits": n, "dephasing": dephasing, "fisher_single_probes": single, "fisher_ghz": entangled,
            "standard_quantum_limit": float(n), "heisenberg_limit": float(n * n), "ghz_rmse": rmse,
            "ghz_cramer_rao": 1 / math.sqrt(shots * entangled) if entangled > 0 else None, "shots": shots,
            "assumptions": ["ideal preparation and measurement", "independent dephasing of every qubit", "classical reference: the same number of single probes"]}
