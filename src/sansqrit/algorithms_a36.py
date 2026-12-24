"""Algorithms for matrices, thermal states and equations, each next to its classical answer and with its price.

    fast_forward(walk, 30, start)            # 30 steps of a random walk with fewer uses of the walk
    gibbs_state(h, beta)                     # thermal state from a circuit
    solve_ode(a, b, x0, time=1)              # a differential equation as one linear system

Every result has ``reference`` (the classical answer), an error, and costs. The sizes are for a simulator: a few qubits. Circuits for general matrices are
made from the full matrix, which costs more than the classical answer; the counts of *uses* are what carries over to large problems.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.polynomial import chebyshev as cheb

from .algorithms_a22 import BlockEncoding, _add, chebyshev_coefficients, gate_cost, qsp_phases, qsvt_circuit, run_state, top_block
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


def _square(a: Any, name: str = "matrix", *, most: int = 32, hermitian: bool = True) -> np.ndarray:
    a = np.asarray(a, complex)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not 1 <= len(a) <= most or not np.isfinite(a).all():
        raise ValidationError(f"{name}: a square table with up to {most} rows is needed")
    if hermitian and not np.allclose(a, a.conj().T, atol=1e-9):
        raise ValidationError(f"{name}: the table must equal its conjugate transpose")
    return a


def _vector(v: Any, n: int) -> np.ndarray:
    v = np.asarray(v, complex).reshape(-1)
    if len(v) != n or not np.isfinite(v).all() or not np.linalg.norm(v):
        raise ValidationError(f"a vector with {n} entries that is not zero is needed")
    return v


def _qubits(a: np.ndarray) -> int:
    n = len(a).bit_length() - 1
    if len(a) != 1 << n or n < 1:
        raise ValidationError("the number of rows must be 2, 4, 8, ...")
    return n


def _density(rho: Any) -> np.ndarray:
    rho = _square(rho, "density matrix")
    if abs(np.trace(rho) - 1) > 1e-8 or np.linalg.eigvalsh(rho)[0] < -1e-9:
        raise ValidationError("a density matrix has trace 1 and no negative eigenvalues")
    return rho


def _trace_distance(a, b) -> float:
    return float(abs(np.linalg.eigvalsh(a - b)).sum() / 2)


def _amplify(amplitude: float) -> dict[str, float]:
    """Rounds of amplitude amplification for a known success amplitude, and the chance after them."""
    angle = math.asin(min(1.0, amplitude))
    k = max(0, round(math.pi / (4 * angle) - 0.5)) if angle > 0 else 0
    return {"rounds": k, "uses": 2 * k + 1, "chance": math.sin((2 * k + 1) * angle) ** 2}


def _transform(a: np.ndarray, coefficients: np.ndarray, *, alpha: float) -> dict[str, Any]:
    """A polynomial of the singular values of a/alpha, read from the simulated circuit. The encoding is one table gate; its CNOT gates are counted once."""
    from .synthesis_a22 import lower_to_cnot, synthesize_unitary
    n, b = _qubits(a), a / alpha
    u, s, vh = np.linalg.svd(b)
    s = np.minimum(s, 1.0)
    rest = np.sqrt(1 - s**2)
    big = np.block([[(u * s) @ vh, (u * rest) @ u.conj().T], [(vh.conj().T * rest) @ vh, -((u * s) @ vh).conj().T]])
    c = CircuitIR(n + 1)
    c.unitary(big, range(n, -1, -1))  # the first qubit of a table gate is the highest bit
    found = qsp_phases(coefficients)
    out = top_block(qsvt_circuit(BlockEncoding(n, 1, alpha, c), found["phases"]), n)
    each = lower_to_cnot(synthesize_unitary(big)[0]).count_ops().get("CNOT", 0)
    uses = found["degree"]
    return {"block": out, "queries": uses, "cost": {"cnots": uses * each + 2 * (uses + 1), "cnots_per_use": each, "qubits": n + 2}}


def _solve(a: np.ndarray, b: np.ndarray, condition: float, precision: float) -> dict[str, Any]:
    """A x = b on the part of the space where singular values are at least |A|/condition, with a polynomial close to 1/x there."""
    power = max(1, math.ceil(condition**2 * math.log(condition / precision)))
    degree = _degree(condition, precision)
    if degree > 400:
        raise ResourceLimitExceeded(f"condition number {condition:.3g} needs a polynomial of degree {degree}; the limit is 400")

    def inverse(x):
        x = np.asarray(x, float)
        safe = np.where(abs(x) < 1e-9, 1, x)
        return np.where(abs(x) < 1e-9, 0, -np.expm1(power * np.log1p(-np.minimum(safe**2, 1 - 1e-16))) / safe)
    c = chebyshev_coefficients(inverse, degree, parity=1)
    scale = 0.9 / float(abs(cheb.chebval(np.linspace(-1, 1, 20 * degree), c)).max())
    alpha = float(np.linalg.norm(a, 2))
    out = _transform(a.conj().T, scale * c, alpha=alpha)
    y, size = out["block"] @ (b / np.linalg.norm(b)), np.linalg.norm(b)
    return {**out, "solution": y * size / (scale * alpha), "success_probability": float(np.linalg.norm(y) ** 2)}


def _degree(condition: float, precision: float) -> int:
    power = max(1, math.ceil(condition**2 * math.log(condition / precision)))
    return 2 * math.ceil(math.sqrt(power * math.log(4 * power / precision)) / 2) * 2 + 1


# ------------------------------------------------------------------ random walks
def fast_forward(walk: Any, steps: int, start: Any, *, precision: float = 1e-3) -> dict[str, Any]:
    """The state after ``steps`` steps of a symmetric random walk with about sqrt(2 steps ln(2/precision)) uses of the walk.

    x^t is a mean of Chebyshev polynomials T_k with binomial weights; those with large k hardly count and are dropped."""
    p = _square(walk, "walk", most=16)
    if (p.real < -1e-12).any() or abs(p.imag).max() > 1e-12 or not np.allclose(p.sum(1), 1) or not 1 <= steps <= 2000 or not 1e-8 <= precision < 0.5:
        raise ValidationError("a symmetric table of chances with rows that sum to 1, up to 2000 steps")
    v = _vector(start, len(p)) / np.linalg.norm(start)
    c = np.zeros(steps + 1)
    for k in range(steps + 1):  # 2^(1-t) binom(t, (t-k)/2)
        if (steps - k) % 2 == 0:
            j = (steps - k) // 2
            c[k] = math.exp(math.lgamma(steps + 1) - math.lgamma(j + 1) - math.lgamma(steps - j + 1) - steps * math.log(2)) * (2 if k else 1)
    tail, degree = 0.0, steps
    while degree > 2 and tail + c[degree] + c[degree - 1] <= precision / 2:
        tail += c[degree] + c[degree - 1]
        degree -= 2
    series = c[:degree + 1]
    scale = 0.99
    out = _transform(p, scale * series, alpha=1.0)
    got, want = out["block"] @ v / scale, np.linalg.matrix_power(p, steps) @ v
    size = float(np.linalg.norm(want))
    return {"state": got, "reference": want, "error": float(np.linalg.norm(got - want)), "uses": out["queries"], "classical_steps": steps, "limit": tail, "success_probability": (scale * float(np.linalg.norm(got))) ** 2,
            "norm": size, "amplification": _amplify(scale * float(np.linalg.norm(got))), "cost": out["cost"]}


def rejection_sampling(have: Any, want: Any, *, seed: int = 0) -> dict[str, Any]:
    """Turn sum sqrt(have_k)|k> into sum sqrt(want_k)|k> with one more qubit that is rotated by the ratio, then amplified.

    Uses of the first state grow as sqrt(max want/have); classical rejection needs max want/have draws."""
    from .synthesis_a22 import prepare_state
    a, b = (np.asarray(x, float).reshape(-1) for x in (have, want))
    n = _qubits(np.eye(len(a)))
    if n > 6 or len(a) != len(b) or (a <= 0).any() or (b < 0).any() or abs(a.sum() - 1) > 1e-9 or abs(b.sum() - 1) > 1e-9:
        raise ValidationError("two distributions over 2 to 64 values; the first without zeros")
    worst = float((b / a).max())
    ratio = np.sqrt(b / a / worst)
    c = CircuitIR(n + 1)
    _add(c, prepare_state(np.sqrt(a))[0])
    table = np.zeros((2 * len(a),) * 2)
    for k, r in enumerate(ratio):  # top qubit is 0 with amplitude r
        s = math.sqrt(max(0.0, 1 - r * r))
        table[np.ix_([k, k + len(a)], [k, k + len(a)])] = [[r, -s], [s, r]]
    from .synthesis_a22 import synthesize_unitary
    _add(c, synthesize_unitary(table)[0])
    amplify = _amplify(1 / math.sqrt(worst))
    whole, back = CircuitIR(n + 1), c.inverse()
    _add(whole, c)
    for _ in range(amplify["rounds"]):
        whole.z(n)
        whole.global_phase += math.pi  # good is 0 on the top qubit; -Z marks it
        _add(whole, back)
        for q in range(n + 1):
            whole.x(q)
        whole.append("CZ" if n == 1 else "MCZ", range(n + 1))
        for q in range(n + 1):
            whole.x(q)
        whole.global_phase += math.pi
        _add(whole, c)
    state = run_state(whole)[:len(a)]
    chance = float(np.linalg.norm(state) ** 2)
    got = abs(state) ** 2 / chance
    rng, tries, found = np.random.default_rng(seed), 0, 0
    while found < 2000:  # classical rejection as the baseline
        k = rng.choice(len(a), 4000, p=a)
        good = rng.random(4000) < (b / a / worst)[k]
        tries, found = tries + 4000, found + int(good.sum())
    return {"distribution": got, "reference": b, "error": float(abs(got - b).sum() / 2), "uses": amplify["uses"], "success_probability": chance, "predicted_probability": amplify["chance"], "classical_draws": tries / found, "ratio": worst, "cost": gate_cost(whole)}


# ------------------------------------------------------------------ thermal states
def gibbs_state(hamiltonian: Any, beta: float, *, precision: float = 1e-3) -> dict[str, Any]:
    """exp(-beta H)/Z from half of a maximally entangled state and the polynomial for exp(-beta (H - lowest)/2).

    The success chance is Z/dimension relative to the lowest energy; it becomes small for low temperatures and large systems, and amplification pays its
    square root. ``partition_function`` comes from that chance."""
    h = _square(hamiltonian, "Hamiltonian", most=8)
    n = _qubits(h)
    if not 0 <= beta <= 50 or not 1e-8 <= precision < 0.5:
        raise ValidationError("beta from 0 to 50")
    energies, vectors = np.linalg.eigh(h)
    low, width = float(energies[0]), max(float(energies[-1] - energies[0]), 1e-12)
    # with y = sqrt((H - low)/width) the wanted function exp(-beta width y^2 / 2) is even and needs few powers
    root = (vectors * np.sqrt(np.maximum(energies - low, 0) / width)) @ vectors.conj().T
    f, degree = (lambda x: np.exp(-beta * width * np.asarray(x) ** 2 / 2)), 2
    while True:
        c = chebyshev_coefficients(f, degree, parity=0)
        grid = np.linspace(0, 1, 400)
        if abs(cheb.chebval(grid, c) - f(grid)).max() < precision / 4 or degree >= 200:
            break
        degree += 2
    scale = 0.99 / max(1.0, float(abs(cheb.chebval(np.linspace(-1, 1, 1000), c)).max()))
    out = _transform(root, scale * c, alpha=1.0) if beta * width > 1e-9 else {"block": np.eye(len(h)) * scale, "queries": 0, "cost": {}}
    # the other half of the pairs carries the transpose; tracing it out leaves K K*/dimension
    k = out["block"]
    rho = k @ k.conj().T / len(h)
    chance = float(np.trace(rho).real)
    rho /= chance
    weights = np.exp(-beta * (energies - low))
    want = (vectors * (weights / weights.sum())) @ vectors.conj().T
    return {"state": rho, "reference": want, "error": _trace_distance(rho, want), "energy": float(np.trace(rho @ h).real), "reference_energy": float(energies @ weights / weights.sum()),
            "success_probability": chance, "amplification": _amplify(math.sqrt(chance)), "log_partition_function": math.log(chance / scale**2 * len(h)) - beta * low, "reference_log_partition_function": math.log(weights.sum()) - beta * low,
            "uses": out["queries"], "qubits": 2 * n + 2, "cost": out["cost"]}


def quantum_metropolis(hamiltonian: Any, beta: float, *, bits: int = 4, moves: int = 400, seed: int = 0, most_undo: int = 60) -> dict[str, Any]:
    """Metropolis sampling on energy states: random gate, phase estimation, accept or undo.

    The state is never copied. An energy is read with ``bits`` bits; after a refused move the old state is recovered by measuring back and forth. The state
    vector holds the system, both energy registers and the accept qubit. The rounding of energies shifts the result, which ``grid_energy`` shows."""
    h = _square(hamiltonian, "Hamiltonian", most=8)
    n, m = _qubits(h), 1 << bits
    if not 2 <= bits <= 6 or not 0 <= beta <= 50 or not 10 <= moves <= 100_000:
        raise ResourceLimitExceeded("2 to 6 bits and up to 100000 moves")
    e, u = np.linalg.eigh(h)
    d, low, width = len(h), float(e[0]), max(float(e[-1] - e[0]), 1e-12)
    side = 1.5 / m  # room at both ends, so that readings do not wrap around from the lowest to the highest energy
    x = side + (e - low) / width * (1 - 2 * side)
    j = np.arange(m)
    # amplitude of reading r for phase x: phase estimation, written in the energy basis
    # a register that starts in a sine-shaped state instead of an even one makes readings far off rare
    window = np.sin(np.pi * (j + 0.5) / m) * math.sqrt(2 / m)
    shift = window - np.eye(m)[0]
    first = np.eye(m) - 2 * np.outer(shift, shift) / (shift @ shift)  # a reflection that takes 0 to this state
    amp = np.array([[(window * np.exp(2j * np.pi * j * (xi - r / m))).sum() / math.sqrt(m) for r in range(m)] for xi in x])
    level = low + (j / m - side) / (1 - 2 * side) * width
    rng = np.random.default_rng(seed)

    fourier, turn = np.exp(2j * np.pi * np.outer(j, j) / m) / math.sqrt(m), np.exp(2j * np.pi * np.outer(x, j))

    def estimate(s, back=False):  # last axis: register, first axis: energy state
        w = turn if s.ndim == 2 else turn[:, None, :]
        return (s @ fourier * w.conj()) @ first if back else (s @ first * w) @ fourier.conj()

    from .quantum.matrices import gate_matrix
    gates = []
    for q in range(n):
        for g in ("X", "H", "S"):
            table = np.kron(np.kron(np.eye(1 << (n - q - 1)), gate_matrix(g, [], 1)), np.eye(1 << q))
            gates.append(u.conj().T @ table @ u)
    gates += [g.conj().T for g in gates]
    weigh = lambda s: float((abs(s) ** 2).sum())
    swap = lambda s: np.swapaxes(s, 1, 2)
    state = np.zeros((d, m), complex)  # the lowest state, with its energy read into the first register
    state[0, 0] = 1
    state = estimate(state)
    old = int(rng.choice(m, p=(w := (abs(state) ** 2).sum(0)) / w.sum()))
    psi = state[:, old] / np.linalg.norm(state[:, old])
    energy, accepted, undone, lost, estimates = [], 0, [], 0, 1
    for _ in range(moves):
        g = gates[int(rng.integers(len(gates)))]
        ratio = np.sqrt(np.minimum(1.0, np.exp(-beta * (level - level[old]))))
        stay = np.sqrt(1 - ratio**2)

        def forward(s):  # (system, first register, second register) with the accept qubit in 0: undo the first estimate, gate, second estimate, rotate
            s = swap(estimate(swap(s), back=True))
            s = estimate(np.tensordot(g, s, axes=(1, 0)))
            return s * stay, s * ratio

        def backward(no, yes):  # all of the inverse: parts with the accept qubit in 0 and in 1
            parts = []
            for s in (no * stay + yes * ratio, yes * stay - no * ratio):
                s = np.tensordot(g.conj().T, estimate(s, back=True), axes=(1, 0))
                parts.append(swap(estimate(swap(s))))
            return parts
        start = np.zeros((d, m, m), complex)
        start[:, old, 0] = psi
        no, yes = forward(start)
        estimates += 2
        chance = weigh(yes)
        if rng.random() < chance:
            s, accepted = yes, accepted + 1
        else:
            no, yes, tries, s = no / math.sqrt(1 - chance), 0 * yes, 0, None
            while True:  # is everything as before the move? if not, ask for acceptance again, whatever comes out, and repeat
                tries += 1
                b0, b1 = backward(no, yes)
                estimates += 2
                same = b0[:, old, 0].copy()
                keep = float(np.linalg.norm(same) ** 2)
                if rng.random() < keep:
                    psi = same / math.sqrt(keep)
                    break
                b0[:, old, 0] = 0
                n0, y0 = forward(b0)
                # with the accept qubit in 1 the rotation has the other sign
                z = swap(estimate(swap(b1), back=True))
                z = estimate(np.tensordot(g, z, axes=(1, 0)))
                no, yes = n0 - z * ratio, y0 + z * stay
                estimates += 2
                size = weigh(no) + weigh(yes)
                part = weigh(yes) / size
                pick = rng.random() < part
                no, yes = (0 * no, yes / math.sqrt(part * size)) if pick else (no / math.sqrt((1 - part) * size), 0 * yes)
                if tries >= most_undo:
                    s, lost = yes if pick else no, lost + 1
                    break
            undone.append(tries)
        if s is not None:  # read the second register, which takes the place of the first; the first one is given up
            old = int(rng.choice(m, p=(w := (abs(s) ** 2).sum((0, 1))) / w.sum()))
            s = s[:, :, old]
            other = int(rng.choice(m, p=(w := (abs(s) ** 2).sum(0)) / w.sum()))
            psi = s[:, other] / np.linalg.norm(s[:, other])
        energy.append(float(abs(psi) ** 2 @ e))
    uses = estimates * (m - 1)
    kept = np.array(energy[len(energy) // 10:])
    parts = np.array([b.mean() for b in np.array_split(kept, 20)])  # blocks, because neighbours are alike
    weights = np.exp(-beta * (e - low))
    grid = np.exp(-beta * np.array([(abs(a) ** 2) @ (level - low) for a in amp]))
    return {"energy": float(kept.mean()), "standard_error": float(parts.std(ddof=1) / math.sqrt(20)), "reference": float(e @ weights / weights.sum()), "grid_energy": float(e @ grid / grid.sum()), "accepted": accepted / moves,
            "undo_rounds": float(np.mean(undone)) if undone else 0.0, "lost": lost, "moves": moves, "evolution_uses": uses, "estimates": estimates, "bits": bits}


# ------------------------------------------------------------------ equations
def solve_ode(a: Any, b: Any, start: Any, *, time: float, steps: int = 4, hold: int = 0, precision: float = 0.01) -> dict[str, Any]:
    """dx/dt = A x + b as one linear system over all times: rows of the trapezoidal rule, then ``hold`` copies of the last value to make it likely.

    ``step_error`` is the error of the time steps alone, ``error`` includes the quantum solution of the system."""
    a = _square(a, "A", most=4, hermitian=False)
    n = len(a)
    b, x0 = np.asarray(b, complex).reshape(-1), np.asarray(start, complex).reshape(-1)
    size = n * (steps + hold + 1)
    if len(b) != n or len(x0) != n or not time > 0 or steps < 1 or hold < 0:
        raise ValidationError("A, b and start must have the same size, and the time must be positive")
    if size > 32 or size & (size - 1):
        raise ResourceLimitExceeded("size times (steps + hold + 1) has to be 2, 4, 8, 16 or 32")
    from scipy.linalg import expm
    step, eye = time / steps, np.eye(n)
    big, right = np.zeros((size, size), complex), np.zeros(size, complex)
    big[:n, :n], right[:n] = eye, x0
    for k in range(1, steps + hold + 1):
        r, q = slice(k * n, (k + 1) * n), slice((k - 1) * n, k * n)
        if k <= steps:
            big[r, r], big[r, q], right[r] = eye - step / 2 * a, -(eye + step / 2 * a), step * b
        else:
            big[r, r], big[r, q] = eye, -eye
    condition = float(np.linalg.cond(big))
    if condition > 12:
        raise ResourceLimitExceeded(f"the system has condition number {condition:.3g}; the solver takes up to 12. Use fewer or shorter steps")
    out = _solve(big, right, condition * 1.001, precision)
    values = out["solution"].reshape(-1, n)
    both = expm(time * np.block([[a, b[:, None]], [np.zeros((1, n + 1))]]))
    want, stepped = both[:n, :n] @ x0 + both[:n, n], np.linalg.solve(big, right).reshape(-1, n)[steps]
    last = values[steps:].mean(0)
    return {"final": last, "path": values[:steps + 1], "reference": want, "error": float(np.linalg.norm(last - want)), "step_error": float(np.linalg.norm(stepped - want)), "condition": condition, "uses": out["queries"],
            "success_probability": out["success_probability"], "chance_of_last_time": float((abs(values[steps:]) ** 2).sum() / (abs(values) ** 2).sum()), "unknowns": size, "cost": out["cost"]}


def multilevel_poisson(levels: int, right: Any = None, *, precision: float = 0.01) -> dict[str, Any]:
    """-u'' = f on 2^levels - 1 inner points, solved over all grids at once.

    F has the hat functions of every level with weights 2^(-level/2) as columns; F* A F has a bounded condition number, while that of A grows as 4^levels.
    The quantum solver works on F* A F (padded to a power of two). A V-cycle is the classical baseline."""
    if not 2 <= levels <= 4:
        raise ResourceLimitExceeded("levels 2 to 4 (up to 26 unknowns over all grids)")
    size = (1 << levels) - 1
    h = 1 / (size + 1)
    f = np.ones(size) if right is None else np.asarray(right, float).reshape(-1)
    if len(f) != size or not np.linalg.norm(f):
        raise ValidationError(f"a right side with {size} values that is not zero is needed")
    a = (2 * np.eye(size) - np.eye(size, k=1) - np.eye(size, k=-1)) / h
    points, columns = np.arange(1, size + 1) * h, []
    for level in range(1, levels + 1):
        w = 2.0**-level
        columns += [np.maximum(0, 1 - abs(points - k * w) / w) * math.sqrt(w) for k in range(1, 1 << level)]
    frame = np.array(columns).T
    small = frame.T @ a @ frame  # has a null space, as the grids overlap; the right side has no part in it
    values, vectors = np.linalg.eigh(small)
    good = values > 1e-9 * values[-1]
    condition = float(values[-1] / values[good][0])
    pad = 1 << (len(small) - 1).bit_length()
    full = np.zeros((pad, pad))
    full[:len(small), :len(small)] = small
    b = np.zeros(pad)
    b[:len(small)] = frame.T @ (f * h)
    exact = np.linalg.solve(a, f * h)
    plain = float(np.linalg.cond(a))

    out = _solve(full, b, condition * 1.001, precision)
    x = out["solution"].real
    u = frame @ x[:len(small)]
    n = lambda v: float(np.linalg.norm(v))
    cycles, v = 0, np.zeros(size)
    while n(f * h - a @ v) > precision * n(f * h) and cycles < 100:
        v, cycles = _v_cycle(v, f * h, h), cycles + 1
    return {"solution": u, "reference": exact, "error": n(u - exact) / n(exact), "condition": condition, "plain_condition": plain, "uses": out["queries"], "plain_uses": _degree(plain, precision),
            "unknowns": len(small), "classical_cycles": cycles, "classical_error": n(v - exact) / n(exact), "cost": out["cost"]}


def _v_cycle(u, f, h):
    size = len(u)
    a = lambda v: (2 * v - np.r_[v[1:], 0] - np.r_[0, v[:-1]]) / h
    if size == 1:
        return f * h / 2
    for _ in range(2):
        u = u + (2 / 3) * h / 2 * (f - a(u))
    r = f - a(u)
    coarse = _v_cycle(np.zeros(size // 2), r[1::2] + (r[:-1:2] + r[2::2]) / 2, 2 * h)
    fine = np.zeros(size)
    fine[1::2] = coarse
    fine[::2] = (np.r_[0, coarse] + np.r_[coarse, 0]) / 2
    u = u + fine
    for _ in range(2):
        u = u + (2 / 3) * h / 2 * (f - a(u))
    return u


# ------------------------------------------------------------------ eigenvalues and singular values
def exponentiate_density(rho: Any, state: Any, time: float, copies: int) -> dict[str, Any]:
    """exp(-i rho t) state exp(i rho t) from ``copies`` copies of rho, each used once in a short exchange exp(-i SWAP t/copies). Error about t^2/copies."""
    rho, sigma = _density(rho), _density(state)
    if rho.shape != sigma.shape or not 1 <= copies <= 100_000 or not math.isfinite(time):
        raise ValidationError("two density matrices of the same size and 1 to 100000 copies")
    s, c, k = math.sin(time / copies), math.cos(time / copies), sigma
    for _ in range(copies):  # partial trace of e^{-iSx} (rho x sigma) e^{iSx}
        k = c * c * k + s * s * rho - 1j * s * c * (rho @ k - k @ rho)
    e, u = np.linalg.eigh(rho)
    v = (u * np.exp(-1j * e * time)) @ u.conj().T
    want = v @ sigma @ v.conj().T
    n = _qubits(rho)
    return {"state": k, "reference": want, "error": _trace_distance(k, want), "copies": copies, "limit": 2 * time * time / copies, "partial_swaps": n * copies}


def _phase_table(phases: np.ndarray, bits: int) -> np.ndarray:
    """Chance of each reading of phase estimation (row: phase, column: reading)."""
    m = 1 << bits
    j = np.arange(m)
    return np.array([[abs(np.exp(2j * np.pi * j * (x - r / m)).sum() / m) ** 2 for r in range(m)] for x in phases])


def principal_components(rho: Any, *, bits: int = 6, shots: int = 2000, seed: int = 0, precision: float = 0.05) -> dict[str, Any]:
    """Phase estimation of exp(2 pi i rho s) on rho itself: a reading near an eigenvalue comes up with a chance equal to that eigenvalue.

    ``copies`` counts the copies of rho needed to make the evolutions from exchanges with total error ``precision``. That many copies would also allow a
    direct measurement of a small matrix; the method is of use only if rho is large, has few large eigenvalues and comes as a quantum state."""
    rho = _density(rho)
    if not 2 <= bits <= 12 or not 1 <= shots <= 1_000_000:
        raise ResourceLimitExceeded("2 to 12 bits and up to a million shots")
    m, (e, u) = 1 << bits, np.linalg.eigh(rho)
    e = np.clip(e, 0, 1)
    table = _phase_table(e * (m - 1) / m, bits)
    p = e @ table
    seen = np.random.default_rng(seed).multinomial(shots, p / p.sum())
    top = int(np.argmax(seen))
    near = [r % m for r in (top - 1, top, top + 1)]
    value = top / (m - 1)
    weight = e * table[:, near].sum(1)  # what is left of rho after reading one of these numbers
    left = (u * (weight / weight.sum())) @ u.conj().T
    total = 2 * math.pi * (m - 1) * (m - 1) / m
    return {"value": value, "reference": float(e[-1]), "error": abs(value - float(e[-1])), "resolution": 1 / (m - 1), "overlap": float((u[:, -1].conj() @ left @ u[:, -1]).real), "counts": seen, "evolution_time": total, "copies": math.ceil(2 * total**2 / precision),
            "shots": shots}


class SingularValues:
    """Phase estimation on the walk of a real matrix: rows as states |A_i>/|A_i| and the row lengths as a state, as a tree of sums in memory gives them.

    The walk 2 M M* - 1 followed by 2 N N* - 1 turns each pair of singular vectors by twice the angle with cos(angle) = value/|A|_F."""

    def __init__(self, a: Any, *, bits: int = 8):
        a = np.asarray(a, float)
        if a.ndim != 2 or not 1 <= min(a.shape) or max(a.shape) > 64 or not np.isfinite(a).all() or not np.linalg.norm(a) or not 3 <= bits <= 12:
            raise ValidationError("a real table with up to 64 rows and columns, and 3 to 12 bits")
        self.a, self.bits, (r, c) = a, bits, a.shape
        self.norm, rows = float(np.linalg.norm(a)), np.linalg.norm(a, axis=1)
        self.m, self.n = np.zeros((r * c, r)), np.zeros((r * c, c))
        for i in range(r):  # M|i> = |i>|A_i>, N|j> = |lengths>|j>
            self.m[i * c:(i + 1) * c, i] = a[i] / rows[i] if rows[i] else np.eye(c)[0]
            self.n[i * c + np.arange(c), np.arange(c)] = rows[i] / self.norm
        self.uses = 2 * ((1 << bits) - 1)  # each step of the walk uses the memory twice in each direction

    def walk(self) -> np.ndarray:
        if len(self.m) > 1024:
            raise ResourceLimitExceeded("up to 1024 entries for the full walk")
        eye = np.eye(len(self.m))
        return (2 * self.m @ self.m.T - eye) @ (2 * self.n @ self.n.T - eye)

    def values(self) -> np.ndarray:
        """All readings as singular values."""
        size = 1 << self.bits
        turns = np.arange(size) / size
        return self.norm * abs(np.cos(np.pi * turns))

    def table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Right singular vectors (as rows), their values, and the chance of each reading for each of them."""
        _, s, vh = np.linalg.svd(self.a)
        s = np.r_[s, np.zeros(len(vh) - len(s))]
        angle = np.arccos(np.clip(s / self.norm, 0, 1)) / np.pi  # the walk has phases +- 2 angle; both halves of the vector give the same value
        return vh, s, (_phase_table(angle, self.bits) + _phase_table(-angle % 1, self.bits)) / 2

    def estimate(self, vector: Any, *, shots: int = 1000, seed: int = 0) -> dict[str, Any]:
        """Readings for a vector: value of each singular part with a chance equal to its share. Errors are at most pi |A|_F / 2^bits in 81% of the shots."""
        x = _vector(vector, self.a.shape[1]).real
        x = x / np.linalg.norm(x)
        vh, s, t = self.table()
        share = (vh @ x) ** 2
        rng, values = np.random.default_rng(seed), self.values()
        which = rng.choice(len(s), shots, p=share / share.sum())
        read = np.array([rng.choice(len(values), p=t[k] / t[k].sum()) for k in which])
        error = abs(values[read] - s[which])
        limit = math.pi * self.norm / (1 << self.bits)
        return {"readings": values[read], "reference": s, "shares": share, "median_error": float(np.median(error)), "limit": limit, "within_limit": float((error <= limit).mean()), "walk_steps": (1 << self.bits) - 1, "memory_uses": self.uses, "shots": shots}


def recommend(ratings: Any, user: int, *, rank: int, bits: int = 8, samples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Draw products for a user from the part of the table with large singular values, and do the same classically by sampling rows and columns.

    The quantum part projects the user's row with phase estimation. The classical sampler of the same data structure (rows and columns drawn by length)
    has the same kind of guarantee, so there is no proven exponential gain; both are compared to the exact low-rank row."""
    a = np.asarray(ratings, float)
    if a.ndim != 2 or not 0 <= user < len(a) or not 1 <= rank < min(a.shape) + 1 or not np.linalg.norm(a[user]):
        raise ValidationError("a table, a user with ratings and a rank within the table")
    if not 10 <= samples <= 1_000_000:
        raise ResourceLimitExceeded("10 to 1000000 samples")
    sv, rng = SingularValues(a, bits=bits), np.random.default_rng(seed)
    vh, s, t = sv.table()
    below = s[rank] if rank < len(s) else 0.0
    cut = (s[rank - 1] + below) / 2
    x = a[user] / np.linalg.norm(a[user])
    keep = t[:, sv.values() >= cut].sum(1)  # chance that this part passes
    # the reading "large" is computed, used and computed back: each part keeps the amplitude keep, the rest is thrown away
    row = (vh @ x * keep) @ vh
    chance = float(row @ row)
    p = row**2 / chance
    ideal = (vh[:rank] @ x) @ vh[:rank]
    q = ideal**2 / (ideal @ ideal)
    # classical: rows by squared length, then columns by squared entries; the small table gives the main directions
    norms = (a**2).sum(1)
    count = min(200, 20 * rank)
    i = rng.choice(len(a), count, p=norms / norms.sum())
    sampled = a[i] * np.sqrt(norms.sum() / (count * norms[i]))[:, None]
    _, _, w = np.linalg.svd(sampled, full_matrices=False)
    guess = (w[:rank] @ x) @ w[:rank]
    c = guess**2 / (guess @ guess)
    draws = rng.choice(len(p), samples, p=p / p.sum())
    known = a[user] > 0
    return {"products": np.bincount(draws, minlength=len(p)), "distribution": p, "reference": q, "error": float(abs(p - q).sum() / 2), "classical": c, "classical_error": float(abs(c - q).sum() / 2), "classical_rows": count, "good": float(p[known].sum()),
            "success_probability": chance, "amplification": _amplify(math.sqrt(chance)), "memory_uses": 2 * sv.uses, "threshold": cut, "gap": float((s[rank - 1] - below) / 2), "resolution": math.pi * sv.norm / (1 << bits)}


# ------------------------------------------------------------------ optimisation over matrices
def solve_sdp(c: Any, constraints: Sequence[tuple[Any, float]], *, rounds: int = 300, copies: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Largest <C, X> with <A_j, X> <= b_j over density matrices X, by thermal states of a sum of the tables whose weights are learned.

    In each round X is the thermal state of the current sum; a violated condition gets a larger weight. ``copies`` measures the products on that many copies
    of the state instead of computing them. Both a feasible value (``value``) and a proven upper limit (``limit``) are returned, so the gap is known."""
    c = _square(c, "C", most=32)
    a = [(_square(m, "A"), float(b)) for m, b in constraints]
    if any(len(m) != len(c) for m, _ in a) or not 1 <= len(a) <= 64 or not 10 <= rounds <= 20_000 or (copies is not None and copies < 1):
        raise ValidationError("1 to 64 conditions of the same size and 10 to 20000 rounds")
    d, rng = len(c), np.random.default_rng(seed)
    # in the form <M_j, X> <= 0 for density matrices, scaled to norm 1
    m = [t - b * np.eye(d) for t, b in a]
    size = [max(float(np.linalg.norm(t, 2)), 1e-12) for t in m]
    m = [t / s for t, s in zip(m, size)]
    scale = max(float(np.linalg.norm(c, 2)), 1e-12)
    pairs = [np.linalg.eigh(t) for t in m]

    def product(k, x):
        if copies is None:
            return float(np.trace(m[k] @ x).real)
        e, u = pairs[k]
        p = np.clip(np.einsum("ij,ik,kj->j", u.conj(), x, u).real, 0, None)
        return float(rng.multinomial(copies, p / p.sum()) @ e) / copies
    top = lambda y: float(np.linalg.eigvalsh(c / scale - sum(w * t for w, t in zip(y, m)))[-1])
    y, mean, limit, best_y = np.zeros(len(m)), np.zeros((d, d), complex), top(np.zeros(len(m))), np.zeros(len(m))
    beta, total = max(4.0, math.sqrt(rounds) * math.log(d + 1) / 2), 0.0
    for r in range(1, rounds + 1):
        e, u = np.linalg.eigh(c / scale - sum(w * t for w, t in zip(y, m)))
        w = np.exp(beta * (e - e[-1]))
        x = (u * (w / w.sum())) @ u.conj().T
        step = 2.0 / math.sqrt(r)
        y = np.maximum(0, y + step * np.array([product(k, x) for k in range(len(m))]))
        mean, total = mean + step * x, total + step
        value = top(y)
        if value < limit:
            limit, best_y = value, y.copy()
    x = mean / total
    worst = max(float(np.trace(t @ x).real) for t in m)
    if worst > 0:  # mix with a state that has room in every condition
        safe = min((np.eye(d) / d, *(np.outer(v[:, 0], v[:, 0].conj()) for _, v in [np.linalg.eigh(sum(m))])), key=lambda s: max(float(np.trace(t @ s).real) for t in m))
        room = -max(float(np.trace(t @ safe).real) for t in m)
        x = (room * x + worst * safe) / (room + worst) if room > 0 else None
    value = float(np.trace(c @ x).real) if x is not None else -math.inf
    return {"x": x, "value": value, "limit": limit * scale, "gap": limit * scale - value, "weights": best_y, "largest_violation": max(float(np.trace(t @ x).real) * s for t, s in zip(m, size)) if x is not None else math.nan, "rounds": rounds,
            "copies": None if copies is None else copies * len(m) * rounds, "beta": beta}


# ------------------------------------------------------------------ kernels
def kernel_estimation(circuits: Sequence[CircuitIR], *, shots: int = 1000, method: str = "inversion", seed: int = 0) -> dict[str, Any]:
    """|<x|y>|^2 for all pairs of prepared states. ``inversion`` prepares x and undoes y (error up to 1/(2 sqrt(shots))), ``swap`` compares two copies and has
    twice the error or more. Exact values are the reference; for circuits that can be simulated, computing them is cheaper than any device."""
    circuits = list(circuits)
    if not 1 <= len(circuits) <= 200 or len({c.n_qubits for c in circuits}) != 1 or method not in ("inversion", "swap") or not 1 <= shots <= 10_000_000:
        raise ValidationError("up to 200 circuits of the same width; inversion or swap")
    n, width = len(circuits), circuits[0].n_qubits
    states = np.array([run_state(c) for c in circuits])
    exact = abs(states.conj() @ states.T) ** 2
    rng, got, gates = np.random.default_rng(seed), np.eye(n), 0
    for i in range(n):
        for j in range(i):
            gates += len(circuits[i]) + len(circuits[j]) + (0 if method == "inversion" else width + 2)
            p = exact[i, j] if method == "inversion" else (1 + exact[i, j]) / 2
            hits = rng.binomial(shots, min(1.0, p)) / shots
            got[i, j] = got[j, i] = hits if method == "inversion" else 2 * hits - 1
    e, u = np.linalg.eigh(got)
    fixed = (u * np.maximum(e, 0)) @ u.T  # noise can make eigenvalues negative
    one = np.sqrt(np.diag(fixed))
    pairs = n * (n - 1) // 2
    return {"kernel": fixed / np.outer(one, one), "raw": got, "reference": exact, "largest_error": float(abs(got - exact).max()), "expected_error": (0.5 if method == "inversion" else 1.0) / math.sqrt(shots), "smallest_eigenvalue": float(e[0]), "circuits": pairs,
            "shots": pairs * shots, "gates": gates, "qubits": width if method == "inversion" else 2 * width + 1}


def overlap_circuit(a: CircuitIR, b: CircuitIR, *, method: str = "inversion") -> CircuitIR:
    """The circuit behind one entry: all zeros has chance |<a|b>|^2, or the last qubit is 0 with chance (1 + |<a|b>|^2)/2."""
    if a.n_qubits != b.n_qubits:
        raise ValidationError("both circuits need the same width")
    n = a.n_qubits
    if method == "inversion":
        c = CircuitIR(n)
        _add(c, a)
        _add(c, b.inverse())
        return c
    c = CircuitIR(2 * n + 1)
    _add(c, a, range(n))
    _add(c, b, range(n, 2 * n))
    c.h(2 * n)
    for q in range(n):
        c.append("CSWAP", [2 * n, q, n + q])
    c.h(2 * n)
    return c


__all__ = ["fast_forward", "rejection_sampling", "gibbs_state", "quantum_metropolis", "solve_ode", "multilevel_poisson", "exponentiate_density", "principal_components", "SingularValues", "recommend", "solve_sdp", "kernel_estimation", "overlap_circuit"]
