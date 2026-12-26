"""Imaginary-time, Krylov, subspace and variational linear-system methods on simulated circuits.

Shot noise is drawn from exact outcome probabilities with a caller seed. Each result reports the conditioning of
the linear problem it solves, because that is what limits these methods in practice.

References: Motta et al. (arXiv:1901.07653) for imaginary-time circuits and quantum Lanczos; McArdle et al.
(arXiv:1804.03023) for the variational form; Bravo-Prieto et al. (arXiv:1909.05820) for the linear solver.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from .algorithms_a22 import _add, controlled, gate_cost, run_state
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.advanced import pauli_evolution, trotter_evolution
from .quantum.circuit_ir import CircuitIR
from .quantum.information import pauli_product
from .quantum.matrices import pauli_string_matrix
from .quantum.observables import PauliSum
from .synthesis_a22 import prepare_state


def _check(h: PauliSum, state, limit: int) -> np.ndarray:
    if h.n_qubits > limit:
        raise ResourceLimitExceeded(f"this method is limited to {limit} qubits")
    v = np.asarray(state, complex).reshape(-1)
    if v.shape != (1 << h.n_qubits,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
        raise ValidationError("state does not match the Hamiltonian")
    return v / np.linalg.norm(v)


def _ground(h: PauliSum):
    values, vectors = np.linalg.eigh(h.to_matrix())
    return float(values[0]), vectors[:, np.abs(values - values[0]) < 1e-9]


def imaginary_time_circuit(h: PauliSum, state, *, step: float = 0.1, steps: int = 20, regularization: float = 1e-8) -> dict:
    """Quantum imaginary time evolution: each step is replaced by the closest product of Pauli rotations.

    Returns the full circuit, the energy trace, and the condition number of every linear system. The Pauli domain
    is all wires, so the cost grows as 4^n; this is a small-system reference implementation.
    """
    psi = _check(h, state, 4)
    if not 0 < step <= 1 or not 1 <= steps <= 200 or regularization < 0:
        raise ValidationError("step must be in (0, 1], steps 1..200, regularization non-negative")
    n, matrix = h.n_qubits, h.to_matrix()
    words = ["".join(w) for w in product("IXYZ", repeat=n)][1:]
    paulis = np.array([pauli_string_matrix(w) for w in words])
    values, vectors = np.linalg.eigh(matrix)
    propagator = (vectors * np.exp(-step * (values - values[0]))) @ vectors.conj().T
    circuit = prepare_state(psi)[0]
    exact, energies, reference, conditions, fidelity = psi, [float(np.vdot(psi, matrix @ psi).real)], [], [], []
    for _ in range(steps):
        target = propagator @ psi
        target /= np.linalg.norm(target)
        images = np.einsum("kij,j->ki", paulis, psi)
        gram = (images.conj() @ images.T).real
        # Least squares for -i sum a_k P_k |psi> = |target> - |psi>, real part of the normal equations.
        rhs = (images.conj() @ (1j * (target * np.exp(-1j * np.angle(np.vdot(psi, target))) - psi))).real
        spectrum = np.linalg.eigvalsh(gram)
        kept = spectrum[spectrum > 1e-10 * spectrum[-1]]
        conditions.append({"rank": len(kept), "size": len(gram), "condition_on_support": float(kept[-1] / kept[0]),
                           "condition_regularized": float((spectrum[-1] + regularization) / (max(spectrum[0], 0) + regularization)) if regularization else math.inf})
        a = np.linalg.solve(gram + regularization * np.eye(len(gram)), rhs) if regularization else np.linalg.pinv(gram, rcond=1e-10) @ rhs
        layer = CircuitIR(n)
        for w, x in zip(words, a):
            if abs(x) > 1e-10:
                _add(layer, pauli_evolution(w, float(x)))
        _add(circuit, layer)
        psi = run_state(layer, psi)
        exact = propagator @ exact
        exact /= np.linalg.norm(exact)
        energies.append(float(np.vdot(psi, matrix @ psi).real))
        reference.append(float(np.vdot(exact, matrix @ exact).real))
        fidelity.append(float(abs(np.vdot(exact, psi)) ** 2))
    ground, space = _ground(h)
    return {"energy": energies[-1], "energies": energies, "reference_energies": [energies[0]] + reference, "ground_energy": ground,
            "ground_fidelity": float(np.linalg.norm(space.conj().T @ psi) ** 2), "path_fidelity": fidelity, "conditioning": conditions,
            "state": psi, "circuit": circuit, "pauli_expectations_per_step": len(words) + len(h.terms), "cost": gate_cost(circuit)}


class PauliAnsatz:
    """Product of rotations exp(-i theta_k P_k / 2) applied to a fixed preparation circuit."""

    def __init__(self, n: int, words, preparation: CircuitIR | None = None):
        self.n, self.words = n, list(words)
        if any(len(w) != n or set(w) - set("IXYZ") for w in self.words):
            raise ValidationError("ansatz words must match the qubit count")
        self.preparation = preparation or CircuitIR(n)
        self._start = run_state(self.preparation)
        self._paulis = {w: pauli_string_matrix(w) for w in set(self.words)}

    def state(self, theta) -> np.ndarray:
        v = self._start
        for w, t in zip(self.words, theta):
            v = math.cos(t / 2) * v - 1j * math.sin(t / 2) * (self._paulis[w] @ v)
        return v

    def derivatives(self, theta) -> tuple[np.ndarray, np.ndarray]:
        """(state, matrix whose columns are the partial derivatives)."""
        v, d = self._start, np.zeros((1 << self.n, 0), complex)
        for w, t in zip(self.words, theta):
            p = self._paulis[w]
            turn = lambda x: math.cos(t / 2) * x - 1j * math.sin(t / 2) * (p @ x)
            v, d = turn(v), turn(d)
            d = np.column_stack([d, -0.5j * (p @ v)])
        return v, d

    def circuit(self, theta) -> CircuitIR:
        c = self.preparation.copy()
        for w, t in zip(self.words, theta):
            _add(c, pauli_evolution(w, float(t) / 2))
        return c


def variational_imaginary_time(h: PauliSum, ansatz: PauliAnsatz, theta, *, step: float = 0.05, steps: int = 100,
                               regularization: float = 1e-6) -> dict:
    """McLachlan's principle: solve A dtheta = C with a Tikhonov term, and record the conditioning of A each step."""
    theta = np.asarray(theta, float).copy()
    if h.n_qubits > 8 or len(theta) != len(ansatz.words) or not 1 <= len(theta) <= 64:
        raise ResourceLimitExceeded("limited to 8 qubits and 64 parameters")
    if regularization <= 0 or not 0 < step <= 1 or not 1 <= steps <= 2000:
        raise ValidationError("regularization must be positive, step in (0, 1], steps 1..2000")
    m = h.to_matrix()
    trace = []
    for _ in range(steps):
        v, d = ansatz.derivatives(theta)
        overlap = d.conj().T @ v
        metric = (d.conj().T @ d - np.outer(overlap, overlap.conj())).real
        force = -(d.conj().T @ (m @ v)).real
        spectrum = np.linalg.eigvalsh(metric)
        trace.append({"energy": float(np.vdot(v, m @ v).real), "smallest_eigenvalue": float(spectrum[0]),
                      "condition": float(spectrum[-1] / spectrum[0]) if spectrum[0] > 1e-14 * spectrum[-1] else math.inf,
                      "force_norm": float(np.linalg.norm(force))})
        theta = theta + step * np.linalg.solve(metric + regularization * np.eye(len(theta)), force)
    v = ansatz.state(theta)
    ground, space = _ground(h)
    k = len(theta)
    c = ansatz.circuit(theta)
    return {"energy": float(np.vdot(v, m @ v).real), "ground_energy": ground, "ground_fidelity": float(np.linalg.norm(space.conj().T @ v) ** 2),
            "theta": theta, "trace": trace, "circuits_per_step": k * (k + 1) // 2 + k * len(h.terms), "circuit": c, "cost": gate_cost(c)}


# ------------------------------------------------------------------ measured subspace methods
def _ritz(h, s, threshold):
    """Generalised eigenproblem on the part of S above the threshold."""
    s, h = (s + s.conj().T) / 2, (h + h.conj().T) / 2
    w, v = np.linalg.eigh(s)
    keep = w > threshold * w[-1]
    if not keep.any():
        raise ValidationError("the overlap matrix has no usable direction")
    t = v[:, keep] / np.sqrt(w[keep])
    return np.linalg.eigvalsh(t.conj().T @ h @ t), {"kept_dimension": int(keep.sum()), "dimension": len(w),
                                                    "overlap_condition": float(w[-1] / max(w[0], 1e-300)) if w[0] > 0 else math.inf,
                                                    "smallest_overlap_eigenvalue": float(w[0])}


def _sample(value: float, shots: int | None, rng) -> float:
    if shots is None:
        return value
    return 2 * rng.binomial(shots, min(1, max(0, (1 + value) / 2))) / shots - 1


def hadamard_test(state_circuit: CircuitIR, operation: CircuitIR, *, shots: int | None = None, rng=None) -> complex:
    """<psi| V |psi> from two circuits with one extra wire (cosine and sine settings)."""
    n = state_circuit.n_qubits
    c = CircuitIR(n + 1)
    _add(c, state_circuit)
    c.h(n)
    _add(c, controlled(operation, n))
    before = run_state(c)  # the two settings differ only in the last gates on the extra wire
    out = []
    for last in (CircuitIR(n + 1).h(n), CircuitIR(n + 1).sdg(n).h(n)):
        p = np.abs(run_state(last, before)) ** 2
        out.append(_sample(float(p[:1 << n].sum() - p[1 << n:].sum()), shots, rng))
    return complex(*out)


def quantum_krylov(h: PauliSum, state, *, dimension: int = 4, time: float = 0.5, trotter_steps: int = 4,
                   shots: int | None = None, seed: int = 0, threshold: float = 1e-8) -> dict:
    """Real-time Krylov method: overlaps and energies of exp(-i H k t)|psi> read from Hadamard-test circuits.

    Matrices are Toeplitz only up to product-formula error, which ``trotter_error`` bounds for the longest time.
    """
    psi = _check(h, state, 5)
    if not 1 <= dimension <= 8 or not 1 <= trotter_steps <= 50 or shots is not None and not 1 <= shots <= 10 ** 9:
        raise ResourceLimitExceeded("Krylov dimension 1..8, Trotter steps 1..50")
    rng = np.random.default_rng(seed)
    prepare = prepare_state(psi)[0]
    overlap, energy, circuits, longest = [], [], 0, None
    for k in range(dimension):
        u = trotter_evolution(h, k * time, steps=trotter_steps * max(k, 1), order=2)
        overlap.append(1 + 0j if k == 0 else hadamard_test(prepare, u, shots=shots, rng=rng))
        circuits += 0 if k == 0 else 2
        total = 0j
        for word, c in h.terms.items():
            if set(word) == {"I"}:
                total += c * overlap[-1]
                continue
            step = CircuitIR(h.n_qubits)
            _add(step, u)
            for q, p in enumerate(reversed(word)):
                if p != "I":
                    step.append(p, [q])
            total += c * hadamard_test(prepare, step, shots=shots, rng=rng)
            circuits += 2
        energy.append(total)
        longest = u
    pick = lambda seq, i, j: seq[j - i] if j >= i else np.conj(seq[i - j])
    s = np.array([[pick(overlap, i, j) for j in range(dimension)] for i in range(dimension)])
    e = np.array([[pick(energy, i, j) for j in range(dimension)] for i in range(dimension)])
    ritz, report = _ritz(e, s, threshold)
    values, vectors = np.linalg.eigh(h.to_matrix())
    exact = (vectors * np.exp(-1j * values * time * (dimension - 1))) @ vectors.conj().T
    return {"ritz_values": ritz, "energy": float(ritz[0]), "ground_energy": float(values[0]), "error": float(ritz[0] - values[0]), **report,
            "circuits": circuits, "shots": None if shots is None else circuits * shots, "threshold": threshold, "seed": seed,
            "trotter_error": float(np.linalg.norm(longest.unitary_matrix() - exact, 2)), "largest_circuit": gate_cost(controlled(longest, h.n_qubits))}


def subspace_expansion(h: PauliSum, state, operators, *, shots: int | None = None, seed: int = 0, threshold: float = 1e-6) -> dict:
    """Quantum subspace expansion: excited states from Pauli expectation values of one prepared state."""
    psi = _check(h, state, 8)
    words = list(operators)
    if not 1 <= len(words) <= 40 or any(len(w) != h.n_qubits or set(w) - set("IXYZ") for w in words):
        raise ValidationError("1..40 Pauli words on the same qubits are required")
    rng = np.random.default_rng(seed)
    cache = {"I" * h.n_qubits: 1.0}

    def expect(word):
        if word not in cache:
            cache[word] = _sample(PauliSum(h.n_qubits, {word: 1.0}).expectation(psi), shots, rng)
        return cache[word]
    size = len(words)
    s, e = np.zeros((size, size), complex), np.zeros((size, size), complex)
    for i, a in enumerate(words):
        for j, b in enumerate(words):
            phase, word = pauli_product(a, b)
            s[i, j] = phase * expect(word)
            for middle, c in h.terms.items():
                f, w = pauli_product(a, middle)
                g, w = pauli_product(w, b)
                e[i, j] += c * f * g * expect(w)
    ritz, report = _ritz(e, s, threshold)
    return {"energies": ritz, "reference": np.linalg.eigvalsh(h.to_matrix()), **report, "pauli_settings": len(cache) - 1,
            "shots": None if shots is None else shots * (len(cache) - 1), "seed": seed}


def quantum_lanczos(h: PauliSum, state, *, step: float = 0.1, steps: int = 6, threshold: float = 1e-10) -> dict:
    """Lanczos energies from the states along an imaginary-time circuit.

    Uses the identity <Phi_l|Phi_k> = N_l N_k / N_r^2 with r = (l + k) / 2 on even steps, so that only energies
    and norms along the path are needed. Compare ``energy`` with ``imaginary_time_energy`` at the same depth.
    """
    if not 2 <= steps <= 40:
        raise ValidationError("steps must be 2..40")
    path = imaginary_time_circuit(h, state, step=step, steps=steps)
    psi, m = _check(h, state, 4), h.to_matrix()
    values, vectors = np.linalg.eigh(m)
    decay = (vectors * np.exp(-2 * step * (values - path["energies"][0]))) @ vectors.conj().T
    norms, states = [1.0], [psi]
    prepare = prepare_state(psi)[0]
    # Re-run the emitted circuit layer by layer so that norms refer to the circuit's own states.
    for k in range(1, steps + 1):
        v = states[-1]
        norms.append(norms[-1] / math.sqrt(float(np.vdot(v, decay @ v).real)))
        states.append(imaginary_time_circuit(h, v, step=step, steps=1)["state"])
    energies = [float(np.vdot(v, m @ v).real) for v in states]
    index = list(range(0, steps + 1, 2))
    s = np.array([[norms[a] * norms[b] / norms[(a + b) // 2] ** 2 for b in index] for a in index])
    e = np.array([[s[i, j] * energies[(a + b) // 2] for j, b in enumerate(index)] for i, a in enumerate(index)])
    ritz, report = _ritz(e, s, threshold)
    return {"energy": float(ritz[0]), "ground_energy": float(values[0]), "error": float(ritz[0] - values[0]),
            "imaginary_time_energy": path["energy"], "imaginary_time_error": path["energy"] - float(values[0]), **report,
            "preparation_cost": gate_cost(prepare), "cost": path["cost"]}


# ------------------------------------------------------------------ variational linear solver
def variational_linear_solver(a: PauliSum, b, *, layers: int = 2, starts: int = 4, seed: int = 0, tolerance: float = 1e-6) -> dict:
    """Minimise 1 - |<b|A x>|^2 / <x|A^2|x> over a real Ry/CZ ansatz; then rescale to solve A x = b.

    ``converged`` is false when the best start misses ``tolerance``; the result is returned either way.
    """
    from scipy.optimize import minimize
    n = a.n_qubits
    b = np.asarray(b, float)
    if n > 5 or not 0 <= layers <= 8 or not 1 <= starts <= 32 or b.shape != (1 << n,) or np.linalg.norm(b) == 0:
        raise ResourceLimitExceeded("limited to 5 qubits, 8 layers and 32 starts with a real right-hand side")
    m = a.to_matrix()
    if np.abs(m.imag).max() > 1e-12:
        raise ValidationError("this ansatz is real; the matrix must be real too")
    m = m.real
    singular = np.linalg.svd(m, compute_uv=False)
    if singular[-1] < 1e-10 * singular[0]:
        raise ValidationError("the matrix is singular")
    unit = b / np.linalg.norm(b)

    def circuit(theta):
        c = CircuitIR(n)
        for layer, row in enumerate(np.reshape(theta, (layers + 1, n))):
            if layer:
                for q in range(n - 1):
                    c.cz(q, q + 1)
            for q, t in enumerate(row):
                c.ry(float(t), q)
        return c

    def cost(theta):
        y = m @ run_state(circuit(theta)).real
        return 1 - float(unit @ y) ** 2 / float(y @ y)

    def gradient(theta):  # exact: every Ry(t) derivative is Ry(t + pi) / 2
        x = run_state(circuit(theta)).real
        y = m @ x
        top, bottom = float(unit @ y), float(y @ y)
        out = np.zeros(len(theta))
        for k in range(len(theta)):
            shifted = np.array(theta); shifted[k] += math.pi
            dy = m @ run_state(circuit(shifted)).real / 2
            out[k] = -2 * top * float(unit @ dy) / bottom + 2 * top ** 2 * float(y @ dy) / bottom ** 2
        return out
    rng = np.random.default_rng(seed)
    runs = [minimize(cost, rng.uniform(-math.pi, math.pi, n * (layers + 1)), jac=gradient, method="BFGS", options={"gtol": 1e-9, "maxiter": 400})
            for _ in range(starts)]
    best = min(runs, key=lambda r: r.fun)
    c = circuit(best.x)
    x = run_state(c).real
    y = m @ x
    x = x * float(y @ b) / float(y @ y)
    exact = np.linalg.solve(m, b)
    terms = len(a.terms)
    return {"solution": x, "cost_value": float(best.fun), "converged": bool(best.fun < tolerance), "start_costs": sorted(float(r.fun) for r in runs),
            "relative_residual": float(np.linalg.norm(m @ x - b) / np.linalg.norm(b)),
            "fidelity": float((x @ exact) ** 2 / ((x @ x) * (exact @ exact))), "condition_number": float(singular[0] / singular[-1]),
            "resources": {**gate_cost(c), "parameters": len(best.x), "hadamard_tests_per_cost": terms * (terms - 1) // 2 + terms,
                          "cost_evaluations": int(sum(r.nfev for r in runs)), "gradient_evaluations": int(sum(r.njev for r in runs))}, "seed": seed}


__all__ = ["imaginary_time_circuit", "PauliAnsatz", "variational_imaginary_time", "hadamard_test", "quantum_krylov", "subspace_expansion",
           "quantum_lanczos", "variational_linear_solver"]
