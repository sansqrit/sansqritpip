"""Quantum algorithms for molecules, simulated exactly: unitary coupled cluster, excited states, phase estimation and its cost.

The simulation keeps only states with the right numbers of up and down electrons. That is exact, because every gate used
conserves them, and it is what allows 12 to 14 qubits in seconds. Problems come from :func:`sansqrit.chemistry_a38.qubit_problem`.

References: Peruzzo et al., arXiv:1304.3061 (variational eigensolver); Grimsley et al., arXiv:1812.11173 (growing circuits);
Ollitrault et al., arXiv:1910.12890 (excited states); Babbush et al., arXiv:1805.03662 (cost of phase estimation).
"""
from __future__ import annotations

import math
import time
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

from .correlation_a38 import Determinants
from .errors import ResourceLimitExceeded, ValidationError
from .fermion_a38 import FermionSum, mapping
from .quantum.circuit_ir import CircuitIR


class ClusterAnsatz:
    """exp(theta_1 G_1) ... applied to the mean field, with G = T - T+ for single and double excitations.

    ``generators`` lists (from, to) in spin orbitals, 2p for up and 2p + 1 for down. Each factor is exact, so a circuit made by
    :meth:`circuit` prepares the same state.
    """

    def __init__(self, problem: Mapping[str, Any], generators: Sequence[tuple[tuple[int, ...], tuple[int, ...]]] | None = None, *, limit: int = 20_000):
        self.problem = problem
        self.space = Determinants(problem["one_body"], problem["two_body"], problem["alpha"], problem["beta"], constant=problem["constant"], limit=limit)
        self.modes = 2 * self.space.n
        self.occupied = [2 * p for p in range(problem["alpha"])] + [2 * p + 1 for p in range(problem["beta"])]
        self.generators = self.pool() if generators is None else [(tuple(a), tuple(b)) for a, b in generators]
        self._cache: dict[tuple, Any] = {}

    def pool(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """All single and double excitations that keep the spin of the electrons."""
        full, empty = sorted(self.occupied), sorted(set(range(self.modes)) - set(self.occupied))
        out = [((i,), (a,)) for i in full for a in empty if i % 2 == a % 2]
        return out + [((i, j), (a, b)) for i, j in combinations(full, 2) for a, b in combinations(empty, 2) if sorted((i % 2, j % 2)) == sorted((a % 2, b % 2))]

    def _move(self, source, target):
        from scipy.sparse import csr_matrix, identity, kron
        spin, na, nb = source % 2, *self.space.shape
        size = self.space.shape[spin]
        at = (target // 2) * self.space.n + source // 2
        one = self.space.moves[spin][0][at * size:(at + 1) * size]
        return csr_matrix(kron(one, identity(nb)) if spin == 0 else kron(identity(na), one))

    def matrix(self, generator):
        """The generator as a sparse antisymmetric matrix over the determinants."""
        if generator not in self._cache:
            low, high = generator
            pairs = list(zip(low, high))
            if len(low) == 2 and low[0] % 2 != high[0] % 2:
                pairs = list(zip(low, reversed(high)))
            t = self._move(*pairs[0])
            for p in pairs[1:]:
                t = self._move(*p) @ t
            self._cache[generator] = (t - t.T).tocsr()
        return self._cache[generator]

    def reference(self) -> np.ndarray:
        v = np.zeros(len(self.space))
        v[self.space.up.index((1 << self.problem["alpha"]) - 1) * self.space.shape[1] + self.space.down.index((1 << self.problem["beta"]) - 1)] = 1
        return v

    @staticmethod
    def _turn(g, angle, v):
        w = g @ v  # G^3 = -G, so the exponential has three terms
        return v + math.sin(angle) * w + (1 - math.cos(angle)) * (g @ w)

    def state(self, theta) -> np.ndarray:
        v = self.reference()
        for g, x in zip(self.generators, theta):
            v = self._turn(self.matrix(g), float(x), v)
        return v

    def qubit_state(self, v) -> np.ndarray:
        """The state over all 2^qubits basis states, in the Jordan-Wigner order that :meth:`circuit` uses."""
        n, out = self.space.n, np.zeros(1 << self.modes)
        spread = lambda s: sum(1 << 2 * p for p in range(n) if s >> p & 1)
        up, down = self.space.up, self.space.down
        # Sorting the modes moves every spin-up operator past the spin-down operators of lower orbitals.
        swaps = lambda a, b: sum((b & ((1 << p) - 1)).bit_count() for p in range(n) if a >> p & 1)
        v = np.asarray(v, float).reshape(self.space.shape)
        reference = swaps((1 << self.problem["alpha"]) - 1, (1 << self.problem["beta"]) - 1)
        for i, a in enumerate(up):
            for j, b in enumerate(down):
                if v[i, j]:
                    out[spread(a) | spread(b) << 1] = v[i, j] * (-1) ** (swaps(a, b) + reference)
        return out

    def energy(self, theta) -> tuple[float, np.ndarray]:
        """Energy and its exact derivatives, with two passes through the circuit."""
        v = self.state(theta)
        h = self.space.apply(v).ravel()
        value, back, out = float(v @ h), 2 * h, np.zeros(len(self.generators))
        for k in range(len(self.generators) - 1, -1, -1):
            g = self.matrix(self.generators[k])
            out[k] = back @ (g @ v)
            v, back = self._turn(g, -float(theta[k]), v), self._turn(g, -float(theta[k]), back)
        return value, out

    def generator_terms(self, generator) -> FermionSum:
        """The Hermitian operator i G as fermion operators."""
        low, high = generator
        pairs = list(zip(low, high))
        if len(low) == 2 and low[0] % 2 != high[0] % 2:
            pairs = list(zip(low, reversed(high)))
        up = [f for i, a in reversed(pairs) for f in ((a, True), (i, False))]
        down = [f for i, a in pairs for f in ((i, True), (a, False))]
        return FermionSum(self.modes, [(1j, up), (-1j, down)])

    def words(self, kind: str = "jordan_wigner") -> list[dict[str, float]]:
        rule = mapping(kind, self.modes)
        return [dict(rule.qubits(self.generator_terms(g)).terms) for g in self.generators]

    def circuit(self, theta, kind: str = "jordan_wigner") -> CircuitIR:
        from .algorithms_a22 import _add
        from .quantum.advanced import pauli_evolution
        c = CircuitIR(self.modes)
        for q, bit in enumerate(reversed(mapping(kind, self.modes).occupation(self.occupied))):
            if bit == "1":
                c.x(q)
        for terms, x in zip(self.words(kind), theta):
            for w, v in terms.items():
                _add(c, pauli_evolution(w, float(x) * v))
        return c

    def cnots(self, kind: str = "jordan_wigner") -> int:
        """CNOT gates of the circuit when every Pauli word is written out on its own."""
        return sum(2 * (sum(x != "I" for x in w) - 1) for terms in self.words(kind) for w in terms)


def cluster_energy(problem: Mapping[str, Any], *, grow: bool = False, max_generators: int = 40, gradient_tolerance: float = 1e-3, max_iterations: int = 300) -> dict[str, Any]:
    """Lowest energy of the circuit: all single and double excitations, or with ``grow`` only those that lower the energy, one at a time."""
    from scipy.optimize import minimize
    began = time.perf_counter()
    ansatz = ClusterAnsatz(problem)
    best = problem["active_space_energy"]

    def minimise(theta):
        r = minimize(ansatz.energy, theta, jac=True, method="BFGS", options={"maxiter": max_iterations, "gtol": 1e-7})
        return r.x, float(r.fun), float(abs(r.jac).max()), int(r.nit)
    history = []
    if grow:
        pool, ansatz.generators, theta, steps = ansatz.generators, [], np.zeros(0), 0
        value, slope = float(ansatz.energy(theta)[0]), 0.0
        while len(ansatz.generators) < max_generators:
            v = ansatz.state(theta)
            h = ansatz.space.apply(v).ravel()
            slopes = [abs(2 * float(h @ (ansatz.matrix(g) @ v))) for g in pool]
            if not slopes or max(slopes) < gradient_tolerance:
                break
            ansatz.generators.append(pool[int(np.argmax(slopes))])
            theta, value, slope, n = minimise(np.r_[theta, 0.0])
            steps += n
            history.append({"generator": ansatz.generators[-1], "energy": value, "error": value - best})
    else:
        theta, value, slope, steps = minimise(np.zeros(len(ansatz.generators)))
    return {"energy": value, "error": value - best, "parameters": len(theta), "theta": theta, "ansatz": ansatz, "largest_slope": slope, "converged": slope < 1e-4,
            "iterations": steps, "history": history, "cnots": ansatz.cnots(), "qubits": ansatz.modes, "seconds": time.perf_counter() - began}


def excited_energies(problem: Mapping[str, Any], run: Mapping[str, Any] | None = None, *, states: int = 3, threshold: float = 1e-8) -> dict[str, Any]:
    """Excitation energies from a small space: the ground state of the circuit and all single and double excitations of it.

    Every matrix element is an expectation value that a quantum computer could measure on the prepared ground state. The exact
    excitation energies of the same active space are returned next to them.
    """
    run = cluster_energy(problem) if run is None else run
    a = run["ansatz"]
    ground = a.state(run["theta"])
    columns = [ground] + [a.matrix(g) @ ground for g in a.pool()]
    columns += [a.matrix(g) @ (a.matrix(g) @ ground) for g in a.pool()]
    b = np.array(columns).T
    hb = np.array([a.space.apply(x).ravel() for x in b.T]).T
    s, u = np.linalg.eigh(b.T @ b)
    keep = s > threshold * s[-1]
    x = u[:, keep] / np.sqrt(s[keep])
    e, v = np.linalg.eigh(x.T @ (b.T @ hb) @ x)
    if type(states) is not int or not 1 <= states < len(e):
        raise ValidationError(f"between 1 and {len(e) - 1} excited states can be calculated here")
    exact, vectors, _ = a.space.lowest(min(len(a.space), 4 * states + 4))
    vectors_small = b @ x @ v[:, :states + 1]
    matched = [int(np.argmax([abs(float(vectors_small[:, k] @ w.ravel())) for w in vectors])) for k in range(1, states + 1)]
    return {"ground": float(e[0]), "excitation": e[1:states + 1] - e[0], "exact": exact[1:states + 1] - exact[0], "same_state_exact": np.array([exact[m] - exact[0] for m in matched]),
            "spin_square": [a.space.spin_square(vectors_small[:, k]) for k in range(1, states + 1)], "dimension": int(keep.sum()), "matrix_elements": len(columns) * (len(columns) + 1) // 2}


# ------------------------------------------------------------------ phase estimation
def phase_estimation(problem: Mapping[str, Any], *, bits: int = 10, state=None, shots: int = 100, seed: int = 0, limit: int = 20_000) -> dict[str, Any]:
    """Ideal phase estimation of exp(-iHt) on the active space: exact time evolution and no noise.

    The register covers the whole range that the Hamiltonian's one-norm allows, so energies cannot wrap around. ``energy`` is the
    reading seen most often. If the start state holds little of the ground state, that can be another level. Above 1200
    determinants the levels and weights come from 200 Lanczos steps from the start state instead of a full diagonalisation.
    """
    if type(bits) is not int or not 2 <= bits <= 24 or type(shots) is not int or shots < 1:
        raise ValidationError("2 to 24 bits and at least one shot are required")
    space = Determinants(problem["one_body"], problem["two_body"], problem["alpha"], problem["beta"], constant=problem["constant"], limit=limit)
    psi = ClusterAnsatz(problem).reference() if state is None else np.asarray(state, float).ravel()
    if psi.shape != (len(space),) or abs(np.linalg.norm(psi) - 1) > 1e-8:
        raise ValidationError("the start must be a normalised state over the determinants of the active space")
    if len(space) <= 1200:
        h = np.array([space.apply(x).ravel() for x in np.eye(len(space))])
        e, v = np.linalg.eigh((h + h.T) / 2)
        weight = (v.T @ psi) ** 2
    else:
        kept, a, b = [psi / np.linalg.norm(psi)], [], []
        for _ in range(200):
            w = space.apply(kept[-1]).ravel()
            a.append(float(w @ kept[-1]))
            q = np.array(kept)
            w = w - q.T @ (q @ w)
            w = w - q.T @ (q @ w)
            b.append(float(np.linalg.norm(w)))
            if b[-1] < 1e-9:
                break
            kept.append(w / b[-1])
        e, v = np.linalg.eigh(np.diag(a) + np.diag(b[:len(a) - 1], 1) + np.diag(b[:len(a) - 1], -1))
        weight = v[0] ** 2
    identity = float(problem["qubit_hamiltonian"].terms.get("I" * problem["spin_orbitals"], 0.0).real)
    norm = problem["one_norm"]
    size = 1 << bits
    phase = (e - identity + norm) / (2 * norm) * (1 - 1 / size)
    used = weight > 1e-14
    near = sorted({int(round(p * size)) + k for p in phase[used] for k in range(-64, 65)} & set(range(size))) if bits > 12 else range(size)
    reads = np.array(list(near))
    x = phase[used][:, None] - reads[None] / size
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = np.where(abs(np.sin(math.pi * x)) < 1e-14, 1.0, (np.sin(math.pi * size * x) / (size * np.sin(math.pi * x))) ** 2)
    p = weight[used] @ kernel
    seen = np.random.default_rng(seed).multinomial(shots, p / p.sum())
    energies = reads / size / (1 - 1 / size) * 2 * norm - norm + identity
    best = int(np.argmax(seen))
    exact = problem["active_space_energy"]
    return {"energy": float(energies[best]), "error": float(energies[best] - exact), "resolution": 2 * norm / size, "ground_weight": float(weight[abs(e - exact) < 1e-6].sum()),
            "times_read": int(seen[best]), "shots": shots, "bits": bits, "evolution_time": (size - 1) * math.pi / norm * (1 - 1 / size), "exact": exact,
            "assumption": "exact time evolution without errors of a product formula and without noise"}


def phase_estimation_cost(problem: Mapping[str, Any], *, error: float = 0.0016, failure: float = 0.01, write_out: bool = False) -> dict[str, Any]:
    """Logical and physical cost of phase estimation to an energy error in hartree (0.0016 is 1 kcal/mol).

    The Hamiltonian is tapered first. A walk step over L terms and m index qubits uses the standard construction: L - 1 + m
    logical ANDs of 4 T gates and 2 (L - 1) rotations. The number of steps is pi * one-norm / (2 * error). ``write_out``
    counts the same step without helper qubits as well, from the circuit that :func:`sansqrit.algorithms_a22.qubitized_energy`
    runs (at most 8 tapered qubits and 256 terms; this can take a minute). Physical numbers are a range over assumed machines, listed in ``assumptions``.
    """
    from .algorithms_a22 import pauli_block, qubitization_walk
    from .chemistry_a22 import taper_for_electrons
    from .estimate_a24 import ASSUMPTIONS, _scenario, logical_counts
    from .quantum.observables import PauliSum
    if not (0 < error < 1 and 0 < failure < 1):
        raise ValidationError("error and failure must be between 0 and 1")
    h = problem["qubit_hamiltonian"]
    if problem["alpha"] == problem["beta"]:
        h = taper_for_electrons(h, problem["electrons"])["hamiltonian"]
    n = h.n_qubits
    constant = float(np.real(h.terms.get("I" * n, 0.0)))
    h = PauliSum(n, {w: c for w, c in h.terms.items() if set(w) != {"I"}})
    norm = float(sum(abs(c) for c in h.terms.values()))
    steps = max(1, math.ceil(math.pi * norm / (2 * error)))
    register = max(1, math.ceil(math.log2(steps + 1)))
    terms, written = len(h.terms), None
    index = max(1, (terms - 1).bit_length())
    if write_out:
        if n > 8 or terms > 256:
            raise ResourceLimitExceeded("the step is written out for at most 8 qubits after tapering and 256 terms")
        block = pauli_block(h)
        written = logical_counts(qubitization_walk(block, control=block.n + block.m, width=block.n + block.m + 1))
    one = {"t_gates": 4 * (terms - 1 + index), "rotations": 2 * (terms - 1)}
    counts = {"qubits": n + 2 * index + register, "t_gates": one["t_gates"] * steps, "rotations": one["rotations"] * steps}
    share = failure / 10 / max(1, counts["rotations"])
    typical, worst = 3 * math.log2(1 / share), 10 + 4 * math.log2(1 / share)
    rows = {name: _scenario(counts, p, c, r, failure, 0.01, 0.1)
            for name, p, c, r in zip(("low", "nominal", "high"), (5e-4, 1e-3, 2e-3), (5e-7, 1e-6, 2e-6), (typical, typical, worst))}
    return {"error": error, "one_norm": norm, "constant": constant, "terms": len(h.terms), "system_qubits": n, "walk_steps": steps, "gates_per_step": one, "gates_per_step_written_out": written, "logical": counts,
            "physical": rows, "assumptions": list(ASSUMPTIONS) + ["one run succeeds in reading the ground state; divide by its weight in the start state for the expected time"]}


__all__ = ["ClusterAnsatz", "cluster_energy", "excited_energies", "phase_estimation", "phase_estimation_cost"]
