"""Variational algorithms: ansatz registry, VQE, QAOA, quantum kernels and a VQC classifier.

Register rows V2-027 (ansatz registry), V2-038 (VQE general Hamiltonian),
V2-039 (QAOA with independent angles), V2-040 (VQC), V2-041 (quantum kernels),
QML-012 (hardware-efficient / problem-aware ansatz), FP-09.

Every result reports the exact reference (diagonalisation or brute force) when
the system is small enough, so convergence is measured, never asserted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..contracts import Maturity
from ..errors import ResourceLimitExceeded, ValidationError
from .circuit_ir import CircuitIR
from .gradients import parameter_shift_gradient
from .observables import PauliSum
from .optimizers import minimize
from .parameters import ParameterVector
from .simulator import StatevectorSimulator

EXACT_REFERENCE_MAX_QUBITS = 14
QAOA_MAX_QUBITS = 20

# ------------------------------------------------------------------ ansatz registry
ANSATZ_REGISTRY: dict[str, Callable[..., CircuitIR]] = {}


def register_ansatz(name: str) -> Callable[[Callable[..., CircuitIR]], Callable[..., CircuitIR]]:
    def deco(fn: Callable[..., CircuitIR]) -> Callable[..., CircuitIR]:
        ANSATZ_REGISTRY[name] = fn
        return fn
    return deco


@register_ansatz("hardware_efficient")
def hardware_efficient_ansatz(n_qubits: int, layers: int = 2, *, entanglement: str = "linear",
                              rotations: Sequence[str] = ("Ry", "Rz"), name: str = "theta") -> CircuitIR:
    """Layers of single-qubit rotations followed by a CNOT entangler (linear, ring or full)."""
    nrot = len(rotations)
    theta = ParameterVector(name, n_qubits * nrot * (layers + 1))
    c = CircuitIR(n_qubits, name="hardware_efficient")
    k = 0

    def rot_layer() -> None:
        nonlocal k
        for q in range(n_qubits):
            for r in rotations:
                c.append(r, [q], [theta[k]]); k += 1

    for _ in range(layers):
        rot_layer()
        pairs = _pairs(n_qubits, entanglement)
        for a, b in pairs:
            c.cx(a, b)
    rot_layer()
    return c


@register_ansatz("real_amplitudes")
def real_amplitudes(n_qubits: int, layers: int = 2, *, entanglement: str = "linear") -> CircuitIR:
    return hardware_efficient_ansatz(n_qubits, layers, entanglement=entanglement, rotations=("Ry",))


def _pairs(n: int, entanglement: str) -> list[tuple[int, int]]:
    if n < 2:
        return []
    if entanglement == "linear":
        return [(q, q + 1) for q in range(n - 1)]
    if entanglement == "ring":
        return [(q, (q + 1) % n) for q in range(n)] if n > 2 else [(0, 1)]
    if entanglement == "full":
        return [(a, b) for a in range(n) for b in range(a + 1, n)]
    raise ValidationError("entanglement must be linear, ring or full")


@register_ansatz("qaoa")
def qaoa_ansatz(cost: PauliSum, p: int = 1, *, mixer: str = "x") -> CircuitIR:
    """QAOA circuit with independent angles gamma[l], beta[l] per layer (V2-039).

    The cost operator must be diagonal (I/Z strings, at most two Z per term).
    """
    n = cost.n_qubits
    for lab in cost.terms:
        if set(lab) - {"I", "Z"} or lab.count("Z") > 2:
            raise ValidationError(f"QAOA cost term {lab} must be diagonal with at most two Z")
    gamma, beta = ParameterVector("gamma", p), ParameterVector("beta", p)
    c = CircuitIR(n, name=f"qaoa_p{p}")
    for q in range(n):
        c.h(q)
    for layer in range(p):
        for lab, coef in cost.terms.items():
            zs = [n - 1 - i for i, ch in enumerate(lab) if ch == "Z"]
            if len(zs) == 1:
                c.rz(2 * coef * gamma[layer], zs[0])
            elif len(zs) == 2:
                c.rzz(2 * coef * gamma[layer], zs[0], zs[1])
        for q in range(n):
            c.rx(2 * beta[layer], q)
    return c


def get_ansatz(name: str, *args: Any, **kwargs: Any) -> CircuitIR:
    if name not in ANSATZ_REGISTRY:
        raise ValidationError(f"unknown ansatz {name!r}; registered: {sorted(ANSATZ_REGISTRY)}")
    return ANSATZ_REGISTRY[name](*args, **kwargs)


# --------------------------------------------------------------------------- VQE
@dataclass
class VQEResult:
    energy: float
    parameters: list[float]
    iterations: int
    evaluations: int
    history: list[float]
    exact_energy: float | None
    error: float | None
    converged: bool
    optimizer: str
    gradient_method: str
    maturity: str = Maturity.EDUCATIONAL.value
    notes: str = ""


def vqe(hamiltonian: PauliSum, ansatz: CircuitIR | None = None, *, optimizer: str = "L-BFGS-B",
        initial_point: Sequence[float] | None = None, maxiter: int = 300, seed: int | None = 0,
        tol: float = 1e-4, learning_rate: float = 0.1) -> VQEResult:
    """Variational quantum eigensolver on the exact statevector simulator.

    ``converged`` is True only when an exact reference exists and the error is
    below ``tol`` (Hartree for chemistry Hamiltonians); otherwise it is False and
    the notes say why.
    """
    n = hamiltonian.n_qubits
    ansatz = ansatz if ansatz is not None else hardware_efficient_ansatz(n, layers=2)
    if ansatz.n_qubits != n:
        raise ValidationError("ansatz and Hamiltonian qubit counts differ")
    params = ansatz.parameters
    rng = np.random.default_rng(seed)
    x0 = np.asarray(initial_point, dtype=float) if initial_point is not None else rng.uniform(-0.1, 0.1, len(params)) + 0.05
    sim = StatevectorSimulator()

    def energy(x: np.ndarray) -> float:
        return hamiltonian.expectation(sim.statevector(ansatz.bind(dict(zip(params, x)))))

    def grad(x: np.ndarray) -> np.ndarray:
        return parameter_shift_gradient(ansatz, hamiltonian, list(x)).gradient

    res = minimize(energy, x0, method=optimizer, jac=grad, maxiter=maxiter, seed=seed, learning_rate=learning_rate)
    exact = hamiltonian.ground_energy() if n <= EXACT_REFERENCE_MAX_QUBITS else None
    err = abs(res.fun - exact) if exact is not None else None
    conv = err is not None and err < tol
    notes = "" if exact is not None else "no exact reference above 14 qubits; convergence not certified"
    return VQEResult(float(res.fun), [float(v) for v in res.x], res.nit, res.nfev, res.history, exact, err, conv,
                     optimizer, "parameter_shift" if optimizer in {"L-BFGS-B", "BFGS", "SLSQP", "adam", "gradient_descent"} else "none",
                     notes=notes)


# -------------------------------------------------------------------------- QAOA
@dataclass
class QAOAResult:
    best_bitstring: str
    best_cost: float
    expected_cost: float
    gammas: list[float]
    betas: list[float]
    counts: dict[str, int]
    exact_optimum: float | None
    approximation_gap: float | None
    p: int
    evaluations: int
    maturity: str = Maturity.EDUCATIONAL.value
    notes: str = "QAOA on a classical statevector simulator; no quantum advantage is implied."
    history: list[float] = field(default_factory=list)


def qaoa(cost: PauliSum, p: int = 1, *, shots: int = 1024, optimizer: str = "COBYLA", seed: int | None = 0,
         restarts: int = 3, maxiter: int = 200, bit_cost: Callable[[str], float] | None = None) -> QAOAResult:
    """Run QAOA for a diagonal cost Hamiltonian (minimisation) with independent angles per layer."""
    n = cost.n_qubits
    if n > QAOA_MAX_QUBITS:
        raise ResourceLimitExceeded(f"QAOA statevector simulation of {n} qubits refused (limit {QAOA_MAX_QUBITS})",
                                    details={"alternatives": ["simulated-annealing", "highs on the original problem"]})
    circ = qaoa_ansatz(cost, p)
    params = circ.parameters  # beta[...] then gamma[...] (sorted by name)
    sim = StatevectorSimulator(seed=seed)
    rng = np.random.default_rng(seed)
    diag = _diagonal(cost)

    def expval(x: np.ndarray) -> float:
        psi = sim.statevector(circ.bind(dict(zip(params, x))))
        return float(np.real(np.sum(np.abs(psi) ** 2 * diag)))

    best = None
    evals = 0
    hist: list[float] = []
    for r in range(max(1, restarts)):
        x0 = rng.uniform(0, math.pi, len(params)) * np.array([0.5 if prm.name.startswith("beta") else 1.0 for prm in params])
        res = minimize(expval, x0, method=optimizer, maxiter=maxiter)
        evals += res.nfev
        hist.extend(res.history)
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    bound = circ.bind(dict(zip(params, best.x)))
    counts = StatevectorSimulator(seed=seed).run(bound, shots)
    if bit_cost is None:
        def bit_cost(b: str) -> float:
            return float(diag[int(b, 2)])
    best_bs = min(counts, key=lambda b: (bit_cost(b), -counts[b]))
    exact = float(diag.min())
    gap = abs(bit_cost(best_bs) - exact)
    betas = [float(v) for prm, v in zip(params, best.x) if prm.name.startswith("beta")]
    gammas = [float(v) for prm, v in zip(params, best.x) if prm.name.startswith("gamma")]
    return QAOAResult(best_bs, float(bit_cost(best_bs)), float(best.fun), gammas, betas, counts, exact, gap, p, evals,
                      history=hist)


def _diagonal(cost: PauliSum) -> np.ndarray:
    n = cost.n_qubits
    idx = np.arange(1 << n)
    out = np.zeros(1 << n)
    for lab, c in cost.terms.items():
        mask = 0
        for k, ch in enumerate(lab):
            if ch == "Z":
                mask |= 1 << (n - 1 - k)
        par = np.array([bin(int(v)).count("1") & 1 for v in (idx & mask)]) if mask else np.zeros(1 << n, dtype=int)
        out += c * np.where(par, -1.0, 1.0)
    return out


def qaoa_maxcut(n_nodes: int, edges: Sequence[tuple[int, int] | tuple[int, int, float]], p: int = 1, **kwargs: Any) -> QAOAResult:
    """QAOA for MaxCut; ``best_cost`` is minus the cut value of the best sampled bitstring."""
    from .observables import maxcut_hamiltonian
    return qaoa(maxcut_hamiltonian(n_nodes, edges), p, **kwargs)


# ------------------------------------------------------------- kernels and VQC
def zz_feature_map(n_features: int, reps: int = 2) -> Callable[[Sequence[float]], CircuitIR]:
    """Second-order Pauli-Z feature map builder: x -> circuit."""
    def build(x: Sequence[float]) -> CircuitIR:
        if len(x) != n_features:
            raise ValidationError(f"expected {n_features} features, got {len(x)}")
        c = CircuitIR(n_features, name="zz_feature_map")
        for _ in range(reps):
            for q in range(n_features):
                c.h(q); c.p(2 * float(x[q]), q)
            for a in range(n_features):
                for b in range(a + 1, n_features):
                    c.cx(a, b); c.p(2 * (math.pi - float(x[a])) * (math.pi - float(x[b])), b); c.cx(a, b)
        return c
    return build


def quantum_kernel_matrix(X: Sequence[Sequence[float]], Y: Sequence[Sequence[float]] | None = None, *,
                          feature_map: Callable[[Sequence[float]], CircuitIR] | None = None) -> np.ndarray:
    """Fidelity kernel K_ij = |<phi(x_i)|phi(y_j)>|^2 evaluated exactly (V2-041)."""
    X = np.asarray(X, dtype=float)
    Y = X if Y is None else np.asarray(Y, dtype=float)
    fm = feature_map or zz_feature_map(X.shape[1])
    sim = StatevectorSimulator()
    sx = [sim.statevector(fm(x)) for x in X]
    sy = sx if Y is X else [sim.statevector(fm(y)) for y in Y]
    return np.array([[abs(np.vdot(a, b)) ** 2 for b in sy] for a in sx])


class QuantumKernelClassifier:
    """Kernel ridge classifier on a quantum fidelity kernel (binary labels -1/+1 or 0/1)."""

    maturity = Maturity.EDUCATIONAL

    def __init__(self, *, reg: float = 1e-3, feature_map: Callable[[Sequence[float]], CircuitIR] | None = None) -> None:
        self.reg = reg
        self.feature_map = feature_map

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "QuantumKernelClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValidationError("QuantumKernelClassifier supports binary classification")
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        self.feature_map = self.feature_map or zz_feature_map(X.shape[1])
        K = quantum_kernel_matrix(X, feature_map=self.feature_map)
        self.alpha_ = np.linalg.solve(K + self.reg * np.eye(len(X)), t)
        self.X_ = X
        return self

    def decision_function(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        K = quantum_kernel_matrix(np.asarray(X, dtype=float), self.X_, feature_map=self.feature_map)
        return K @ self.alpha_

    def predict(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, self.classes_[1], self.classes_[0])

    def score(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))


class VariationalClassifier:
    """Angle-encoded variational quantum classifier trained with parameter-shift gradients (V2-040)."""

    maturity = Maturity.EDUCATIONAL

    def __init__(self, n_features: int, layers: int = 2, *, optimizer: str = "adam", maxiter: int = 60,
                 learning_rate: float = 0.1, seed: int | None = 0) -> None:
        self.n = n_features
        self.layers = layers
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.lr = learning_rate
        self.seed = seed
        self.ansatz = hardware_efficient_ansatz(n_features, layers, rotations=("Ry",), name="w")
        self.obs = PauliSum.single(n_features, {0: "Z"})

    def _circuit(self, x: Sequence[float]) -> CircuitIR:
        enc = CircuitIR(self.n, name="angle_encoding")
        for q, v in enumerate(x):
            enc.ry(float(v), q)
        return enc.compose(self.ansatz)

    def _scores(self, X: np.ndarray, w: np.ndarray) -> np.ndarray:
        params = self.ansatz.parameters
        return np.array([self.obs.expectation(self._circuit(x).bind(dict(zip(params, w))).statevector()) for x in X])

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "VariationalClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        params = self.ansatz.parameters
        rng = np.random.default_rng(self.seed)
        w0 = rng.uniform(-0.5, 0.5, len(params))

        def loss(w: np.ndarray) -> float:
            return float(np.mean((self._scores(X, w) - t) ** 2))

        def grad(w: np.ndarray) -> np.ndarray:
            g = np.zeros(len(w))
            s = self._scores(X, w)
            for x, si, ti in zip(X, s, t):
                c = self._circuit(x)
                gi = parameter_shift_gradient(c, self.obs, dict(zip(params, w))).gradient
                g += 2 * (si - ti) * gi
            return g / len(X)

        res = minimize(loss, w0, method=self.optimizer, jac=grad, maxiter=self.maxiter, learning_rate=self.lr, seed=self.seed)
        self.weights_ = res.x
        self.history_ = res.history
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        s = self._scores(np.asarray(X, dtype=float), self.weights_)
        return np.where(s >= 0, self.classes_[1], self.classes_[0])

    def score(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
