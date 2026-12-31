"""Unitary, state, Clifford and Clifford+T synthesis, and translation to native gate sets.

Matrices are little-endian (qubit 0 is the least significant index bit), like ``CircuitIR.unitary_matrix``.
Every routine keeps the global phase in ``CircuitIR.global_phase`` unless its report says otherwise.

References: Shende, Bullock, Markov (quant-ph/0406176) for the recursive decomposition; Vatan and Williams
(quant-ph/0308006) for the three-CNOT circuit; Aaronson and Gottesman (quant-ph/0406196) for tableaux;
Matsumoto and Amano (0806.3834) for the Clifford+T normal form.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import product

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1]).astype(complex)
_PAULI = (_X, _Y, _Z)
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / math.sqrt(2)


def _check_unitary(u, max_qubits: int) -> tuple[np.ndarray, int]:
    u = np.asarray(u, dtype=complex)
    n = int(u.shape[0]).bit_length() - 1 if u.ndim == 2 and u.shape[0] else 0
    if u.ndim != 2 or u.shape != (1 << n, 1 << n) or n < 1 or not np.isfinite(u).all():
        raise ValidationError("a square matrix on whole qubits is required")
    if n > max_qubits:
        raise ResourceLimitExceeded(f"{n} qubits exceeds the synthesis limit of {max_qubits}")
    if not np.allclose(u.conj().T @ u, np.eye(1 << n), atol=1e-8):
        raise ValidationError("matrix is not unitary", code="SQ-217")
    return u, n


def phase_distance(a, b) -> float:
    """Spectral-norm distance between two unitaries, minimised over global phase."""
    values = np.angle(np.linalg.eigvals(np.asarray(a).conj().T @ np.asarray(b)))
    values = np.sort(values)
    gaps = np.diff(np.append(values, values[0] + 2 * math.pi))
    spread = 2 * math.pi - gaps.max()  # smallest arc holding every eigenvalue
    return float(2 * math.sin(min(spread / 4, math.pi / 2)))


def _extend(out: CircuitIR, sub: CircuitIR, qubits, condition=None) -> None:
    for ins in sub:
        out.append(ins.name, [qubits[q] for q in ins.qubits], ins.params, matrix=ins.matrix, condition=condition)
    if condition is None:  # the phase of a classically selected branch is not observable
        out.global_phase += sub.global_phase


def instruction_matrix(ins) -> np.ndarray:
    """Little-endian matrix of one bound gate, with the gate's first listed qubit as bit 0."""
    c = CircuitIR(len(ins.qubits)).append(ins.name, range(len(ins.qubits)), ins.params, matrix=ins.matrix)
    return c.unitary_matrix()


# ------------------------------------------------------------------ one qubit
def zyz_angles(u) -> tuple[float, float, float, float]:
    """(theta, phi, lam, phase) with u = exp(i phase) U3(theta, phi, lam)."""
    u = np.asarray(u, dtype=complex)
    theta = 2 * math.atan2(abs(u[1, 0]), abs(u[0, 0]))
    if abs(u[0, 0]) < 1e-12:
        return theta, float(np.angle(u[1, 0])), float(np.angle(-u[0, 1])), 0.0
    phase = float(np.angle(u[0, 0]))
    if abs(u[0, 0]) >= abs(u[1, 0]):
        # Preserve phi + lam from the O(1) diagonal entries so tiny off-diagonals
        # cannot amplify floating-point phase noise into the diagonal.
        sum_pl = float(np.angle(u[1, 1])) - phase
        if abs(u[1, 0]) < 1e-12:
            return theta, 0.0, sum_pl, phase
        phi = float(np.angle(u[1, 0])) - phase
        return theta, phi, sum_pl - phi, phase
    return theta, float(np.angle(u[1, 0])) - phase, float(np.angle(-u[0, 1])) - phase, phase


def _one_qubit(c: CircuitIR, u, q: int) -> None:
    theta, phi, lam, phase = zyz_angles(u)
    c.global_phase += phase
    if not np.allclose([math.sin(theta / 2), math.sin((phi + lam) / 2), 1 - math.cos(phi + lam)], 0, atol=1e-12):
        c.append("U3", [q], [theta, phi, lam])


# ------------------------------------------------------------------ two qubits
def _split_kron(m) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(m).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, v = np.linalg.svd(t)
    a, b = u[:, 0].reshape(2, 2) * math.sqrt(s[0]), v[0].reshape(2, 2) * math.sqrt(s[0])
    scale = np.sqrt(abs(np.linalg.det(b)))
    return a * scale, b / scale


def _canonical(a, b, c) -> np.ndarray:
    d = np.ones(4)
    basis = np.array([d] + [np.real(np.diag(_MAGIC.conj().T @ np.kron(p, p) @ _MAGIC)) for p in _PAULI])
    return _MAGIC @ np.diag(np.exp(1j * (a * basis[1] + b * basis[2] + c * basis[3]))) @ _MAGIC.conj().T


@dataclass(frozen=True)
class KAK:
    """u = left @ exp(i(a XX + b YY + c ZZ)) @ right, pi/4 >= a >= b >= |c|; left and right are local."""
    left: np.ndarray
    coordinates: tuple[float, float, float]
    right: np.ndarray

    @property
    def cnots(self) -> int:
        a, b, c = self.coordinates
        if max(a, b, abs(c)) < 1e-8:
            return 0
        if abs(a - math.pi / 4) < 1e-8 and max(b, abs(c)) < 1e-8:
            return 1
        return 2 if abs(c) < 1e-8 else 3


def kak_decompose(u) -> KAK:
    """Cartan decomposition with canonical Weyl-chamber coordinates."""
    u, n = _check_unitary(u, 2)
    if n != 2:
        raise ValidationError("KAK needs a two-qubit unitary")
    m = _MAGIC.conj().T @ (u / np.linalg.det(u) ** 0.25) @ _MAGIC
    gram = m.T @ m
    rng = np.random.default_rng(7)
    for _ in range(64):
        w = rng.normal(size=2)
        _, p = np.linalg.eigh(w[0] * gram.real + w[1] * gram.imag)
        d = p.T @ gram @ p
        if np.allclose(d, np.diag(np.diag(d)), atol=1e-10):
            break
    else:
        raise ValidationError("could not diagonalise the magic-basis Gram matrix")
    if np.linalg.det(p) < 0:
        p[:, 0] *= -1
    angles = np.angle(np.diag(d)) / 2
    k = (m @ p @ np.diag(np.exp(-1j * angles)))
    if np.linalg.det(k).real < 0:
        angles[0] += math.pi
        k[:, 0] *= -1
    basis = np.array([np.ones(4)] + [np.real(np.diag(_MAGIC.conj().T @ np.kron(q, q) @ _MAGIC)) for q in _PAULI])
    x = list(basis @ angles / 4)[1:]
    left, right = _MAGIC @ k @ _MAGIC.conj().T, _MAGIC @ p.T @ _MAGIC.conj().T

    def flip(i, j):  # conjugation by one Pauli changes two signs
        nonlocal left, right
        g = np.kron(_PAULI[3 - i - j], _I)
        left, right = left @ g, g @ right
        x[i], x[j] = -x[i], -x[j]

    def shift(i):
        nonlocal right
        t = math.floor(x[i] / (math.pi / 2) + 0.5 - 1e-12)
        if t:
            right = np.linalg.matrix_power(1j * np.kron(_PAULI[i], _PAULI[i]), t % 4) @ right
            x[i] -= t * math.pi / 2

    def swap(i, j):
        nonlocal left, right
        s = _PAULI[3 - i - j]
        v = (_I - 1j * s) / math.sqrt(2)
        g = np.kron(v, v)
        left, right = left @ g, g.conj().T @ right
        x[i], x[j] = x[j], x[i]

    for i in range(3):
        shift(i)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if abs(x[i]) < abs(x[j]) - 1e-13:
            swap(i, j)
    if x[0] < 0:
        flip(0, 2)
    if x[1] < 0:
        flip(1, 2)
    if abs(x[0] - math.pi / 4) < 1e-10 and x[2] < 0:
        right = np.linalg.matrix_power(1j * np.kron(_X, _X), 1) @ right
        x[0] -= math.pi / 2
        flip(0, 2)
    phase = np.trace((left @ _canonical(*x) @ right).conj().T @ u) / 4
    if abs(abs(phase) - 1) > 1e-7:
        raise ValidationError("KAK reconstruction failed its accuracy check")
    return KAK(left * phase, tuple(float(v) for v in x), right)


def _template(a, b, c, cnots) -> CircuitIR:
    t = CircuitIR(2)
    if cnots == 1:
        t.cx(0, 1)
    elif cnots == 2:
        t.cx(0, 1).rx(-2 * a, 0).rz(-2 * b, 1).cx(0, 1)
    elif cnots == 3:
        t.cx(1, 0).rz(math.pi / 2 - 2 * c, 0).ry(2 * a - math.pi / 2, 1).cx(0, 1).ry(math.pi / 2 - 2 * b, 1).cx(1, 0)
    return t


def _match(target: KAK, template: CircuitIR) -> CircuitIR | None:
    """Add local gates so that ``template`` equals ``target``; None if the two are not locally equivalent."""
    t = kak_decompose(template.unitary_matrix())
    if not np.allclose(t.coordinates, target.coordinates, atol=1e-7):
        return None
    pre, post = t.right.conj().T @ target.right, target.left @ t.left.conj().T
    out = CircuitIR(2)
    for m, stage in ((pre, "pre"), (post, "post")):
        high, low = _split_kron(m)
        if stage == "post":
            _extend(out, template, (0, 1))
        _one_qubit(out, low, 0)
        _one_qubit(out, high, 1)
    return out


def _clean_two(k: KAK, cnots: int) -> CircuitIR:
    a, b, c = k.coordinates
    options = [(a, b, c)] + [tuple(s * v for s, v in zip(signs, (a, b, c))) for signs in product((1, -1), repeat=3)]
    for x in options:
        out = _match(k, _template(*x, cnots))
        if out is not None:
            return out
    raise ValidationError("no two-qubit template matched")


def two_qubit_circuit(u, *, max_error: float = 0.0) -> tuple[CircuitIR, dict]:
    """Synthesise U(4) with at most three CNOTs.

    With ``max_error`` > 0 the fewest CNOTs whose phase-free spectral error stays within it are used;
    the exact circuit is the fallback.
    """
    if not 0 <= max_error < 1:
        raise ValidationError("max_error must be in [0, 1)")
    start = time.perf_counter()
    k = kak_decompose(u)
    a, b, c = k.coordinates
    chosen, count = k, k.cnots
    for n, x in enumerate(((0.0, 0.0, 0.0), (math.pi / 4, 0.0, 0.0), (a, b, 0.0))):
        if n >= k.cnots or not max_error:
            break
        if phase_distance(_canonical(*x), _canonical(a, b, c)) <= max_error:
            chosen, count = KAK(k.left, x, k.right), n
            break
    out = _clean_two(chosen, count)
    error = phase_distance(out.unitary_matrix(), u)
    return out, {"cnots": count, "exact_cnots": k.cnots, "error": error, "coordinates": k.coordinates,
                 "approximate": count < k.cnots, "depth": out.depth(), "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ n qubits
def _multiplexed(c: CircuitIR, gate: str, angles, controls, target) -> None:
    """Uniformly controlled Ry or Rz; angles[j] applies when the controls read j (controls[0] is bit 0)."""
    size = len(angles)
    if np.allclose(angles, 0, atol=1e-13):
        return
    gray = [i ^ (i >> 1) for i in range(size)]
    turned = [sum((-1) ** bin(j & g).count("1") * angles[j] for j in range(size)) / size for g in gray]
    for i, t in enumerate(turned):
        if abs(t) > 1e-14:
            c.append(gate, [target], [t])
        if size > 1:
            changed = gray[i] ^ gray[(i + 1) % size]
            c.cx(controls[changed.bit_length() - 1], target)


def _shannon(c: CircuitIR, u, qubits) -> None:
    from scipy.linalg import cossin, schur
    n = len(qubits)
    if n == 1:
        _one_qubit(c, u, qubits[0])
        return
    if n == 2:
        k = kak_decompose(u)
        _extend(c, _clean_two(k, k.cnots), qubits)
        return
    half = u.shape[0] // 2
    (u1, u2), theta, (v1, v2) = cossin(u, p=half, q=half, separate=True)
    low, top = qubits[:-1], qubits[-1]

    def demultiplex(a, b):
        t, v = schur(a @ b.conj().T, output="complex")
        d = np.exp(1j * np.angle(np.diag(t)) / 2)
        return v, d, np.diag(d) @ v.conj().T @ b
    va, da, wa = demultiplex(v1, v2)
    ua, db, wb = demultiplex(u1, u2)
    _shannon(c, wa, low)
    _multiplexed(c, "Rz", -2 * np.angle(da), low, top)
    _shannon(c, va, low)
    _multiplexed(c, "Ry", 2 * np.asarray(theta), low, top)
    _shannon(c, wb, low)
    _multiplexed(c, "Rz", -2 * np.angle(db), low, top)
    _shannon(c, ua, low)


def synthesize_unitary(u, *, max_qubits: int = 6) -> tuple[CircuitIR, dict]:
    """Recursive cosine-sine synthesis with KAK leaves; global phase is exact.

    The CNOT count is at most 3 for two qubits and (9/16) 4^n - (3/2) 2^n beyond.
    """
    u, n = _check_unitary(u, max_qubits)
    start = time.perf_counter()
    c = CircuitIR(n)
    _shannon(c, u, list(range(n)))
    elapsed = time.perf_counter() - start
    bound = {1: 0, 2: 3}.get(n, 9 * 4 ** n // 16 - 3 * 2 ** n // 2)
    error = float(np.linalg.norm(c.unitary_matrix() - u, 2))
    if error > 1e-6:
        raise ValidationError(f"synthesis failed its accuracy check ({error:.2g})")
    return c, {"cnots": c.count_ops().get("CNOT", 0), "cnot_bound": bound, "gates": len(c), "depth": c.depth(),
               "error": error, "seconds": elapsed}


def _diagonal(c: CircuitIR, phase) -> None:
    """Append diag(exp(i phase)) on all wires with multiplexed Rz rotations (at most 2^n - 2 CNOTs)."""
    for q in range(c.n_qubits):
        pair = np.asarray(phase, float).reshape(-1, 2)
        _multiplexed(c, "Rz", pair[:, 1] - pair[:, 0], list(range(q + 1, c.n_qubits)), q)
        phase = pair.mean(axis=1)
    c.global_phase += float(phase[0])


def prepare_state(vector, *, max_qubits: int = 12) -> tuple[CircuitIR, dict]:
    """Circuit that maps |0...0> to ``vector`` using multiplexed Ry and Rz rotations."""
    v = np.asarray(vector, dtype=complex).reshape(-1)
    n = len(v).bit_length() - 1
    if len(v) != 1 << n or n < 1 or not np.isfinite(v).all():
        raise ValidationError("state length must be a power of two")
    if n > max_qubits:
        raise ResourceLimitExceeded(f"state preparation is limited to {max_qubits} qubits")
    if abs(np.linalg.norm(v) - 1) > 1e-8:
        raise ValidationError("state must be normalised")
    c = CircuitIR(n)
    size = np.abs(v) ** 2
    for q in range(n - 1, -1, -1):
        weight = size.reshape(1 << (n - 1 - q), 2, -1).sum(axis=2)
        _multiplexed(c, "Ry", 2 * np.arctan2(np.sqrt(weight[:, 1]), np.sqrt(weight[:, 0])), list(range(q + 1, n)), q)
    _diagonal(c, np.where(np.abs(v) > 1e-14, np.angle(v), 0.0))
    fidelity = float(abs(np.vdot(v, c.statevector())) ** 2)
    return c, {"cnots": c.count_ops().get("CNOT", 0), "depth": c.depth(), "fidelity": fidelity}


def synthesize_isometry(v, *, max_qubits: int = 6) -> tuple[CircuitIR, dict]:
    """Circuit C with C |j> = v[:, j] for j < number of columns; the high input qubits start in |0>."""
    v = np.asarray(v, dtype=complex)
    if v.ndim != 2 or v.shape[1] < 1 or v.shape[1] > v.shape[0] or v.shape[1] & (v.shape[1] - 1):
        raise ValidationError("an isometry needs 2^n rows and 2^m <= 2^n columns")
    if v.shape[0] > 1 << max_qubits:
        raise ResourceLimitExceeded(f"isometry synthesis is limited to {max_qubits} qubits")
    if not np.allclose(v.conj().T @ v, np.eye(v.shape[1]), atol=1e-8):
        raise ValidationError("columns are not orthonormal")
    q, r = np.linalg.qr(v, mode="complete")
    q[:, :v.shape[1]] = v
    if v.shape[1] == 1:
        return prepare_state(v[:, 0], max_qubits=max_qubits)
    c, report = synthesize_unitary(q, max_qubits=max_qubits)
    return c, {**report, "error": float(np.linalg.norm(c.unitary_matrix()[:, :v.shape[1]] - v, 2))}


# ------------------------------------------------------------------ Clifford
class CliffordTableau:
    """Images of X_i (rows 0..n-1) and Z_i (rows n..2n-1) under conjugation U P U^dagger."""

    def __init__(self, n: int):
        if not 1 <= n <= 2000:
            raise ResourceLimitExceeded("tableau limited to 2000 qubits")
        self.n = n
        self.x = np.zeros((2 * n, n), bool)
        self.z = np.zeros((2 * n, n), bool)
        self.sign = np.zeros(2 * n, bool)
        self.x[np.arange(n), np.arange(n)] = True
        self.z[np.arange(n, 2 * n), np.arange(n)] = True

    def h(self, q):
        self.sign ^= self.x[:, q] & self.z[:, q]
        self.x[:, q], self.z[:, q] = self.z[:, q].copy(), self.x[:, q].copy()

    def s(self, q):
        self.sign ^= self.x[:, q] & self.z[:, q]
        self.z[:, q] ^= self.x[:, q]

    def cx(self, a, b):
        self.sign ^= self.x[:, a] & self.z[:, b] & ~(self.x[:, b] ^ self.z[:, a])
        self.x[:, b] ^= self.x[:, a]
        self.z[:, a] ^= self.z[:, b]

    _WORDS = {"I": "", "H": "h", "S": "s", "Z": "ss", "Sdg": "sss", "X": "hssh", "Y": "sshssh", "SX": "hsh", "SXdg": "hsssh"}

    def apply(self, name: str, qubits) -> None:
        if name in self._WORDS:
            for g in self._WORDS[name]:
                getattr(self, g)(qubits[0])
        elif name == "CNOT":
            self.cx(*qubits)
        elif name == "CZ":
            self.h(qubits[1]); self.cx(*qubits); self.h(qubits[1])
        elif name == "CY":
            self.apply("Sdg", qubits[1:]); self.cx(*qubits); self.s(qubits[1])
        elif name == "SWAP":
            a, b = qubits
            self.cx(a, b); self.cx(b, a); self.cx(a, b)
        else:
            raise FeatureNotAvailableError(f"{name} is not a supported Clifford gate")

    @classmethod
    def from_circuit(cls, c: CircuitIR) -> "CliffordTableau":
        t = cls(c.n_qubits)
        for ins in c:
            if ins.name == "barrier":
                continue
            if ins.condition is not None or not ins.is_gate:
                raise FeatureNotAvailableError("tableaux cover static Clifford gates only")
            t.apply(ins.name, ins.qubits)
        return t

    def __eq__(self, other) -> bool:
        return (isinstance(other, CliffordTableau) and self.n == other.n and np.array_equal(self.x, other.x)
                and np.array_equal(self.z, other.z) and np.array_equal(self.sign, other.sign))

    __hash__ = None


def clifford_equivalent(a: CircuitIR, b: CircuitIR) -> bool:
    """Exact equality up to global phase, decided by tableaux in polynomial time."""
    return a.n_qubits == b.n_qubits and CliffordTableau.from_circuit(a) == CliffordTableau.from_circuit(b)


def synthesize_clifford(source: CircuitIR | CliffordTableau) -> tuple[CircuitIR, dict]:
    """Emit an H, S, CNOT and Pauli circuit with the same tableau (equal up to global phase)."""
    start = time.perf_counter()
    target = CliffordTableau.from_circuit(source) if isinstance(source, CircuitIR) else source
    n = target.n
    t = CliffordTableau(n)
    t.x, t.z, t.sign = target.x.copy(), target.z.copy(), target.sign.copy()
    undo: list[tuple[str, tuple[int, ...]]] = []

    def do(name, *q):
        t.apply(name, q)
        undo.append((name, q))
    for i in range(n):
        for q in np.flatnonzero(t.z[i]):
            do("S" if t.x[i, q] else "H", int(q))
        support = [int(q) for q in np.flatnonzero(t.x[i])]
        if i not in support:
            do("CNOT", support[0], i)
            support.append(i)
        for q in support:
            if q != i:
                do("CNOT", i, q)
        row = n + i
        for q in range(n):
            if q != i and t.x[row, q]:
                if t.z[row, q]:
                    do("S", q)
                do("H", q)
            if q != i and t.z[row, q]:
                do("CNOT", q, i)
        if t.x[row, i]:
            do("SX", i)
        if t.sign[i]:
            do("Z", i)
        if t.sign[row]:
            do("X", i)
    inverse = {"S": "Sdg", "SX": "SXdg"}
    out = CircuitIR(n)
    for name, q in reversed(undo):
        out.append(inverse.get(name, name), q)
    if CliffordTableau.from_circuit(out) != target:
        raise ValidationError("Clifford synthesis failed its tableau check")
    before = len(source) if isinstance(source, CircuitIR) else None
    return out, {"gates_before": before, "gates": len(out), "cnots": out.count_ops().get("CNOT", 0), "depth": out.depth(),
                 "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ Clifford+T
_WORD_GATES = {"H": np.array([[1, 1], [1, -1]]) / math.sqrt(2), "S": np.diag([1, 1j]), "T": np.diag([1, np.exp(0.25j * math.pi)])}


def _quaternion(m) -> np.ndarray:
    m = np.asarray(m, dtype=complex)
    m = m / np.sqrt(np.linalg.det(m))[..., None, None] if m.ndim == 3 else m / np.sqrt(np.linalg.det(m))
    return np.stack([m[..., 0, 0].real, m[..., 0, 0].imag, m[..., 1, 0].real, m[..., 1, 0].imag], axis=-1)


def _word_matrix(word: str) -> np.ndarray:
    return reduce(np.matmul, (_WORD_GATES[g] for g in word), _I)


@lru_cache(maxsize=4)
def _clifford_t_table(t_count: int):
    """Matsumoto-Amano prefixes with at most ``t_count`` T gates, and those prefixes times all 24 Cliffords."""
    from scipy.spatial import cKDTree
    cliffords, seen, frontier = [("", _I)], [_quaternion(_I)], [("", _I)]
    while frontier:
        new = []
        for word, m in frontier:
            for g in "HS":
                p = m @ _WORD_GATES[g]
                q = _quaternion(p)
                if all(min(np.abs(q - s).max(), np.abs(q + s).max()) > 1e-9 for s in seen):
                    seen.append(q); new.append((word + g, p))
        cliffords += new; frontier = new
    prefixes = [("", _I)]
    layer = [("T", _WORD_GATES["T"]), ("HT", _word_matrix("HT")), ("SHT", _word_matrix("SHT"))]
    for _ in range(t_count):
        prefixes += layer
        layer = [(w + s, m @ _word_matrix(s)) for w, m in layer for s in ("HT", "SHT")]
    pm = np.array([m for _, m in prefixes])
    cm = np.array([m for _, m in cliffords])
    full = np.einsum("aij,bjk->abik", pm, cm).reshape(-1, 2, 2)
    q = _quaternion(full)
    return [w for w, _ in prefixes], pm, [w for w, _ in cliffords], cKDTree(np.concatenate([q, -q])), len(full)


def approximate_one_qubit(u, epsilon: float = 0.01) -> tuple[str, float]:
    """Gate word over H, S, T (matrix order, leftmost applied last) within ``epsilon`` of ``u`` up to phase."""
    u, n = _check_unitary(u, 1)
    if not 2e-3 <= epsilon < 1:
        raise ResourceLimitExceeded("this search supports 0.002 <= epsilon < 1; tighter targets need a number-theoretic method")
    best = ("", math.inf)
    for depth in (0, 2, 4, 6, 8, 10):
        prefixes, pm, cliffords, tree, size = _clifford_t_table(depth)
        rest = _quaternion(np.einsum("aji,jk->aik", pm.conj(), u))
        distance, index = tree.query(rest)
        # Quaternion chord d relates to the phase-free spectral error by the same half angle.
        near = np.flatnonzero(distance <= distance.min() + 1e-9)
        words = [prefixes[a] + prefixes[(index[a] % size) // 24] + cliffords[(index[a] % size) % 24] for a in near[:32]]
        word = min(words, key=lambda w: (w.count("T"), len(w)))
        error = phase_distance(_word_matrix(word), u)
        if error < best[1]:
            best = (word, error)
        if best[1] <= epsilon:
            return best
    raise ResourceLimitExceeded(f"best word found has error {best[1]:.3g}, above {epsilon}")


def _exact_word(u) -> str | None:
    word, error = "", math.inf
    for depth in (0, 2):
        prefixes, pm, cliffords, tree, size = _clifford_t_table(depth)
        distance, index = tree.query(_quaternion(u))
        if distance < 1e-9:
            i = int(index) % size
            return prefixes[i // 24] + cliffords[i % 24]
    return None


def _lowered_matrix(u) -> CircuitIR:
    sub = CircuitIR(len(u).bit_length() - 1)
    _shannon(sub, u, list(range(sub.n_qubits)))
    return sub


@lru_cache(maxsize=4096)
def _lowered_gate(name: str, params: tuple, width: int) -> CircuitIR:
    return _lowered_matrix(CircuitIR(width).append(name, range(width), params).unitary_matrix())


def lower_to_cnot(c: CircuitIR, *, max_gate_qubits: int = 5) -> CircuitIR:
    """Rewrite every gate as CNOT and U3 (measurements, resets, conditions and barriers are kept)."""
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, global_phase=c.global_phase)
    for ins in c:
        if not ins.is_gate and ins.name != "unitary" or ins.name == "CNOT":
            out.append(ins.name, ins.qubits, ins.params, clbits=ins.clbits, condition=ins.condition)
        elif ins.name in {"Toffoli", "CCZ", "Fredkin"}:
            _extend(out, _toffoli_like(ins.name), ins.qubits, ins.condition)
        elif ins.name in {"MCX", "MCZ"} and len(ins.qubits) > 3:
            if len(ins.qubits) > 12:
                raise ResourceLimitExceeded(f"{ins.name} on {len(ins.qubits)} qubits is too wide to synthesise")
            n = len(ins.qubits)
            sub = CircuitIR(n)
            if ins.name == "MCX":
                _one_qubit(sub, _WORD_GATES["H"], n - 1)
            _diagonal(sub, [0.0] * ((1 << n) - 1) + [math.pi])
            if ins.name == "MCX":
                _one_qubit(sub, _WORD_GATES["H"], n - 1)
            _extend(out, sub, ins.qubits, ins.condition)
        elif len(ins.qubits) > max_gate_qubits:
            raise ResourceLimitExceeded(f"{ins.name} on {len(ins.qubits)} qubits is too wide to synthesise")
        elif ins.name == "unitary":
            _extend(out, _lowered_matrix(instruction_matrix(ins)), ins.qubits, ins.condition)
        else:
            _extend(out, _lowered_gate(ins.name, ins.numeric_params(), len(ins.qubits)), ins.qubits, ins.condition)
    return out


def _toffoli_like(name: str) -> CircuitIR:
    """Seven-T circuits for the three standard three-qubit gates."""
    c = CircuitIR(3)
    if name == "Fredkin":
        c.cx(2, 1)
    if name != "CCZ":
        c.h(2)
    c.cx(1, 2).tdg(2).cx(0, 2).t(2).cx(1, 2).tdg(2).cx(0, 2).t(1).t(2).cx(0, 1).t(0).tdg(1).cx(0, 1)
    if name != "CCZ":
        c.h(2)
    if name == "Fredkin":
        c.cx(2, 1)
    return c


def lower_clifford_t(c: CircuitIR, *, epsilon: float = 0.05) -> tuple[CircuitIR, dict]:
    """Rewrite into H, S, Sdg, T, Tdg, X, Z and CNOT with total spectral error at most ``epsilon`` (up to phase).

    The error budget is split evenly over the rotations that are not exact Clifford+T gates.
    """
    start = time.perf_counter()
    if not c.is_bound() or any(i.condition or i.name in {"measure", "reset"} for i in c):
        raise FeatureNotAvailableError("Clifford+T lowering needs a bound static circuit")
    native = {"H", "S", "Sdg", "T", "Tdg", "X", "Z", "CNOT", "barrier"}
    middle = CircuitIR(c.n_qubits)
    for ins in c:
        if ins.name in native:
            middle.append(ins.name, ins.qubits)
        else:
            one = CircuitIR(c.n_qubits).append(ins.name, ins.qubits, ins.params, matrix=ins.matrix)
            _extend(middle, lower_to_cnot(one) if len(ins.qubits) > 1 else one, range(c.n_qubits))
    # Merge neighbouring one-qubit gates so that each run costs a single approximation.
    plan: list[tuple] = []
    pending: dict[int, np.ndarray] = {}
    for ins in middle:
        if len(ins.qubits) == 1 and ins.is_gate:
            q = ins.qubits[0]
            pending[q] = instruction_matrix(ins) @ pending.get(q, _I)
            continue
        for q in ins.qubits:
            if q in pending:
                plan.append((q, pending.pop(q)))
        plan.append((ins.name, ins.qubits))
    plan += list(pending.items())
    words = {k: _exact_word(p[1]) for k, p in enumerate(plan) if isinstance(p[0], int)}
    inexact = sum(w is None for w in words.values())
    share = epsilon / max(inexact, 1)
    out, spent = CircuitIR(c.n_qubits), 0.0
    for k, (head, body) in enumerate(plan):
        if not isinstance(head, int):
            out.append(head, body)
            continue
        word = words[k]
        if word is None:
            word, error = approximate_one_qubit(body, min(share, 0.99))
            spent += error
        word = word[::-1].replace("TTTTTTTT", "").replace("SSSS", "").replace("HH", "")
        for short, long in (("SSS", "Sdg"), ("SS", "Z")):
            word = word.replace(short, {"Sdg": "s", "Z": "z"}[long])
        for g in word:
            out.append({"s": "Sdg", "z": "Z"}.get(g, g), [head])
    ops = out.count_ops()
    return out, {"epsilon": epsilon, "error_bound": spent, "approximated_rotations": inexact,
                 "t_count": ops.get("T", 0) + ops.get("Tdg", 0), "t_depth": t_depth(out), "gates": len(out),
                 "cnots": ops.get("CNOT", 0), "depth": out.depth(), "seconds": time.perf_counter() - start}


def t_depth(c: CircuitIR) -> int:
    level = [0] * c.n_qubits
    for ins in c:
        top = max(level[q] for q in ins.qubits) + (ins.name in {"T", "Tdg"})
        for q in ins.qubits:
            level[q] = top
    return max(level, default=0)


# ------------------------------------------------------------------ native gate sets
NATIVE_SETS = {
    # One entangling gate locally equivalent to CNOT, plus the one-qubit gates.
    "superconducting-cz": ({"Rz", "SX", "X"}, "CZ", ()),
    "superconducting-ecr": ({"Rz", "SX", "X"}, "ECR", ()),
    "superconducting-cx": ({"Rz", "SX", "X"}, "CNOT", ()),
    # RXX(t) = exp(-i t XX / 2); the Molmer-Sorensen angle pi/2 is maximally entangling.
    "trapped-ion-rxx": ({"Rz", "Rx", "Ry"}, "RXX", (math.pi / 2,)),
}


@lru_cache(maxsize=None)
def _native_cnot(gate: str, params: tuple) -> CircuitIR:
    out = _match(kak_decompose(CircuitIR(2).cx(0, 1).unitary_matrix()), CircuitIR(2).append(gate, [0, 1], params))
    if out is None:
        raise ValidationError(f"{gate} is not locally equivalent to CNOT")
    return out


def native_set(basis) -> tuple[set, str, tuple] | None:
    """The rewriting rule for a device's own gate names, or None if the names allow none of the known rules."""
    names = set(basis)
    single = next((s for s in ({"U3"}, {"Rz", "SX"}, {"Rz", "Ry"}) if s <= names), None)
    two = next(((g, p) for g, p in (("CNOT", ()), ("CZ", ()), ("ECR", ()), ("RXX", (math.pi / 2,))) if g in names), None)
    return None if single is None or two is None else (single, *two)


def translate_basis(c: CircuitIR, native, *, directed_edges=None) -> tuple[CircuitIR, dict]:
    """Rewrite into one of ``NATIVE_SETS``, or into a set found by ``native_set``.

    ``directed_edges`` lists the allowed (first, second) wire pairs; a reversed pair is rewritten with local
    gates and a missing pair is refused, because this function does not route.
    """
    if isinstance(native, tuple):
        native, (single, two, params) = "custom", native
    elif native in NATIVE_SETS:
        single, two, params = NATIVE_SETS[native]
    else:
        raise ValidationError(f"unknown native set {native!r}; choose from {sorted(NATIVE_SETS)}")
    edges = None if directed_edges is None else {tuple(e) for e in directed_edges}
    lowered = lower_to_cnot(c)
    middle = CircuitIR(c.n_qubits, c.n_clbits, global_phase=lowered.global_phase)
    for ins in lowered:
        if ins.name != "CNOT":
            middle.append(ins.name, ins.qubits, ins.params, clbits=ins.clbits, condition=ins.condition)
            continue
        a, b = ins.qubits
        if edges is None or (a, b) in edges:
            _extend(middle, _native_cnot(two, params), (a, b), ins.condition)
        elif (b, a) in edges:
            flipped = CircuitIR(2).h(0).h(1)
            _extend(flipped, _native_cnot(two, params), (1, 0))
            flipped.h(0).h(1)
            _extend(middle, flipped, (a, b), ins.condition)
        else:
            raise ValidationError(f"wires {a} and {b} are not connected; route the circuit first")
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, global_phase=middle.global_phase)
    run: dict[tuple, np.ndarray] = {}

    def flush(q):
        for key in [k for k in run if k[0] == q]:
            u, cond = run.pop(key), key[1]
            theta, phi, lam, phase = zyz_angles(u)
            emit = CircuitIR(1)
            if "U3" in single:
                if abs(math.sin(theta / 2)) > 1e-12 or abs(math.sin((phi + lam) / 2)) > 1e-12:
                    emit.append("U3", (0,), (theta, phi, lam))
            elif "SX" in single:
                if abs(math.sin(theta / 2)) < 1e-10:
                    emit.rz(phi + lam, 0)
                else:
                    emit.rz(lam, 0).sx(0).rz(theta + math.pi, 0).sx(0).rz(phi + math.pi, 0)
            else:
                emit.rz(lam, 0).ry(theta, 0).rz(phi, 0)
            fixed = CircuitIR(1)
            for i in emit:
                if i.name != "Rz" and not (i.name == "Ry" and abs(math.remainder(i.params[0], 4 * math.pi)) < 1e-12) \
                        or i.name == "Rz" and abs(math.remainder(i.params[0], 4 * math.pi)) > 1e-12:
                    fixed.append(i.name, i.qubits, i.params)
            fixed.global_phase = float(np.angle(np.trace(fixed.unitary_matrix().conj().T @ u)))
            _extend(out, fixed, (q,), cond)
    for ins in middle:
        if ins.is_gate and len(ins.qubits) == 1:
            q = ins.qubits[0]
            if any(k[0] == q and k[1] != ins.condition for k in run):
                flush(q)
            run[q, ins.condition] = instruction_matrix(ins) @ run.get((q, ins.condition), _I)
            continue
        for q in ins.qubits:
            flush(q)
        if ins.clbits:  # a new classical value must not reach gates that were queued earlier
            for q in {k[0] for k in run if k[1] is not None and k[1][0] in ins.clbits}:
                flush(q)
        out.append(ins.name, ins.qubits, ins.params, clbits=ins.clbits, condition=ins.condition)
    for q in range(c.n_qubits):
        flush(q)
    allowed = single | {two, "measure", "reset", "barrier"}
    if {i.name for i in out} - allowed:
        raise ValidationError("translation left gates outside the native set")
    return out, {"native_set": native, "two_qubit_gates": out.count_ops().get(two, 0), "gates": len(out),
                 "depth": out.depth(), "note": "Synthetic target definition; not a statement about any real device."}


__all__ = ["phase_distance", "instruction_matrix", "zyz_angles", "KAK", "kak_decompose", "two_qubit_circuit",
           "synthesize_unitary", "prepare_state", "synthesize_isometry", "CliffordTableau", "clifford_equivalent",
           "synthesize_clifford", "approximate_one_qubit", "lower_to_cnot", "lower_clifford_t", "t_depth", "NATIVE_SETS", "native_set",
           "translate_basis"]
