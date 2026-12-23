"""Block encodings, signal processing, amplitude estimation and walks, built as circuits.

Every result carries its query count, gate counts and the error against a classical reference. Reference values
come from dense linear algebra on small systems; nothing here claims a quantum speed-up.

References: symmetric phase factors by Newton's method (arXiv:2307.12468); generalised signal processing
(arXiv:2308.01501); iterative amplitude estimation (arXiv:1912.05559); eigenvalue filtering (arXiv:1910.14596).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import chebyshev as cheb

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.matrices import pauli_string_matrix
from .quantum.observables import PauliSum
from .quantum.simulator import StatevectorSimulator
from .synthesis_a22 import _multiplexed, lower_to_cnot, prepare_state, synthesize_unitary


def run_state(circuit: CircuitIR, state=None) -> np.ndarray:
    return StatevectorSimulator().statevector(circuit, state)


def gate_cost(c: CircuitIR) -> dict:
    """Gate count as written, and CNOT count after exact lowering to CNOT and U3."""
    return {"gates": len(c), "depth": c.depth(), "cnots": lower_to_cnot(c).count_ops().get("CNOT", 0), "qubits": c.n_qubits}


def controlled(c: CircuitIR, control: int, width: int | None = None) -> CircuitIR:
    """The circuit controlled on one more wire; the global phase becomes a phase on that wire."""
    low = lower_to_cnot(c)
    out = CircuitIR(width or max(c.n_qubits, control + 1))
    if control < c.n_qubits:
        raise ValidationError("the control wire must lie outside the circuit")
    if low.global_phase:
        out.append("Phase", [control], [low.global_phase])
    for ins in low:
        if ins.name == "CNOT":
            out.ccx(control, *ins.qubits)
        elif ins.name == "U3":
            out.append("CU", [control, *ins.qubits], ins.params)
        elif ins.name in {"Rx", "Ry", "Rz"}:
            out.append("C" + ins.name, [control, *ins.qubits], ins.params)
        elif ins.name != "barrier":
            raise ValidationError(f"cannot control {ins.name}")
    return out


def _add(out: CircuitIR, sub: CircuitIR, qubits=None) -> None:
    qubits = range(sub.n_qubits) if qubits is None else qubits
    for i in sub:
        out.append(i.name, [qubits[q] for q in i.qubits], i.params, matrix=i.matrix)
    out.global_phase += sub.global_phase


def _mcz(c: CircuitIR, wires) -> None:
    wires = list(wires)
    c.append("Z" if len(wires) == 1 else "CZ" if len(wires) == 2 else "MCZ", wires)


# ------------------------------------------------------------------ block encodings
@dataclass
class BlockEncoding:
    """U with <0^m| U |0^m> = A / alpha; the m ancillas are the highest wires."""
    n: int
    m: int
    alpha: float
    circuit: CircuitIR
    hermitian: bool = False  # True when U is its own inverse, which qubitization needs
    parts: tuple | None = None  # (PREP circuit, Pauli terms) for a linear combination of Paulis

    def matrix(self) -> np.ndarray:
        """The encoded matrix read back from the circuit, already multiplied by alpha."""
        return self.alpha * top_block(self.circuit, self.n)

    def cost(self) -> dict:
        return {"alpha": self.alpha, "ancillas": self.m, **gate_cost(self.circuit)}


def top_block(c: CircuitIR, n: int) -> np.ndarray:
    """<0| C |0> on the wires above ``n``, column by column."""
    size = 1 << n
    if c.n_qubits > 16 or n > 8:
        raise ResourceLimitExceeded("block read-out is limited to 8 system wires in 16")
    out = np.zeros((size, size), complex)
    for j in range(size):
        start = np.zeros(1 << c.n_qubits, complex)
        start[j] = 1
        out[:, j] = run_state(c, start)[:size]
    return out


def _select(terms, n: int, m: int, control: int | None = None, width: int | None = None) -> CircuitIR:
    """sum_k |k><k| (x) sign_k P_k, optionally controlled."""
    c = CircuitIR(width or n + m)
    extra = [] if control is None else [control]
    ancillas = list(range(n, n + m))
    for k, (label, coefficient) in enumerate(terms):
        zeros = [ancillas[b] for b in range(m) if not k >> b & 1]
        support = [(q, p) for q, p in enumerate(reversed(label)) if p != "I"]
        if not support and coefficient > 0:
            continue
        for a in zeros:
            c.x(a)
        if coefficient < 0:
            _mcz(c, extra + ancillas)
        if support:
            wires = [q for q, _ in support]
            for q, p in support:
                if p == "X":
                    c.h(q)
                elif p == "Y":
                    c.sdg(q).h(q)
            for q in wires[:-1]:
                c.cx(q, wires[-1])
            _mcz(c, extra + ancillas + [wires[-1]])
            for q in reversed(wires[:-1]):
                c.cx(q, wires[-1])
            for q, p in support:
                if p == "X":
                    c.h(q)
                elif p == "Y":
                    c.h(q).s(q)
        for a in zeros:
            c.x(a)
    return c


def pauli_block(h: PauliSum) -> BlockEncoding:
    """PREP-dagger SELECT PREP encoding with alpha = sum |c_k|; self-inverse."""
    terms = sorted(h.terms.items())
    if not terms or h.n_qubits > 8 or len(terms) > 256:
        raise ResourceLimitExceeded("Pauli block encoding supports 1..256 terms on at most 8 qubits")
    m = max(1, (len(terms) - 1).bit_length())
    alpha = sum(abs(v) for _, v in terms)
    amplitude = np.zeros(1 << m)
    amplitude[:len(terms)] = np.sqrt(np.abs([v for _, v in terms]) / alpha)
    prep = prepare_state(amplitude)[0]
    c = CircuitIR(h.n_qubits + m)
    wires = range(h.n_qubits, h.n_qubits + m)
    _add(c, prep, wires)
    _add(c, _select(terms, h.n_qubits, m))
    _add(c, prep.inverse(), wires)
    return BlockEncoding(h.n_qubits, m, alpha, c, True, (prep, terms))


def dense_block(a, *, alpha: float | None = None) -> BlockEncoding:
    """One-ancilla unitary dilation of any square matrix on at most five qubits, synthesised to gates."""
    from scipy.linalg import sqrtm
    a = np.asarray(a, complex)
    n = int(a.shape[0]).bit_length() - 1 if a.ndim == 2 else 0
    if a.shape != (1 << n, 1 << n) or not 1 <= n <= 5 or not np.isfinite(a).all():
        raise ResourceLimitExceeded("dense block encoding supports square matrices on 1..5 qubits")
    norm = float(np.linalg.norm(a, 2))
    alpha = norm if alpha is None else float(alpha)
    if alpha <= 0 or norm > alpha * (1 + 1e-12):
        raise ValidationError("alpha must be positive and at least the spectral norm")
    b = a / alpha
    u, s, vh = np.linalg.svd(b)
    s = np.minimum(s, 1.0)
    rest = np.sqrt(1 - s ** 2)
    b, left, right = (u * s) @ vh, (u * rest) @ u.conj().T, (vh.conj().T * rest) @ vh
    dilation = np.block([[b, left], [right, -b.conj().T]])
    return BlockEncoding(n, 1, alpha, synthesize_unitary(dilation)[0], bool(np.allclose(b, b.conj().T)))


# ------------------------------------------------------------------ signal processing
def chebyshev_coefficients(function, degree: int, *, parity: int | None = None) -> np.ndarray:
    """Chebyshev interpolation on [-1, 1]; ``parity`` 0 or 1 drops the other parity after checking it is negligible."""
    if not 1 <= degree <= 400:
        raise ResourceLimitExceeded("polynomial degree must be 1..400")
    c = cheb.chebinterpolate(function, degree)
    if parity is not None:
        if np.abs(c[1 - parity::2]).max(initial=0) > 1e-8 * max(1, np.abs(c).max()):
            raise ValidationError(f"the function does not have parity {parity}")
        c[1 - parity::2] = 0
        if (degree - parity) % 2:
            c = c[:-1]
    return c


def _sequence(x, phases, slopes=False):
    """<0| exp(i p0 Z) prod_j W(x) exp(i pj Z) |0> for every x, and optionally its derivatives in the phases."""
    x = np.atleast_1d(np.asarray(x, float))
    w = np.empty((len(x), 2, 2), complex)
    w[:, 0, 0] = w[:, 1, 1] = x
    w[:, 0, 1] = w[:, 1, 0] = 1j * np.sqrt(np.maximum(0, 1 - x ** 2))
    left = np.zeros((len(phases), len(x), 2), complex)  # row vector <0| up to and including phase j
    row = np.zeros((len(x), 2), complex)
    row[:, 0] = 1
    for j, p in enumerate(phases):
        if j:
            row = np.einsum("xi,xij->xj", row, w)
        row = row * np.exp(1j * p * np.array([1, -1]))
        left[j] = row
    if not slopes:
        return row[:, 0]
    col = np.zeros((len(x), 2), complex)
    col[:, 0] = 1
    grad = np.zeros((len(phases), len(x)), complex)
    for j in range(len(phases) - 1, -1, -1):
        grad[j] = np.einsum("xi,i,xi->x", left[j], 1j * np.array([1, -1]), col)
        if j:
            col = np.einsum("xij,j,xj->xi", w, np.exp(1j * phases[j] * np.array([1, -1])), col)
    return row[:, 0], grad


def qsp_phases(coefficients, *, tolerance: float = 1e-11, max_iterations: int = 60) -> dict:
    """Symmetric phases whose response satisfies Im <0|U(x)|0> = f(x), for a real Chebyshev series of definite parity.

    |f| must stay below 1 on [-1, 1]; otherwise no phase sequence exists and the request is refused.
    """
    c = np.trim_zeros(np.asarray(coefficients, float), "b")
    d = len(c) - 1
    if d < 1 or d > 400 or not np.isfinite(c).all():
        raise ValidationError("a non-constant series of degree at most 400 is required")
    parity = d % 2
    if np.abs(c[1 - parity::2]).max(initial=0) > 1e-14:
        raise ValidationError("the polynomial must be purely even or purely odd")
    peak = float(np.abs(cheb.chebval(np.cos(np.linspace(0, math.pi, 20 * d + 201)), c)).max())
    if peak >= 1:
        raise ValidationError(f"infeasible polynomial: its magnitude reaches {peak:.6g}; scale it below 1")
    orders = np.arange(parity, d + 1, 2)
    index = [(abs(d - 2 * j) - parity) // 2 for j in range(d + 1)]
    nodes = np.cos((2 * np.arange(len(orders)) + 1) * math.pi / (4 * len(orders)))
    target = cheb.chebval(nodes, c)
    psi = c[orders] / np.where(orders == 0, 1, 2)
    for iteration in range(1, max_iterations + 1):
        value, grad = _sequence(nodes, psi[index], slopes=True)
        miss = value.imag - target
        if np.abs(miss).max() < tolerance:
            break
        jacobian = np.zeros((len(nodes), len(orders)))
        for j, k in enumerate(index):
            jacobian[:, k] += grad[j].imag
        psi = psi - np.linalg.solve(jacobian, miss)
    else:
        raise ValidationError("phase finding did not converge; lower the polynomial's magnitude or degree")
    grid = np.linspace(-1, 1, 4 * d + 101)
    residual = float(np.abs(_sequence(grid, psi[index]).imag - cheb.chebval(grid, c)).max())
    return {"phases": psi[index], "degree": d, "parity": parity, "peak": peak, "iterations": iteration, "residual": residual,
            "signal_queries": d}


def qsvt_circuit(block: BlockEncoding, phases) -> CircuitIR:
    """Circuit whose top block is Im P applied to the singular values of the encoded matrix.

    Wires: system, encoding ancillas, one signal wire, and one flag wire when there are several ancillas.
    """
    phases = [float(p) for p in phases]
    d = len(phases) - 1
    if d < 1:
        raise ValidationError("at least one query is required")
    n, m = block.n, block.m
    signal, flag = n + m, n + m + 1
    c = CircuitIR(n + m + (1 if m == 1 else 2))
    ancillas = list(range(n, n + m))
    inverse = block.circuit.inverse()

    def phase(j):
        # The encoding acts as a reflection on each singular pair; these offsets turn it into the rotation W(x).
        offset = 3 * math.pi / 4 if j == 0 else -math.pi / 4 if j == d else math.pi / 2
        if m == 1:
            c.rzz(-2 * phases[j], signal, n).rz(-2 * offset, n)
            return
        for a in ancillas:
            c.x(a)
        c.append("Toffoli" if m == 2 else "MCX", ancillas + [flag])
        c.rzz(2 * phases[j], signal, flag).rz(2 * offset, flag)
        c.append("Toffoli" if m == 2 else "MCX", ancillas + [flag])
        for a in ancillas:
            c.x(a)
    c.h(signal)
    phase(d)
    for step, j in enumerate(range(d - 1, -1, -1)):
        _add(c, block.circuit if step % 2 == 0 else inverse)
        phase(j)
    c.z(signal).h(signal)
    c.global_phase += -math.pi / 2 * d - math.pi / 2
    return c


def singular_value_reference(a, coefficients) -> np.ndarray:
    """U f(S) V-dagger for odd f and V f(S) V-dagger for even f, from a classical SVD."""
    u, s, vh = np.linalg.svd(np.asarray(a, complex))
    f = cheb.chebval(s, coefficients)
    return ((u if (len(coefficients) - 1) % 2 else vh.conj().T) * f) @ vh


def transform_singular_values(block: BlockEncoding, coefficients) -> dict:
    """Quantum singular value transformation by a real polynomial of definite parity (applied to A / alpha)."""
    found = qsp_phases(coefficients)
    c = qsvt_circuit(block, found["phases"])
    got = top_block(c, block.n)
    want = singular_value_reference(block.matrix() / block.alpha, np.trim_zeros(np.asarray(coefficients, float), "b"))
    return {"block": got, "reference": want, "error": float(np.linalg.norm(got - want, 2)), "circuit": c, "phases": found,
            "queries": found["degree"], "alpha": block.alpha, "ancillas": c.n_qubits - block.n, "cost": gate_cost(c)}


def solve_linear_qsvt(a, b, *, condition: float, precision: float = 0.05) -> dict:
    """Solve A x = b with an odd polynomial close to 1/x on [1/condition, 1]; intended for small teaching systems."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    if condition < 1 or condition > 12 or not 1e-3 <= precision < 0.5 or b.shape != (len(a),) or np.linalg.norm(b) == 0:
        raise ResourceLimitExceeded("supported: condition number 1..12, precision 0.001..0.5, one right-hand side")
    block = dense_block(a.conj().T)
    s = np.linalg.svd(a / block.alpha, compute_uv=False)
    if s[-1] < 1 / condition * (1 - 1e-9):
        raise ValidationError(f"the matrix has condition number {s[0] / s[-1]:.4g}, above the stated {condition:g}")
    power = max(1, math.ceil(condition ** 2 * math.log(condition / precision)))
    degree = 2 * math.ceil(math.sqrt(power * math.log(4 * power / precision)) / 2) * 2 + 1

    def inverse(x):
        x = np.asarray(x, float)
        safe = np.where(np.abs(x) < 1e-9, 1, x)
        return np.where(np.abs(x) < 1e-9, 0, -np.expm1(power * np.log1p(-np.minimum(safe ** 2, 1 - 1e-16))) / safe)
    c = chebyshev_coefficients(inverse, degree, parity=1)
    scale = 0.9 / float(np.abs(cheb.chebval(np.linspace(-1, 1, 20 * degree), c)).max())
    out = transform_singular_values(block, scale * c)
    y = out["block"] @ (b / np.linalg.norm(b))
    x = y * np.linalg.norm(b) / (scale * block.alpha)
    exact = np.linalg.solve(a, b)
    return {"solution": x, "relative_error": float(np.linalg.norm(x - exact) / np.linalg.norm(exact)),
            "relative_residual": float(np.linalg.norm(a @ x - b) / np.linalg.norm(b)), "success_probability": float(np.linalg.norm(y) ** 2),
            "queries": out["queries"], "cost": out["cost"], "polynomial_scale": scale}


def eigenvalue_filter(h: PauliSum, energy: float, *, gap: float, degree: int, state) -> dict:
    """Project ``state`` onto the eigenspace at ``energy`` with an even Chebyshev filter of the given degree.

    ``gap`` is the distance from ``energy`` to the rest of the spectrum. A gap that is not true is reported in
    ``spectral_gap`` and shows up as a larger error.
    """
    if degree < 2 or degree % 2 or degree > 200 or gap <= 0:
        raise ValidationError("the filter needs an even degree 2..200 and a positive gap")
    terms = dict(h.terms)
    key = "I" * h.n_qubits
    terms[key] = terms.get(key, 0.0) - energy
    block = pauli_block(PauliSum(h.n_qubits, terms))
    delta = gap / block.alpha
    if delta >= 1:
        raise ValidationError("the gap exceeds the encoding norm")
    half = degree // 2

    def t(y):
        return np.where(np.abs(y) <= 1, np.cos(half * np.arccos(np.clip(y, -1, 1))),
                        np.where(y < 0, (-1) ** half, 1) * np.cosh(half * np.arccosh(np.maximum(np.abs(y), 1))))
    top = t(np.array(-1 - 2 * delta ** 2 / (1 - delta ** 2)))
    scale = 0.95
    c = chebyshev_coefficients(lambda x: scale * t(-1 + 2 * (np.asarray(x) ** 2 - delta ** 2) / (1 - delta ** 2)) / top, degree, parity=0)
    out = transform_singular_values(block, c)
    values, vectors = np.linalg.eigh(h.to_matrix())
    near = np.abs(values - energy) < gap / 2
    psi = np.asarray(state, complex) / np.linalg.norm(state)
    if not near.any():
        raise ValidationError("no eigenvalue lies within half a gap of the requested energy")
    ideal = vectors[:, near] @ (vectors[:, near].conj().T @ psi)
    got = out["block"] @ psi
    p = float(np.linalg.norm(got) ** 2)
    return {"state": got / math.sqrt(p), "success_probability": p,
            "infidelity": float(1 - abs(np.vdot(ideal, got)) ** 2 / (p * np.linalg.norm(ideal) ** 2)),
            "input_overlap": float(np.linalg.norm(ideal) ** 2), "suppression": float(1 / abs(top)),
            "spectral_gap": float(np.abs(values[~near] - energy).min(initial=math.inf)), "queries": out["queries"], "cost": out["cost"]}


# ------------------------------------------------------------------ qubitization and generalised signal processing
def qubitization_walk(block: BlockEncoding, *, control: int | None = None, width: int | None = None) -> CircuitIR:
    """W = (2|0><0| - 1) U; its eigenphases are +-arccos(E / alpha) for every eigenvalue E of the encoded matrix."""
    if not block.hermitian or block.parts is None:
        raise ValidationError("the walk needs the self-inverse encoding made by pauli_block")
    prep, terms = block.parts
    n, m = block.n, block.m
    c = CircuitIR(width or n + m + (control is not None))
    ancillas = list(range(n, n + m))
    _add(c, prep, ancillas)
    _add(c, _select(terms, n, m, control, c.n_qubits))
    _add(c, prep.inverse(), ancillas)
    for a in ancillas:
        c.x(a)
    _mcz(c, ([] if control is None else [control]) + ancillas)
    for a in ancillas:
        c.x(a)
    if control is None:
        c.global_phase += math.pi
    else:
        c.z(control)
    return c


def qubitized_energy(h: PauliSum, bits: int, state) -> dict:
    """Phase estimation on the qubitization walk; returns the full read-out distribution over energies."""
    block = pauli_block(h)
    width = block.n + block.m + bits
    if not 2 <= bits <= 9 or width > 16:
        raise ResourceLimitExceeded("walk phase estimation is limited to 9 bits and 16 wires")
    c = CircuitIR(width)
    psi = np.asarray(state, complex) / np.linalg.norm(state)
    _add(c, prepare_state(psi)[0], range(block.n))
    read = list(range(block.n + block.m, width))
    for q in read:
        c.h(q)
    for k, q in enumerate(read):
        w = qubitization_walk(block, control=q, width=width)
        for _ in range(1 << k):
            _add(c, w)
    for a, b in ((read[i], read[bits - 1 - i]) for i in range(bits // 2)):
        c.swap(a, b)
    for j in range(bits):  # inverse Fourier transform
        for k in range(j):
            c.cp(-math.pi / (1 << (j - k)), read[k], read[j])
        c.h(read[j])
    p = (np.abs(run_state(c)) ** 2).reshape(1 << bits, -1).sum(axis=1)
    energies = block.alpha * np.cos(2 * math.pi * np.arange(1 << bits) / (1 << bits))
    grouped: dict[float, float] = {}
    for e, x in zip(np.round(energies, 12), p):
        grouped[float(e)] = grouped.get(float(e), 0.0) + float(x)
    best = max(grouped, key=grouped.get)
    return {"energy": best, "distribution": grouped, "resolution": float(block.alpha * 2 * math.pi / (1 << bits)),
            "walk_queries": (1 << bits) - 1, "alpha": block.alpha, "ancillas": block.m + bits,
            "gates": len(c), "cnots": gate_cost(c)["cnots"], "depth": c.depth()}


def _complementary(p: np.ndarray) -> np.ndarray:
    """Coefficients of Q with |P|^2 + |Q|^2 = 1 on the unit circle, by spectral factorisation."""
    size = 1 << max(12, int(len(p)).bit_length() + 4)
    for _ in range(8):
        gap = 1 - np.abs(np.fft.fft(p, size)) ** 2
        if gap.min() <= 0:
            raise ValidationError("the polynomial must stay below 1 in magnitude on the unit circle")
        g = np.fft.ifft(np.log(gap) / 2)
        g[1:size // 2] *= 2
        g[size // 2:] = 0
        q = np.fft.ifft(np.exp(np.fft.fft(g)))[:len(p)]
        if np.abs(np.abs(np.fft.fft(p, size)) ** 2 + np.abs(np.fft.fft(q, size)) ** 2 - 1).max() < 1e-11:
            return q
        size *= 2
    raise ValidationError("spectral factorisation did not reach its tolerance")


def generalized_phases(polynomial) -> dict:
    """Angles for P(U) = sum_k p_k U^k with complex p and |P| < 1 on the unit circle (no parity restriction)."""
    p = np.asarray(polynomial, complex)
    if p.ndim != 1 or not 2 <= len(p) <= 2000:
        raise ValidationError("polynomial must have degree 1..1999")
    s = np.array([p, _complementary(p)])
    d = len(p) - 1
    theta, phi, lam = np.zeros(d + 1), np.zeros(d + 1), 0.0
    for k in range(d, -1, -1):
        a, b = s[:, -1]
        if k and np.linalg.norm(s[:, 0]) > np.linalg.norm(s[:, -1]):
            # |P|^2 + |Q|^2 = 1 makes the first and last columns orthogonal; use the larger, well-conditioned one.
            a, b = np.conj(s[1, 0]), -np.conj(s[0, 0])
        theta[k] = math.atan2(abs(b), abs(a))
        phi[k] = float(np.angle(a * np.conj(b))) if abs(a) > 1e-300 and abs(b) > 1e-300 else 0.0
        if k == 0:
            lam = float(np.angle(b))
            break
        s = _rotation(theta[k], phi[k], 0).conj().T @ s
        s = np.array([s[0, 1:], s[1, :-1]])
    return {"theta": theta, "phi": phi, "lambda": lam, "degree": d}


def _rotation(theta, phi, lam) -> np.ndarray:
    return np.array([[np.exp(1j * (lam + phi)) * math.cos(theta), np.exp(1j * phi) * math.sin(theta)],
                     [np.exp(1j * lam) * math.sin(theta), -math.cos(theta)]])


def transform_eigenvalues(h: PauliSum, function, degree: int, *, scale: float = 0.999) -> dict:
    """f(H / alpha) for a complex function of no particular parity, by generalised signal processing on the walk.

    ``scale`` keeps the polynomial strictly inside the unit disc; the returned block is divided by it.
    """
    if not 0 < scale < 1 or not 1 <= degree <= 200:
        raise ValidationError("scale must be in (0, 1) and degree in 1..200")
    block = pauli_block(h)
    grid = np.cos(np.linspace(0, math.pi, 8 * degree + 65))
    values = np.asarray(function(grid), complex)
    c = chebyshev_coefficients(lambda x: np.real(function(x)), degree) + 1j * chebyshev_coefficients(lambda x: np.imag(function(x)), degree)
    truncation = float(np.abs(cheb.chebval(grid, c) - values).max())
    scale = min(scale, scale / float(np.abs(cheb.chebval(grid, c)).max()))  # truncation can overshoot the unit disc
    laurent = np.concatenate([c[:0:-1] / 2, [c[0]], c[1:] / 2]) * scale
    angles = generalized_phases(laurent)
    signal = block.n + block.m
    out = CircuitIR(signal + 1)
    step = qubitization_walk(block, control=signal)
    out.append("unitary", [signal], matrix=_rotation(angles["theta"][0], angles["phi"][0], angles["lambda"]))
    for t, f in zip(angles["theta"][1:], angles["phi"][1:]):
        out.x(signal)
        _add(out, step)
        out.x(signal)
        out.append("unitary", [signal], matrix=_rotation(t, f, 0))
    back = qubitization_walk(block).inverse()  # W^-degree recentres the series
    for _ in range(degree):
        _add(out, back)
    got = top_block(out, block.n) / scale
    values, vectors = np.linalg.eigh(h.to_matrix())
    want = (vectors * np.asarray(function(values / block.alpha), complex)) @ vectors.conj().T
    return {"block": got, "reference": want, "error": float(np.linalg.norm(got - want, 2)), "truncation_error": truncation,
            "walk_queries": 3 * degree, "alpha": block.alpha, "ancillas": block.m + 1, "subnormalization": scale,
            "circuit": out, "cost": gate_cost(out)}


def simulate_hamiltonian(h: PauliSum, time: float, degree: int) -> dict:
    """exp(-i H t) from generalised signal processing; ``degree`` must exceed alpha |t| for a small error."""
    alpha = sum(abs(v) for v in h.terms.values())
    return transform_eigenvalues(h, lambda x: np.exp(-1j * alpha * time * np.asarray(x)), degree)


# ------------------------------------------------------------------ amplitude estimation
class AmplitudeProblem:
    """``circuit`` prepares sqrt(1-a)|bad>|0> + sqrt(a)|good>|1> with the flag on the highest wire."""

    def __init__(self, circuit: CircuitIR):
        if circuit.n_qubits > 14:
            raise ResourceLimitExceeded("amplitude problems are limited to 14 wires")
        self.circuit = circuit
        self._states = [run_state(circuit)]
        self._grover = None

    def grover(self) -> CircuitIR:
        c = CircuitIR(self.circuit.n_qubits)
        wires = range(c.n_qubits)
        c.z(c.n_qubits - 1)
        _add(c, self.circuit.inverse())
        for q in wires:
            c.x(q)
        _mcz(c, wires)
        for q in wires:
            c.x(q)
        _add(c, self.circuit)
        return c

    def probability(self, k: int) -> float:
        """Exact chance of reading the flag as 1 after k Grover steps, from the simulated circuit."""
        if not 0 <= k <= 5000:
            raise ResourceLimitExceeded("at most 5000 Grover steps are simulated")
        self._grover = self._grover or self.grover()
        while len(self._states) <= k:
            self._states.append(run_state(self._grover, self._states[-1]))
        v = self._states[k]
        return float(min(1.0, np.linalg.norm(v[len(v) // 2:]) ** 2))

    def cost(self) -> dict:
        return {"state_preparation": gate_cost(self.circuit), "grover_step": gate_cost(self.grover())}


def expectation_problem(probabilities, payoff) -> AmplitudeProblem:
    """Flag amplitude sum_i p_i g_i for a distribution p and a payoff g in [0, 1]."""
    p, g = np.asarray(probabilities, float), np.asarray(payoff, float)
    n = len(p).bit_length() - 1
    if p.ndim != 1 or p.shape != g.shape or len(p) != 1 << n or not 1 <= n <= 10 or (p < 0).any() or abs(p.sum() - 1) > 1e-9 \
            or (g < 0).any() or (g > 1).any():
        raise ValidationError("need a normalised distribution on 2^n points and a payoff in [0, 1]")
    c = CircuitIR(n + 1)
    _add(c, prepare_state(np.sqrt(p))[0], range(n))
    _multiplexed(c, "Ry", 2 * np.arcsin(np.sqrt(g)), list(range(n)), n)
    return AmplitudeProblem(c)


def counting_problem(n: int, marked) -> AmplitudeProblem:
    marked = sorted({int(x) for x in marked})
    if not 1 <= n <= 10 or any(not 0 <= x < 1 << n for x in marked):
        raise ValidationError("marked items must be n-bit integers with n in 1..10")
    c = CircuitIR(n + 1)
    for q in range(n):
        c.h(q)
    for x in marked:
        zeros = [q for q in range(n) if not x >> q & 1]
        for q in zeros:
            c.x(q)
        c.append("CNOT" if n == 1 else "Toffoli" if n == 2 else "MCX", range(n + 1))
        for q in zeros:
            c.x(q)
    return AmplitudeProblem(c)


def _binomial_interval(hits, shots, alpha):
    from scipy.stats import beta
    return (float(beta.ppf(alpha / 2, hits, shots - hits + 1)) if hits else 0.0,
            float(beta.ppf(1 - alpha / 2, hits + 1, shots - hits)) if hits < shots else 1.0)


def iterative_amplitude(problem: AmplitudeProblem, *, epsilon: float = 0.01, alpha: float = 0.05, shots: int = 100, seed: int = 0) -> dict:
    """Iterative amplitude estimation with Clopper-Pearson intervals; no Fourier transform or extra wires.

    ``oracle_queries`` counts Grover steps over all shots and ``preparations`` counts uses of A or its inverse.

    With a chance of at most ``alpha`` some interval misses the angle. If two intervals then exclude each other, the estimation starts
    again and ``restarts`` counts it. The confidence still holds, because this happens only after a miss.
    """
    if not 5e-4 <= epsilon <= 0.5 or not 0 < alpha < 1 or not 1 <= shots <= 100000:
        raise ValidationError("epsilon must be 0.0005..0.5, alpha in (0, 1), shots 1..100000")
    rng = np.random.default_rng(seed)
    low, high, k, up = 0.0, 0.25, 0, True  # the angle divided by 2 pi
    rounds = max(1, math.ceil(math.log2(math.pi / (8 * epsilon))))
    history, queries, preparations, restarts = [], 0, 0, 0
    pool: dict[int, list[int]] = {}
    while high - low > epsilon / math.pi:
        size = 4 * k + 2
        candidate = int(1 / (2 * (high - low)))
        candidate -= (candidate - 2) % 4
        while candidate >= 2 * size:
            a, b = low * candidate, high * candidate
            if int(2 * a) == int(2 * b):
                k, up = (candidate - 2) // 4, int(2 * a) % 2 == 0
                break
            candidate -= 4
        hits = int(rng.binomial(shots, problem.probability(k)))
        entry = pool.setdefault(k, [0, 0])
        entry[0] += hits; entry[1] += shots
        queries += k * shots
        preparations += (2 * k + 1) * shots
        a, b = _binomial_interval(entry[0], entry[1], alpha / rounds)
        t = [math.acos(1 - 2 * x) / (2 * math.pi) for x in (a, b)]
        if not up:
            t = [1 - t[1], 1 - t[0]]
        size = 4 * k + 2
        base = math.floor(size * low)
        low, high = max(low, (base + t[0]) / size), min(high, (base + t[1]) / size)
        history.append({"grover_power": k, "shots": shots, "interval": (low, high)})
        if len(history) > 2000 or restarts > 20:
            raise ValidationError("the angle intervals stayed inconsistent; rerun with a smaller alpha or more shots")
        if high < low:
            restarts += 1
            low, high, k, up, pool = 0.0, 0.25, 0, True, {}
    bounds = math.sin(2 * math.pi * low) ** 2, math.sin(2 * math.pi * high) ** 2
    return {"estimate": sum(bounds) / 2, "interval": bounds, "confidence": 1 - alpha, "oracle_queries": queries,
            "preparations": preparations, "rounds": len(history), "restarts": restarts, "history": history, "seed": seed}


def count_marked(n: int, marked, *, epsilon: float | None = None, alpha: float = 0.05, seed: int = 0) -> dict:
    """Estimate how many of 2^n items an oracle marks; ``count`` is given only if the interval holds one integer."""
    problem = counting_problem(n, marked)
    out = iterative_amplitude(problem, epsilon=epsilon or 0.45 / (1 << n), alpha=alpha, seed=seed)
    low, high = (x * (1 << n) for x in out["interval"])
    inside = [i for i in range(math.floor(low), math.ceil(high) + 1) if low - 1e-9 <= i <= high + 1e-9]
    return {**out, "count_interval": (low, high), "count": inside[0] if len(inside) == 1 else None, "cost": problem.cost()}


def likelihood_amplitude(problem: AmplitudeProblem, *, powers=(0, 1, 2, 4, 8), shots: int = 100, seed: int = 0) -> dict:
    """Maximum-likelihood amplitude estimation with the Fisher-information error bar."""
    rng = np.random.default_rng(seed)
    powers = [int(k) for k in powers]
    hits = np.array([rng.binomial(shots, problem.probability(k)) for k in powers])
    m = 2 * np.array(powers) + 1

    def negative(t):
        s = np.clip(np.sin(np.outer(np.atleast_1d(t), m)) ** 2, 1e-300, 1)
        r = np.clip(1 - s, 1e-300, 1)
        return -(hits * np.log(s) + (shots - hits) * np.log(r)).sum(axis=1)
    grid = np.linspace(0, math.pi / 2, 200 * int(m.max()) + 1)
    k = int(np.argmin(negative(grid)))
    step = grid[1]
    for _ in range(40):  # golden refinement around the global grid optimum
        local = np.clip(np.linspace(grid[k] - step, grid[k] + step, 5) if _ == 0 else np.linspace(best - step, best + step, 5), 0, math.pi / 2)
        best = float(local[np.argmin(negative(local))])
        step /= 2
    a = math.sin(best) ** 2
    information = shots * float((m ** 2).sum()) * 4  # in the angle
    error = math.sin(2 * best) / math.sqrt(information)
    return {"estimate": a, "standard_error": error, "oracle_queries": int(shots * sum(powers)), "preparations": int(shots * m.sum()),
            "powers": tuple(powers), "shots": shots, "seed": seed}


def monte_carlo_study(probabilities, payoff, *, epsilons=(0.05, 0.02, 0.01, 0.005), seeds=range(8)) -> dict:
    """Error against queries for iterative amplitude estimation and for ordinary sampling with the same query budget.

    Query counts do not include the cost of loading the distribution, so this is not an advantage claim.
    """
    problem = expectation_problem(probabilities, payoff)
    p, g = np.asarray(probabilities, float), np.asarray(payoff, float)
    exact = float(p @ g)
    rows = []
    for eps in epsilons:
        quantum, classical, used, covered = [], [], [], 0
        for s in seeds:
            r = iterative_amplitude(problem, epsilon=eps, seed=s)
            quantum.append(r["estimate"] - exact)
            used.append(r["preparations"])
            covered += r["interval"][0] - 1e-12 <= exact <= r["interval"][1] + 1e-12
            draws = np.random.default_rng([s, 1]).choice(len(p), size=r["preparations"], p=p / p.sum())
            classical.append(float(g[draws].mean()) - exact)
        rows.append({"epsilon": eps, "queries": float(np.mean(used)), "quantum_rmse": float(np.sqrt(np.mean(np.square(quantum)))),
                     "classical_rmse": float(np.sqrt(np.mean(np.square(classical)))), "coverage": covered / len(quantum)})
    slope = float(np.polyfit(np.log([r["queries"] for r in rows]), np.log([r["epsilon"] for r in rows]), 1)[0]) if len(rows) > 1 else None
    return {"exact": exact, "rows": rows, "precision_slope": slope, "cost": problem.cost(),
            "note": "Simulated circuits; queries exclude state-loading cost; not an advantage claim."}


# ------------------------------------------------------------------ walks
def pauli_decomposition(matrix, *, tolerance: float = 1e-12) -> PauliSum:
    """Real Pauli coefficients of a Hermitian matrix on at most six qubits."""
    a = np.asarray(matrix, complex)
    n = int(a.shape[0]).bit_length() - 1 if a.ndim == 2 else 0
    if a.shape != (1 << n, 1 << n) or not 1 <= n <= 6 or not np.allclose(a, a.conj().T):
        raise ValidationError("a Hermitian matrix on 1..6 qubits is required")
    blocks = {"": a}
    for _ in range(n):  # peel the highest qubit
        new = {}
        for word, m in blocks.items():
            h = len(m) // 2
            p, q, r, s = m[:h, :h], m[:h, h:], m[h:, :h], m[h:, h:]
            for w, v in (("I", (p + s) / 2), ("Z", (p - s) / 2), ("X", (q + r) / 2), ("Y", 1j * (q - r) / 2)):
                if np.abs(v).max() > tolerance:
                    new[word + w] = v
        blocks = new
    return PauliSum(n, {w: float(v[0, 0].real) for w, v in blocks.items() if abs(v[0, 0]) > tolerance})


def continuous_walk(adjacency, time: float, *, start: int = 0, steps: int = 40) -> dict:
    """exp(-i A t) on a graph as a second-order product-formula circuit, compared with the exact exponential."""
    from .quantum.advanced import trotter_evolution
    a = np.asarray(adjacency, float)
    h = pauli_decomposition(a)
    c = CircuitIR(h.n_qubits)
    for q in range(h.n_qubits):
        if start >> q & 1:
            c.x(q)
    _add(c, trotter_evolution(h, time, steps=steps, order=2))
    p = np.abs(run_state(c)) ** 2
    values, vectors = np.linalg.eigh(a)
    exact = np.abs(vectors @ (np.exp(-1j * values * time) * vectors[start])) ** 2
    return {"probabilities": p, "reference": exact, "total_variation": float(np.abs(p - exact).sum() / 2), "circuit": c,
            "hamiltonian_terms": len(h.terms), "cost": gate_cost(c)}


def coined_walk(n: int, steps: int, *, start: int = 0, coin=None, line: bool = False) -> dict:
    """Discrete walk on a cycle of 2^n sites with a coin wire and controlled increment circuits.

    With ``line`` true the walker must be unable to wrap around, so the result is the infinite-line walk.
    """
    size = 1 << n
    if not 2 <= n <= 8 or not 0 <= steps <= 500 or not 0 <= start < size:
        raise ResourceLimitExceeded("coined walks support 4..256 sites and at most 500 steps")
    if line and (start - steps < 0 or start + steps >= size):
        raise ValidationError("the walker could leave the line segment; use more sites or fewer steps")
    coin = np.array([[1, 1], [1, -1]]) / math.sqrt(2) if coin is None else np.asarray(coin, complex)
    c = CircuitIR(n + 1)
    for q in range(n):
        if start >> q & 1:
            c.x(q)

    def shift(up):  # coin = 1 moves up, coin = 0 moves down
        flips = [] if up else list(range(n))
        if not up:
            c.x(n)
        for q in flips:
            c.x(q)
        for q in range(n - 1, -1, -1):
            wires = [n] + list(range(q)) + [q]
            c.append("CNOT" if len(wires) == 2 else "Toffoli" if len(wires) == 3 else "MCX", wires)
        for q in flips:
            c.x(q)
        if not up:
            c.x(n)
    state = np.zeros((2, size), complex)
    state[0, start] = 1
    for _ in range(steps):
        c.append("unitary", [n], matrix=coin)
        shift(True); shift(False)
        state = coin @ state  # independent recurrence on arrays
        state = np.array([np.roll(state[0], -1), np.roll(state[1], 1)])
    p = (np.abs(run_state(c)) ** 2).reshape(2, size).sum(axis=0)
    exact = (np.abs(state) ** 2).sum(axis=0)
    offset = np.arange(size) - start
    return {"probabilities": p, "reference": exact, "total_variation": float(np.abs(p - exact).sum() / 2), "circuit": c,
            "standard_deviation": float(math.sqrt(p @ offset ** 2 - (p @ offset) ** 2)), "cost": gate_cost(c)}


__all__ = ["BlockEncoding", "pauli_block", "dense_block", "top_block", "gate_cost", "controlled", "chebyshev_coefficients", "qsp_phases",
           "qsvt_circuit", "singular_value_reference", "transform_singular_values", "solve_linear_qsvt", "eigenvalue_filter",
           "qubitization_walk", "qubitized_energy", "generalized_phases", "transform_eigenvalues", "simulate_hamiltonian",
           "AmplitudeProblem", "expectation_problem", "counting_problem", "iterative_amplitude", "count_marked", "likelihood_amplitude",
           "monte_carlo_study", "pauli_decomposition", "continuous_walk", "coined_walk"]
