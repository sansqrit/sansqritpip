"""Circuits of Clifford gates and a few T gates or rotations, on more qubits than a full state allows.

Two methods, both with a cost that grows with the number of non-Clifford gates and not with 2^qubits:

* ``amplitudes`` writes the state as a sum of stabilizer states. Exact with 2 terms for every two T gates (or for every other rotation),
  or approximate with a random choice of terms and a stated error.
* ``quasi_expectation`` follows a Pauli operator backwards and picks a branch at random at every rotation. Unbiased; the spread grows with
  the product of |cos| + |sin| over the rotations.

``MagicPlanner`` measures this computer and predicts which method is faster, with its error on circuits it has not seen.
References: https://arxiv.org/abs/1601.07601 (decompositions), https://arxiv.org/abs/1808.00128 (the CH form and sampled sums),
https://arxiv.org/abs/1703.00111 (quasi-probabilities).
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_HALF = math.pi / 2


def primitives(circuit: CircuitIR) -> tuple[list[tuple], complex]:
    """The circuit as H, S^k, X, CX, CZ and R = diag(1, exp(i angle)) with 0 < angle < pi/2, and the global phase that this leaves out."""
    ops: list[tuple] = []
    phase = float(getattr(circuit, "global_phase", 0.0) or 0.0)

    def turn(q, angle):
        angle = math.remainder(angle, 2 * math.pi)
        k = math.floor(angle / _HALF + 1e-12)
        rest = angle - k * _HALF
        if k % 4:
            ops.append(("S", q, k % 4))
        if rest > 1e-12:
            ops.append(("R", q, rest))
    for n, i in enumerate(circuit):
        if i.name in ("barrier", "I", "Id"):
            continue
        if not i.is_gate or i.condition is not None:
            raise FeatureNotAvailableError(f"instruction {n} ({i.name}): only gates without conditions are supported here")
        q = i.qubits
        if i.name in ("Rx", "Ry", "Rz", "Phase", "U1"):
            angle = float(i.params[0])
            if not math.isfinite(angle):
                raise ValidationError(f"instruction {n}: the angle is not a number")
            if i.name not in ("Phase", "U1"):
                phase -= angle / 2
            if i.name == "Ry":
                ops.append(("S", q[0], 3))
            if i.name in ("Rx", "Ry"):
                ops.append(("H", q[0]))
            turn(q[0], angle)
            if i.name in ("Rx", "Ry"):
                ops.append(("H", q[0]))
            if i.name == "Ry":
                ops.append(("S", q[0], 1))
        elif i.name in ("S", "Sdg", "Z"):
            ops.append(("S", q[0], {"S": 1, "Z": 2, "Sdg": 3}[i.name]))
        elif i.name in ("T", "Tdg"):
            turn(q[0], math.pi / 4 if i.name == "T" else -math.pi / 4)
        elif i.name in ("H", "X"):
            ops.append((i.name, q[0]))
        elif i.name == "Y":  # Y = i X Z
            ops += [("S", q[0], 2), ("X", q[0])]
            phase += _HALF
        elif i.name in ("SX", "SXdg"):
            ops += [("H", q[0]), ("S", q[0], 1 if i.name == "SX" else 3), ("H", q[0])]
        elif i.name == "CNOT":
            ops.append(("CX", *q))
        elif i.name == "CZ":
            ops.append(("CZ", *q))
        elif i.name == "SWAP":
            ops += [("CX", q[0], q[1]), ("CX", q[1], q[0]), ("CX", q[0], q[1])]
        else:
            raise FeatureNotAvailableError(f"instruction {n} ({i.name}) is not a Clifford gate or a rotation; decompose it first")
    return ops, complex(np.exp(1j * phase))


# ------------------------------------------------------------------ many stabilizer states at once
def _table():
    """(|y> + i^d |1-y>) / sqrt 2 behind H^v, written as w S^a H^b |c>. Found by trying all."""
    h, s = np.array([[1, 1], [1, -1]]) / math.sqrt(2), np.diag([1, 1j])
    out = np.zeros((2, 2, 4, 3), np.uint8), np.zeros((2, 2, 4), complex)
    for v in range(2):
        for y in range(2):
            for d in range(4):
                state = np.zeros(2, complex)
                state[y], state[1 - y] = 1 / math.sqrt(2), 1j**d / math.sqrt(2)
                if v:
                    state = h @ state
                for a, b, c in ((a, b, c) for b in range(2) for a in range(2) for c in range(2)):
                    w = np.vdot(np.linalg.matrix_power(s, a) @ (np.linalg.matrix_power(h, b)[:, c]), state)
                    if abs(abs(w) - 1) < 1e-9:
                        out[0][v, y, d], out[1][v, y, d] = (a, b, c), w
                        break
                else:
                    raise AssertionError
    return out


_ABC, _W = _table()


class StabilizerSum:
    """``terms`` stabilizer states of n qubits with their phases, changed by the same gates. State b is  w U_C U_H |s>  (the CH form).

    Z_p behind U_C is the product of Z^G[p]; X_p is i^g[p] times the product of X^F[p] and Z^M[p]."""

    def __init__(self, n: int, terms: int = 1):
        eye = np.eye(n, dtype=np.uint8)
        self.n, self.terms = n, terms
        self.F, self.G = np.tile(eye, (terms, 1, 1)), np.tile(eye, (terms, 1, 1))
        self.M = np.zeros((terms, n, n), np.uint8)
        self.g, self.v, self.s = np.zeros((terms, n), np.uint8), np.zeros((terms, n), np.uint8), np.zeros((terms, n), np.uint8)
        self.w = np.ones(terms, complex)

    @property
    def nbytes(self) -> int:
        return sum(x.nbytes for x in (self.F, self.G, self.M, self.g, self.v, self.s, self.w))

    def power_s(self, q: int, k: Any) -> None:
        """S^k; k may differ from term to term."""
        k = np.broadcast_to(np.asarray(k, np.uint8), self.terms)
        self.g[:, q] = (self.g[:, q] - k) & 3
        self.M[:, q] ^= (k & 1)[:, None] * self.G[:, q]

    def cz(self, a: int, b: int) -> None:
        self.M[:, a] ^= self.G[:, b]
        self.M[:, b] ^= self.G[:, a]

    def cx(self, a: int, b: int) -> None:
        self.g[:, a] = (self.g[:, a] + self.g[:, b] + 2 * ((self.M[:, a] & self.F[:, b]).sum(axis=1) & 1)) & 3
        self.G[:, b] ^= self.G[:, a]
        self.F[:, a] ^= self.F[:, b]
        self.M[:, a] ^= self.M[:, b]

    def _x(self, q):
        """X_q moved behind U_C U_H: new s and power of i."""
        f, m, v, s = self.F[:, q], self.M[:, q], self.v, self.s
        minus = ((m & s & (1 - v)) ^ (f & (s ^ m) & v)).sum(axis=1)
        return s ^ (f & (1 - v)) ^ (m & v), (self.g[:, q] + 2 * (minus & 1)) & 3

    def x(self, q: int, where: Any = None) -> None:
        """X, on all terms or on some."""
        s, k = self._x(q)
        where = np.ones(self.terms, bool) if where is None else np.asarray(where, bool)
        self.s[where] = s[where]
        self.w[where] *= 1j ** k[where].astype(int)

    def h(self, q: int) -> None:
        v, rows = self.v, np.arange(self.terms)
        t = self.s ^ (self.G[:, q] & v)
        alpha = (self.G[:, q] & (1 - v) & self.s).sum(axis=1) & 1
        u, k = self._x(q)
        d = (k + 2 * alpha) & 3
        sign, diff = 1 - 2.0 * alpha, t ^ u
        same = ~diff.any(axis=1)
        free = diff & (1 - v)
        has = free.any(axis=1)
        p = np.where(has, free.argmax(axis=1), diff.argmax(axis=1))  # the qubit on which the two parts will differ
        keep = diff.copy()
        keep[rows, p] = 0
        keep[same] = 0
        # part A: U_C gets CX(p, i) for free i and CZ(p, i) for the others; part B: CX(i, p)
        a0, a1, b1 = keep & (1 - v) & has[:, None], keep & v & has[:, None], keep & ~np.where(has[:, None], 255, 0).astype(np.uint8)
        pick = lambda m: m[rows, :, p]
        parity = lambda m, mask: (np.einsum("tij,tj->ti", m, mask, dtype=np.int64) & 1).astype(np.uint8)
        if a0.any() or a1.any():
            fp = pick(self.F)
            self.G[rows, :, p] ^= parity(self.G, a0)
            self.M[rows, :, p] ^= parity(self.M, a0)
            self.F ^= fp[:, :, None] & a0[:, None, :]
            other = parity(self.F, a1)
            self.g[:] = (self.g + 2 * (fp & other)) & 3
            self.M[rows, :, p] ^= other
            self.M ^= fp[:, :, None] & a1[:, None, :]
        if b1.any():
            gp, mp = pick(self.G), pick(self.M)
            self.F[rows, :, p] ^= parity(self.F, b1)
            self.G ^= gp[:, :, None] & b1[:, None, :]
            self.M ^= mp[:, :, None] & b1[:, None, :]
        tp = t[rows, p]
        y = np.where(tp[:, None] == 1, u, t)
        y[rows, p] = tp
        abc, w = _ABC[v[rows, p], tp, d], _W[v[rows, p], tp, d]
        a, b, c = (np.where(same, 0, abc[:, j]).astype(np.uint8) for j in range(3))
        self.w *= sign * np.where(same, (1 + 1j ** d.astype(int)) / math.sqrt(2), w)
        fp = pick(self.F)
        self.M[rows, :, p] ^= a[:, None] & fp
        self.g[:] = (self.g - a[:, None] * fp) & 3
        y[rows, p] = np.where(same, y[rows, p], c)
        self.s = np.where(same[:, None], t, y).astype(np.uint8)
        self.v[rows, p] = np.where(same, v[rows, p], b)

    def amplitude(self, bits: Sequence[int]) -> np.ndarray:
        """<bits| state> of every term."""
        u, k = np.zeros((self.terms, self.n), np.uint8), np.zeros(self.terms, np.int64)
        for p in np.flatnonzero(bits):
            u ^= self.F[:, p]
            k += self.g[:, p] + 2 * (self.M[:, p] & u).sum(axis=1, dtype=np.int64)
        k += 2 * (self.v & u & self.s).sum(axis=1, dtype=np.int64)
        fits = ((self.v | (1 ^ u ^ self.s)) == 1).all(axis=1)
        return self.w * fits * 2.0 ** (-self.v.sum(axis=1, dtype=np.int64) / 2) * np.array([1, 1j, -1, -1j])[k & 3]


# ------------------------------------------------------------------ sums of stabilizer states
def _split(angle: float) -> tuple[complex, complex]:
    """diag(1, exp(i angle)) = a + b S."""
    b = (np.exp(1j * angle) - 1) / (1j - 1)
    return 1 - b, b


def _odd(angle: float) -> bool:
    return abs(angle - math.pi / 4) < 1e-9


def rank_terms(circuit: CircuitIR) -> dict[str, float]:
    """Number of terms of the exact sum, and the size of the 1-norm that decides how many a random choice needs: error = sqrt(norm2 / terms)."""
    ops, _ = primitives(circuit)
    angles = [o[2] for o in ops if o[0] == "R"]
    t = sum(map(_odd, angles))
    return {"rotations": len(angles), "t_gates": t, "terms": 2 ** (len(angles) - t + (t + 1) // 2), "terms_one_by_one": 2 ** len(angles), "norm2": float(np.prod([sum(map(abs, _split(a))) ** 2 for a in angles]))}


@dataclass(frozen=True)
class RankResult:
    amplitudes: np.ndarray
    terms: int
    error: float  # expected distance of the whole state from the true one; 0 for the exact sum
    qubits: int  # with helper qubits
    peak_bytes: int
    seconds: float


def _bits(x: int | str, n: int) -> list[int]:
    """A number (qubit 0 is the lowest bit) or a text with qubit 0 on the right."""
    if isinstance(x, str):
        if len(x) != n or set(x) - {"0", "1"}:
            raise ValidationError(f"a bit string has {n} characters 0 or 1")
        x = int(x, 2)
    if not 0 <= x < 1 << n:
        raise ValidationError("the state number is too large")
    return [x >> q & 1 for q in range(n)]


def amplitudes(circuit: CircuitIR, states: Sequence[int | str], *, terms: int | None = None, seed: int = 0, max_terms: int = 1 << 16, batch: int = 1024) -> RankResult:
    """<state| circuit |0...0> for the given states. Exact, or with ``terms`` randomly chosen parts (then every amplitude has a random error)."""
    n = circuit.n_qubits
    if n > 200:
        raise ResourceLimitExceeded("at most 200 qubits")
    ops, phase = primitives(circuit)
    wanted = [_bits(x, n) for x in states]
    begun, turns = time.perf_counter(), [k for k, o in enumerate(ops) if o[0] == "R"]
    size = rank_terms(circuit)
    if terms is not None:
        if type(terms) is not int or terms < 1 or terms > max_terms:
            raise ValidationError(f"terms must be between 1 and {max_terms}")
        pairs, alone, count = [], turns, terms
    else:
        count = size["terms"]
        if count > max_terms:
            raise ResourceLimitExceeded(f"the exact sum has {count} terms, the limit is {max_terms}; give terms= for a random choice (squared 1-norm {size['norm2']:.3g})")
        t = [k for k in turns if _odd(ops[k][2])]
        pairs = list(zip(t[::2], t[1::2]))
        paired = {k for p in pairs for k in p}
        alone = [k for k in turns if k not in paired]
    where = {k: n + j for j, k in enumerate(k for p in pairs for k in p)}
    total, peak, rng = np.zeros(len(wanted), complex), 0, np.random.default_rng(seed)
    for begin in range(0, count, batch):
        ids = np.arange(begin, min(begin + batch, count))
        st, weight = StabilizerSum(n + len(where), len(ids)), np.full(len(ids), phase)
        choice = {}
        if terms is None:
            for j, k in enumerate(alone):
                choice[k] = ids >> (len(pairs) + j) & 1
        else:
            weight = weight / terms
            for k in alone:
                a, b = _split(ops[k][2])
                choice[k] = (rng.random(len(ids)) < abs(b) / (abs(a) + abs(b))).astype(int)
        for k in alone:
            a, b = _split(ops[k][2])
            full = 1.0 if terms is None else abs(a) + abs(b)
            weight = weight * np.where(choice[k] == 1, b if terms is None else b / abs(b) * full, a if terms is None else a / abs(a) * full)
        for j, (k, m) in enumerate(pairs):  # two T gates: (|00> + i |11>) and exp(i pi/4) (|01> + |10>) on two helper qubits
            second = ids >> j & 1
            st.h(where[k])
            st.cx(where[k], where[m])
            st.power_s(where[k], 1 - second)
            st.x(where[m], second == 1)
            weight = weight * math.sqrt(2) * np.where(second == 1, np.exp(0.25j * math.pi), 1)
        for k, o in enumerate(ops):
            if o[0] == "H":
                st.h(o[1])
            elif o[0] == "S":
                st.power_s(o[1], o[2])
            elif o[0] == "X":
                st.x(o[1])
            elif o[0] == "CX":
                st.cx(o[1], o[2])
            elif o[0] == "CZ":
                st.cz(o[1], o[2])
            elif k in where:
                st.cx(o[1], where[k])
            else:
                st.power_s(o[1], choice[k])
        peak = max(peak, st.nbytes)
        for j, bits in enumerate(wanted):
            total[j] += weight @ st.amplitude(bits + [0] * len(where))
    return RankResult(total, count, 0.0 if terms is None else math.sqrt(size["norm2"] / terms), n + len(where), peak, time.perf_counter() - begun)


# ------------------------------------------------------------------ quasi-probabilities
def quasi_expectation(circuit: CircuitIR, observable: Mapping[str, float] | str, *, samples: int = 20_000, seed: int = 0, confidence: float = 0.99) -> dict[str, float]:
    """Mean of a Pauli observable after the circuit, for any number of qubits. A word has qubit 0 on the right, as in ``PauliSum``.

    ``interval`` holds for every number of samples (Hoeffding). ``peak_bytes`` counts the arrays of this method. ``norm`` is the largest size a sample can have: the samples needed grow with its square."""
    words = {observable: 1.0} if isinstance(observable, str) else dict(observable)
    n = circuit.n_qubits
    if not words or any(len(w) != n or set(w) - set("IXYZ") or not math.isfinite(c) for w, c in words.items()):
        raise ValidationError(f"the observable needs words of {n} letters I, X, Y, Z")
    if type(samples) is not int or not 2 <= samples <= 10_000_000 or not 0 < confidence < 1:
        raise ValidationError("2 to 10,000,000 samples and a confidence between 0 and 1")
    ops, _ = primitives(circuit)
    begun, rng = time.perf_counter(), np.random.default_rng(seed)
    names, c = list(words), np.array(list(words.values()), float)
    size = np.abs(c).sum()
    if not size > 0:
        raise ValidationError("the observable is zero")
    done, total, square = 0, 0.0, 0.0
    letters = np.array([[(ch in "XY", ch in "YZ") for ch in reversed(w)] for w in names], bool)
    norm = float(size * np.prod([abs(math.cos(o[2])) + abs(math.sin(o[2])) for o in ops if o[0] == "R"]))
    while done < samples:
        m = min(50_000, samples - done)
        k = rng.choice(len(names), m, p=np.abs(c) / size)
        x, z = letters[k, :, 0].T.copy(), letters[k, :, 1].T.copy()
        minus, weight = c[k] < 0, np.full(m, size)
        for o in reversed(ops):
            q = o[1]
            if o[0] == "H":
                minus ^= x[q] & z[q]
                x[q], z[q] = z[q].copy(), x[q].copy()
            elif o[0] == "S":
                for _ in range(o[2]):
                    minus ^= x[q] & ~z[q]
                    z[q] ^= x[q]
            elif o[0] == "X":
                minus ^= z[q]
            elif o[0] == "CX":
                t = o[2]
                minus ^= x[q] & z[t] & ~(x[t] ^ z[q])
                x[t] ^= x[q]
                z[q] ^= z[t]
            elif o[0] == "CZ":
                t = o[2]
                minus ^= x[q] & x[t] & (z[q] ^ z[t])
                z[q] ^= x[t]
                z[t] ^= x[q]
            else:  # X -> cos X - sin Y, Y -> cos Y + sin X; Z stays
                co, si = math.cos(o[2]), math.sin(o[2])  # both positive for angles below pi/2
                turned = x[q] & (rng.random(m) * (co + si) < si)
                weight[x[q]] *= co + si
                minus ^= turned & ~z[q]
                z[q] ^= turned
        value = np.where(x.any(axis=0), 0.0, np.where(minus, -weight, weight))
        done, total, square = done + m, total + value.sum(), square + (value**2).sum()
    mean = total / samples
    half = norm * math.sqrt(2 * math.log(2 / (1 - confidence)) / samples)
    return {"mean": mean, "standard_error": math.sqrt(max(square / samples - mean**2, 0) / (samples - 1)), "interval": (mean - half, mean + half), "norm": norm, "samples": samples, "peak_bytes": min(samples, 50_000) * (2 * n + 26), "seconds": time.perf_counter() - begun}


# ------------------------------------------------------------------ prediction
class MagicPlanner:
    """Predicts the time of ``amplitudes`` and of a full state on this computer, and names the faster way that fits in memory.

    ``fit`` measures training circuits; ``check`` compares predictions with circuits that were not used for it."""

    def __init__(self) -> None:
        self.rank: np.ndarray | None = None
        self.full: np.ndarray | None = None

    @staticmethod
    def _work(circuit: CircuitIR) -> tuple[np.ndarray, np.ndarray]:
        ops, _ = primitives(circuit)
        r = rank_terms(circuit)
        n = circuit.n_qubits + 2 * (r["t_gates"] // 2)
        heavy, batches = sum(o[0] == "H" for o in ops) + r["t_gates"] // 2, math.ceil(r["terms"] / 1024)
        return np.array([batches * len(ops), r["terms"] * heavy * n * n, r["terms"] * len(ops) * n], float), np.array([len(circuit), len(circuit) * 2.0**circuit.n_qubits])

    def _measure(self, circuit):
        r = min((amplitudes(circuit, [0]) for _ in range(2)), key=lambda r: r.seconds)
        best = math.inf
        for _ in range(2):
            t = time.perf_counter()
            circuit.statevector()
            best = min(best, time.perf_counter() - t)
        return r.seconds, best

    def fit(self, circuits: Sequence[CircuitIR]) -> "MagicPlanner":
        from scipy.optimize import nnls
        work, times = [self._work(c) for c in circuits], [self._measure(c) for c in circuits]
        self.rank, self.full = (nnls(np.array([w[j] / t[j] for w, t in zip(work, times)]), np.ones(len(work)))[0] for j in (0, 1))  # relative errors count
        return self

    def predict(self, circuit: CircuitIR, *, max_bytes: int = 1 << 30) -> dict[str, Any]:
        if self.rank is None:
            raise ValidationError("call fit first")
        begun = time.perf_counter()
        a, b = self._work(circuit)
        rank, full, memory = float(self.rank @ a), float(self.full @ b), 16 * 2**circuit.n_qubits
        use = "state" if memory <= max_bytes and full <= rank else "rank"
        return {"use": use, "rank_seconds": rank, "state_seconds": full, "state_bytes": memory, "terms": rank_terms(circuit)["terms"], "planning_seconds": time.perf_counter() - begun}

    def check(self, circuits: Sequence[CircuitIR]) -> dict[str, float]:
        """Ratio of predicted to measured time on new circuits, how often the faster way was named, and the cost of planning."""
        rows = []
        for c in circuits:
            p, (r, s) = self.predict(c), self._measure(c)
            rows.append((p["rank_seconds"] / r, p["state_seconds"] / s, (p["use"] == "rank") == (r < s), p["planning_seconds"] / min(r, s)))
        off = np.exp(np.abs(np.log(np.array([row[:2] for row in rows]))))
        return {"median_factor": float(np.median(off)), "worst_factor": float(off.max()), "right_choice": float(np.mean([row[2] for row in rows])), "planning_share": float(np.median([row[3] for row in rows])), "circuits": len(rows)}


__all__ = ["primitives", "StabilizerSum", "rank_terms", "RankResult", "amplitudes", "quasi_expectation", "MagicPlanner"]
