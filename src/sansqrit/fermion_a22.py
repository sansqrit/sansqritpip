"""Matchgate (fermionic Gaussian) simulation with pairing, and small lattice models with exact references.

The simulator tracks the 2n x 2n matrix M[a, b] = -i <g_a g_b> of Majorana operators
g_2q = Z...Z X_q and g_2q+1 = Z...Z Y_q, so time and memory are polynomial in the number of qubits.

References: Terhal and DiVincenzo (quant-ph/0108010); Bravyi (quant-ph/0404180); Pfeuty, Ann. Phys. 57, 79 (1970).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.chemistry import hermitian_pauli, hubbard_terms
from .quantum.circuit_ir import CircuitIR
from .quantum.observables import PauliSum


class GaussianState:
    """|0...0> evolved by nearest-neighbour matchgates; particle-number breaking (pairing) terms are included."""

    def __init__(self, n: int):
        if not 1 <= n <= 1000:
            raise ResourceLimitExceeded("Gaussian simulation is limited to 1000 qubits")
        from .planner_a31 import enter
        enter("fermions", n)
        self.n = n
        self.m = np.zeros((2 * n, 2 * n))
        even = np.arange(0, 2 * n, 2)
        self.m[even, even + 1], self.m[even + 1, even] = 1, -1

    def _turn(self, a, b, theta):
        """Conjugation by exp(-theta g_a g_b / 2)."""
        c, s = math.cos(theta), math.sin(theta)
        for m in (self.m, self.m.T):
            x, y = m[a].copy(), m[b].copy()
            m[a], m[b] = c * x - s * y, s * x + c * y

    def apply(self, name: str, qubits, params=()) -> None:
        """Rz, Phase, Z, S, T and X anywhere; RXX, RYY, SWAP-like fSWAP and iSWAP on neighbouring wires."""
        q = [int(x) for x in qubits]
        if any(not 0 <= x < self.n for x in q):
            raise ValidationError("qubit out of range")
        fixed = {"Z": math.pi, "S": math.pi / 2, "Sdg": -math.pi / 2, "T": math.pi / 4, "Tdg": -math.pi / 4, "I": 0.0}
        if name in fixed or name in {"Rz", "Phase", "U1"}:
            self._turn(2 * q[0], 2 * q[0] + 1, fixed[name] if name in fixed else float(params[0]))
            return
        if name == "X":  # flips the sign of g_2q+1 and of every later pair
            self.m[2 * q[0] + 1:] *= -1
            self.m[:, 2 * q[0] + 1:] *= -1
            return
        if name in {"RXX", "RYY", "iSWAP", "fSWAP"}:
            a, b = min(q), max(q)
            if b != a + 1:
                raise FeatureNotAvailableError(f"{name} is a matchgate only on neighbouring wires; {a} and {b} are not")
            if name in {"iSWAP", "fSWAP"}:  # exp(i pi (XX + YY) / 4), then S-dagger on both wires for fSWAP
                self.apply("RXX", (a, b), (-math.pi / 2,)); self.apply("RYY", (a, b), (-math.pi / 2,))
                if name == "fSWAP":
                    self.apply("Sdg", (a,)); self.apply("Sdg", (b,))
            elif name == "RXX":
                self._turn(2 * a + 1, 2 * b, float(params[0]))
            else:
                self._turn(2 * a, 2 * b + 1, -float(params[0]))
            return
        raise FeatureNotAvailableError(f"{name} is not a matchgate; use a general simulator")

    @classmethod
    def run(cls, c: CircuitIR) -> "GaussianState":
        out = cls(c.n_qubits)
        for i in c:
            if i.name == "barrier":
                continue
            if i.condition is not None or not i.is_gate:
                raise FeatureNotAvailableError("only static matchgate circuits are supported")
            out.apply(i.name, i.qubits, i.params)
        return out

    def z(self, q: int) -> float:
        return float(self.m[2 * q, 2 * q + 1])

    def zz(self, p: int, q: int) -> float:
        """<Z_p Z_q> by Wick's theorem."""
        if p == q:
            return 1.0
        a, b, c, d = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
        m = self.m
        return float(m[a, b] * m[c, d] - m[a, c] * m[b, d] + m[a, d] * m[b, c])

    def _project(self, m, q, bit):
        a, b, s = 2 * q, 2 * q + 1, 1 - 2 * bit
        p = (1 + s * m[a, b]) / 2
        if p < 1e-14:
            return 0.0, m
        out = m + s * (np.outer(m[:, a], m[b]) - np.outer(m[:, b], m[a])) / (2 * p)
        out[[a, b]] = 0
        out[:, [a, b]] = 0
        out[a, b], out[b, a] = s, -s
        return float(p), out

    def probability(self, bits: str) -> float:
        """Chance of one full measurement outcome; qubit 0 is the rightmost character."""
        if len(bits) != self.n or set(bits) - set("01"):
            raise ValidationError("one 0 or 1 per qubit is required")
        m, total = self.m, 1.0
        for q, b in enumerate(reversed(bits)):
            p, m = self._project(m, q, int(b))
            total *= p
            if not total:
                return 0.0
        return total

    def sample(self, shots: int, *, seed: int = 0) -> list[str]:
        if not 1 <= shots <= 100000:
            raise ResourceLimitExceeded("1..100000 shots")
        rng, out = np.random.default_rng(seed), []
        for _ in range(shots):
            m, bits = self.m, ""
            for q in range(self.n):
                b = int(rng.random() * 2 >= 1 + m[2 * q, 2 * q + 1])
                p, m = self._project(m, q, b)
                bits = str(b) + bits
            out.append(bits)
        return out


def matchgate_benchmark(sizes=(4, 8, 12, 50, 200), *, layers: int = 4, seed: int = 0, dense_limit: int = 16) -> list[dict]:
    """Run time, peak memory and representation size against the dense simulator on random matchgate circuits."""
    import tracemalloc
    from .algorithms_a22 import run_state
    rows = []
    for n in sizes:
        rng = np.random.default_rng([seed, n])
        c = random_matchgates(n, layers, rng)
        tracemalloc.start()
        start = time.perf_counter()
        g = GaussianState.run(c)
        z = np.array([g.z(q) for q in range(n)])
        seconds, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        row = {"qubits": n, "gates": len(c), "seconds": seconds, "peak_bytes": peak, "representation_bytes": g.m.nbytes,
               "dense_representation_bytes": 16 * 2 ** n, "largest_error": None, "dense_seconds": None, "dense_peak_bytes": None}
        if n <= dense_limit:
            tracemalloc.start()
            start = time.perf_counter()
            p = np.abs(run_state(c)) ** 2
            want = np.array([(p.reshape(-1, 2, 1 << q).sum(axis=(0, 2)) @ [1, -1]) for q in range(n)])
            row["dense_seconds"], row["dense_peak_bytes"] = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            row["largest_error"] = float(np.abs(z - want).max())
        rows.append(row)
    return rows


def random_matchgates(n: int, layers: int, rng) -> CircuitIR:
    c = CircuitIR(n)
    for k in range(layers):
        for q in range(n):
            c.rz(float(rng.uniform(0, 6)), q)
        for q in range(k % 2, n - 1, 2):
            c.rxx(float(rng.uniform(0, 6)), q, q + 1).ryy(float(rng.uniform(0, 6)), q, q + 1)
    return c


# ------------------------------------------------------------------ lattice models
def spin_model(sites: int, edges, *, jx: float = 0.0, jy: float = 0.0, jz: float = 0.0, field: float = 0.0, axis: str = "Z") -> PauliSum:
    """sum over edges of jx XX + jy YY + jz ZZ, plus field times the single-site ``axis`` operator."""
    edges = [tuple(sorted(map(int, e))) for e in edges]
    if not 1 <= sites <= 12 or len(set(edges)) != len(edges) or any(a == b or a < 0 or b >= sites for a, b in edges) or axis not in set("XYZ"):
        raise ValidationError("invalid lattice")
    h = PauliSum(sites, {})
    for a, b in edges:
        for p, j in (("X", jx), ("Y", jy), ("Z", jz)):
            if j:
                h = h + PauliSum.single(sites, {a: p, b: p}, j)
    for q in range(sites):
        if field:
            h = h + PauliSum.single(sites, {q: axis}, field)
    return h


def chain(sites: int, *, periodic: bool = False) -> list[tuple[int, int]]:
    return [(k, k + 1) for k in range(sites - 1)] + ([(0, sites - 1)] if periodic and sites > 2 else [])


def grid(rows: int, columns: int, *, periodic: bool = False) -> list[tuple[int, int]]:
    out = set()
    for r in range(rows):
        for c in range(columns):
            for a, b in ((r + 1, c), (r, c + 1)):
                if periodic or a < rows and b < columns:
                    e = tuple(sorted((r * columns + c, a % rows * columns + b % columns)))
                    if e[0] != e[1]:
                        out.add(e)
    return sorted(out)


def lattice_spectrum(h: PauliSum, *, levels: int = 6, correlations=("ZZ",), max_qubits: int = 10) -> dict:
    """Lowest energies and ground-state correlation matrices by exact diagonalisation.

    A degenerate ground space is averaged, which keeps the correlations independent of the eigenvector choice.
    """
    if h.n_qubits > max_qubits:
        raise ResourceLimitExceeded(f"exact lattice spectra are limited to {max_qubits} sites")
    values, vectors = np.linalg.eigh(h.to_matrix(max_qubits=max_qubits))
    ground = vectors[:, values < values[0] + 1e-9].T
    n = h.n_qubits
    out = {}
    for pair in correlations:
        if len(pair) != 2 or set(pair) - set("XYZ"):
            raise ValidationError("correlations are two-letter words such as 'ZZ'")
        m = np.eye(n)
        for a in range(n):
            for b in range(a):
                op = PauliSum.single(n, {a: pair[0], b: pair[1]})
                m[a, b] = m[b, a] = np.mean([op.expectation(v) for v in ground])
        out[pair] = m
    return {"energies": values[:levels], "degeneracy": len(ground), "gap": float(values[len(ground)] - values[0]) if len(ground) < len(values) else None,
            "correlations": out}


def hubbard_model(sites: int, edges, *, hopping: float = 1.0, interaction: float = 4.0, chemical_potential: float = 0.0) -> PauliSum:
    """Jordan-Wigner form of the spinful Hubbard model; site k uses wires 2k (up) and 2k+1 (down)."""
    if not 1 <= sites <= 5:
        raise ResourceLimitExceeded("the qubit form is limited to 5 sites")
    terms = hubbard_terms(sites, edges, hopping, interaction)
    terms += [(-chemical_potential, ((q, True), (q, False))) for q in range(2 * sites) if chemical_potential]
    return hermitian_pauli(2 * sites, terms)


def ising_ground_energy(sites: int, coupling: float, field: float) -> float:
    """Free-fermion ground energy of the open chain -J sum ZZ - g sum X (exact for any length)."""
    a = np.diag(np.full(sites, 2.0 * field)) + np.diag(np.full(sites - 1, 2.0 * coupling), 1)
    return float(-np.linalg.svd(a, compute_uv=False).sum() / 2)


__all__ = ["GaussianState", "matchgate_benchmark", "random_matchgates", "spin_model", "chain", "grid", "lattice_spectrum", "hubbard_model",
           "ising_ground_energy"]
