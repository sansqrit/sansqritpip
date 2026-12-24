"""Models of materials: band structures, superconductors in the mean field, and the Hubbard model with a circuit, DMRG and the exact answer.

These are models with a few parameters, not predictions for a named material. Energies are in units of the hopping unless stated.

References: Wecker, Hastings and Troyer, arXiv:1507.08969 (the circuit); Lieb and Wu, Phys. Rev. Lett. 20, 1445 (1968) (the exact
infinite chain); de Gennes, Superconductivity of Metals and Alloys (the superconductor).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .correlation_a38 import Determinants
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.observables import PauliSum


# ------------------------------------------------------------------ bands
@dataclass
class Lattice:
    """Electrons that hop between sites of a crystal.

    ``vectors`` are the rows that repeat the cell, ``hops`` lists (site, site in the other cell, cell, amplitude); the way back is
    added. Wave numbers are given in units of the reciprocal vectors, so 0.5 is the edge of the zone.
    """
    vectors: np.ndarray
    sites: int = 1
    hops: list[tuple[int, int, tuple[int, ...], complex]] = field(default_factory=list)
    levels: np.ndarray | None = None

    def __post_init__(self):
        self.vectors = np.atleast_2d(np.asarray(self.vectors, float))
        d = len(self.vectors)
        if d > 3 or np.linalg.matrix_rank(self.vectors) < d or type(self.sites) is not int or not 1 <= self.sites <= 200:
            raise ValidationError("one to three independent vectors and 1 to 200 sites are required")
        self.levels = np.zeros(self.sites) if self.levels is None else np.asarray(self.levels, float)
        for i, j, cell, _ in self.hops:
            if not (0 <= i < self.sites and 0 <= j < self.sites) or len(cell) != d or (i == j and not any(cell)):
                raise ValidationError("a hop connects two existing sites, with one cell number per vector; use levels for a site's own energy")

    def matrix(self, k) -> np.ndarray:
        k = np.atleast_1d(np.asarray(k, float))
        if k.shape != (len(self.vectors),):
            raise ValidationError(f"a wave number has {len(self.vectors)} components")
        h = np.diag(self.levels).astype(complex)
        for i, j, cell, t in self.hops:
            v = t * np.exp(2j * math.pi * float(k @ np.array(cell)))
            h[i, j] += v
            h[j, i] += np.conj(v)
        return h

    def bands(self, points) -> np.ndarray:
        """Energies for each wave number, lowest first."""
        return np.array([np.linalg.eigvalsh(self.matrix(k)) for k in points])

    def filled(self, electrons: float, *, grid: int = 24) -> dict[str, float]:
        """Energy per cell, highest filled and lowest empty level for ``electrons`` per cell (two spins), on a regular grid."""
        if not 0 < electrons < 2 * self.sites or grid < 2 or grid ** len(self.vectors) > 100_000:
            raise ValidationError("the electrons must fit into the bands and the grid must have at most 100,000 points")
        axes = np.meshgrid(*[(np.arange(grid) + 0.5) / grid] * len(self.vectors), indexing="ij")
        e = np.sort(self.bands(np.stack([a.ravel() for a in axes], 1)).ravel())
        cells = grid ** len(self.vectors)
        count = electrons * cells / 2
        whole = int(math.floor(count + 1e-9))
        energy = 2 * (e[:whole].sum() + (count - whole) * e[min(whole, len(e) - 1)]) / cells
        return {"energy": float(energy), "highest_filled": float(e[max(0, math.ceil(count - 1e-9) - 1)]), "lowest_empty": float(e[min(whole, len(e) - 1)]),
                "gap": float(max(0.0, e[min(whole, len(e) - 1)] - e[max(0, math.ceil(count - 1e-9) - 1)]))}


def path(corners: Sequence[Sequence[float]], points: int = 20) -> np.ndarray:
    """Wave numbers on straight lines between the corners."""
    c = np.asarray(corners, float)
    if len(c) < 2 or type(points) is not int or points < 1:
        raise ValidationError("at least two corners and one point per line are required")
    return np.concatenate([a + (b - a) * np.arange(points)[:, None] / points for a, b in zip(c[:-1], c[1:])] + [c[-1:]])


def honeycomb(hopping: float = 1.0, offset: float = 0.0) -> Lattice:
    """The carbon lattice of graphene; ``offset`` makes the two sites different and opens a gap of twice its size."""
    a = np.array([[1.5, math.sqrt(3) / 2], [1.5, -math.sqrt(3) / 2]])
    return Lattice(a, 2, [(0, 1, (0, 0), -hopping), (0, 1, (-1, 0), -hopping), (0, 1, (0, -1), -hopping)], [offset, -offset])


def two_bond_chain(short: float, long: float) -> Lattice:
    """A chain with alternating bonds; the gap is 2 |short - long|."""
    return Lattice([[1.0]], 2, [(0, 1, (0,), -short), (1, 0, (1,), -long)])


# ------------------------------------------------------------------ superconductors
def superconductor(hopping, attraction: float, *, potential=0.0, temperature: float = 0.0, start: float = 0.5, tolerance: float = 1e-10, max_iterations: int = 5000) -> dict[str, Any]:
    """Mean-field gap on every site for electrons that attract each other on the same site.

    ``hopping`` is the matrix of a finite lattice. ``potential`` is the chemical potential, one number or one per site.
    """
    h = np.asarray(hopping, float)
    n = len(h)
    if h.shape != (n, n) or not np.allclose(h, h.T) or not attraction > 0 or not temperature >= 0 or n > 600:
        raise ValidationError("a symmetric matrix of at most 600 sites, a positive attraction and a temperature of at least 0 are required")
    h = h - np.diag(np.broadcast_to(np.asarray(potential, float), (n,)))
    gap, change = np.full(n, float(start)), math.inf
    for iteration in range(1, max_iterations + 1):
        e, w = np.linalg.eigh(np.block([[h, np.diag(gap)], [np.diag(gap), -h]]))
        u, v, e = w[:n, n:], w[n:, n:], e[n:]
        balance = np.ones(n) if temperature == 0 else np.tanh(e / (2 * temperature))
        new = attraction * np.sum(u * v * balance, 1)
        change = float(abs(new - gap).max())
        gap = new
        if change < tolerance:
            break
    share = (1 - balance) / 2
    density = 2 * np.sum(v ** 2 * (1 - share) + u ** 2 * share, 1)
    return {"gap": gap, "lowest_excitation": float(e.min()), "density": density, "converged": change < tolerance, "iterations": iteration}


def critical_temperature(hopping, attraction: float, *, potential=0.0, accuracy: float = 1e-3) -> float:
    """Temperature above which the mean-field gap is gone: there the linearised gap equation loses its solution."""
    h = np.asarray(hopping, float)
    n = len(h)
    if h.shape != (n, n) or not np.allclose(h, h.T) or not attraction > 0 or n > 300:
        raise ValidationError("a symmetric matrix of at most 300 sites and a positive attraction are required")
    e, w = np.linalg.eigh(h - np.diag(np.broadcast_to(np.asarray(potential, float), (n,))))

    both = (w[:, :, None] * w[:, None, :]).reshape(n, -1)

    def grows(t):
        f = np.tanh(e / (2 * t))
        total = e[:, None] + e[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            pair = np.where(abs(total) > 1e-10, (f[:, None] + f[None]) / (2 * total), 0.25 / t / np.cosh(np.clip(e / (2 * t), -300, 300))[:, None] ** 2)
        return attraction * np.linalg.eigvalsh((both * pair.ravel()) @ both.T)[-1] > 1
    low, high = 1e-6, max(1.0, attraction)
    while grows(high):
        high *= 2
    if not grows(low):
        return 0.0
    while high - low > accuracy * high:
        middle = (low + high) / 2
        low, high = (middle, high) if grows(middle) else (low, middle)
    return (low + high) / 2


# ------------------------------------------------------------------ the Hubbard chain
def infinite_chain_energy(interaction: float) -> float:
    """Exact energy per site of the endless half-filled Hubbard chain with hopping 1 (Lieb and Wu)."""
    from scipy.integrate import quad
    from scipy.special import j0, j1
    if not interaction >= 0:
        raise ValidationError("the interaction must not be negative")
    f = lambda x: j0(x) * j1(x) / (x * (1 + math.exp(min(700.0, x * interaction / 2)))) if x > 1e-12 else 0.25
    return -4 * quad(f, 0, 60 if interaction > 0.5 else 400, limit=2000)[0]


def hubbard_words(sites: int, interaction: float, *, hopping: float = 1.0) -> PauliSum:
    """The open chain on 2 * sites qubits: up on qubit 2i, down on qubit 2i + 1."""
    n = 2 * sites
    terms: dict[str, float] = {}

    def add(value, letters):
        w = "".join(letters.get(q, "I") for q in range(n - 1, -1, -1))
        terms[w] = terms.get(w, 0.0) + value
    for i in range(sites - 1):
        for s in range(2):
            a = 2 * i + s
            for x in "XY":
                add(-hopping / 2, {a: x, a + 1: "Z", a + 2: x})
    for i in range(sites):
        add(interaction / 4, {})
        add(interaction / 4, {2 * i: "Z", 2 * i + 1: "Z"})
        for s in range(2):
            add(-interaction / 4, {2 * i + s: "Z"})
    return PauliSum(n, terms)


class HubbardCircuit:
    """The half-filled open chain on a simulated quantum computer.

    The start is the exact state without interaction. Every layer turns by the interaction, then by the hopping on even and on
    odd bonds; the three angles of each layer are trained.
    """

    def __init__(self, sites: int, interaction: float, *, hopping: float = 1.0):
        if type(sites) is not int or sites % 2 or not 2 <= sites <= 10 or not math.isfinite(interaction) or not hopping > 0:
            raise ValidationError("an even number of 2 to 10 sites and a finite interaction are required")
        self.sites, self.interaction, self.hopping = sites, float(interaction), float(hopping)
        one = np.zeros((sites, sites))
        for i in range(sites - 1):
            one[i, i + 1] = one[i + 1, i] = -hopping
        two = np.zeros((sites,) * 4)
        for i in range(sites):
            two[i, i, i, i] = interaction
        self.space = Determinants(one, two, sites // 2, sites // 2)
        m = self.space.shape[0]
        move = np.asarray(self.space.moves[0][0].todense()).reshape(sites, sites, m, m)
        part = lambda first: sum(one[i, i + 1] * (move[i, i + 1] + move[i + 1, i]) for i in range(first, sites - 1, 2)) if first < sites - 1 else np.zeros((m, m))
        self.bonds = [np.linalg.eigh(part(0)), np.linalg.eigh(part(1))]
        self.parts = [part(0), part(1)]
        start = np.linalg.eigh(self.parts[0] + self.parts[1])[1][:, 0]
        self.start = np.outer(start, start).astype(complex)
        self.double = np.array([[(a & b).bit_count() for b in self.space.down] for a in self.space.up], float)

    def _apply(self, kind, angle, v):
        if kind == 0:
            return np.exp(-1j * angle * self.interaction * self.double) * v
        e, u = self.bonds[kind - 1]
        t = (u * np.exp(-1j * angle * e)) @ u.T
        return t @ v @ t.T

    def _generator(self, kind, v):
        if kind == 0:
            return self.interaction * self.double * v
        return self.parts[kind - 1] @ v + v @ self.parts[kind - 1]

    def _h(self, v):
        return self._generator(0, v) + self._generator(1, v) + self._generator(2, v)

    def state(self, angles) -> np.ndarray:
        v = self.start
        for k, x in enumerate(angles):
            v = self._apply(k % 3, x, v)
        return v

    def energy(self, angles) -> tuple[float, np.ndarray]:
        v = self.state(angles)
        back = self._h(v)
        value, out = float(np.vdot(v, back).real), np.zeros(len(angles))
        for k in range(len(angles) - 1, -1, -1):
            out[k] = 2 * np.vdot(back, -1j * self._generator(k % 3, v)).real
            v, back = self._apply(k % 3, -angles[k], v), self._apply(k % 3, -angles[k], back)
        return value, out

    def train(self, layers: int, *, starts: int = 3, seed: int = 0) -> dict[str, Any]:
        from scipy.optimize import minimize
        began, best = time.perf_counter(), None
        rng = np.random.default_rng(seed)
        for k in range(starts):
            guess = np.tile([0.15, 0.1, 0.1], layers) * (1 + (0.5 * rng.normal(size=3 * layers) if k else 0))
            r = minimize(self.energy, guess, jac=True, method="BFGS", options={"maxiter": 600, "gtol": 1e-7})
            if best is None or r.fun < best.fun:
                best = r
        half = self.sites // 2
        return {"energy": float(best.fun), "angles": best.x, "layers": layers, "largest_slope": float(abs(best.jac).max()), "seconds": time.perf_counter() - began,
                "two_qubit_gates": 2 * 2 * half * (self.sites - half) + layers * 2 * (2 * (self.sites - 1) + self.sites)}

    def correlations(self, v) -> np.ndarray:
        """<S^z_0 S^z_r> for every distance r from the first site."""
        p = np.abs(v) ** 2
        spin = [np.array([[(a >> i & 1) - (b >> i & 1) for b in self.space.down] for a in self.space.up]) / 2 for i in range(self.sites)]
        return np.array([float(np.sum(p * spin[0] * s)) for s in spin])

    def exact(self) -> tuple[float, np.ndarray]:
        e, v, ok = self.space.lowest(1)
        if not ok:
            raise ValidationError("the exact diagonalisation did not converge")
        return float(e[0]), v[0]


def hubbard_mean_field(sites: int, interaction: float, *, hopping: float = 1.0, start: float = 0.4) -> dict[str, Any]:
    """Mean field with alternating magnetic order, the simplest classical answer."""
    h = np.zeros((sites, sites))
    for i in range(sites - 1):
        h[i, i + 1] = h[i + 1, i] = -hopping
    n = np.stack([0.5 + start * (-1.0) ** np.arange(sites), 0.5 - start * (-1.0) ** np.arange(sites)])
    for _ in range(3000):
        new, c = [], []
        for s in range(2):
            u = np.linalg.eigh(h + np.diag(interaction * n[1 - s]))[1][:, :sites // 2]
            c.append(u)
            new.append((u ** 2).sum(1))
        new = np.stack(new)
        if abs(new - n).max() < 1e-12:
            break
        n = 0.5 * n + 0.5 * new
    energy = sum(float(np.sum(u * (h @ u))) for u in c) + interaction * float(n[0] @ n[1])
    d = [u @ u.T for u in c]
    z = (n[0] - n[1]) / 2
    corr = np.array([z[0] * z[r] + (-(d[0][0, r] ** 2 + d[1][0, r] ** 2) / 4 if r else (n[0][0] * (1 - n[0][0]) + n[1][0] * (1 - n[1][0])) / 4) for r in range(sites)])
    return {"energy": energy, "correlations": corr, "magnetisation": z}


def hubbard_study(sites: int = 6, interaction: float = 4.0, *, layers: Sequence[int] = (1, 2, 4), bonds: Sequence[int] = (4, 8, 16, 32), seed: int = 0) -> dict[str, Any]:
    """Energy and spin correlations from the circuit, DMRG and the mean field, each against exact diagonalisation."""
    from .dmrg_a38 import ground_state, number_operator
    circuit = HubbardCircuit(sites, interaction)
    began = time.perf_counter()
    energy, v = circuit.exact()
    right, rows = circuit.correlations(v), []
    exact_time = time.perf_counter() - began

    def note(method, e, corr, seconds, **more):
        rows.append({"method": method, "energy_error": e - energy, "correlation_error": float(abs(np.asarray(corr) - right).max()), "seconds": seconds, **more})
    began = time.perf_counter()
    mean = hubbard_mean_field(sites, interaction)
    note("mean field", mean["energy"], mean["correlations"], time.perf_counter() - began, quantum=False)
    h, n = hubbard_words(sites, interaction), 2 * sites
    up = [2 * i for i in range(0, sites, 2)]
    down = [2 * i + 1 for i in range(1, sites, 2)]
    keep = {"up": (number_operator(n, range(0, n, 2)), sites // 2), "down": (number_operator(n, range(1, n, 2)), sites // 2)}
    for m in bonds:
        began = time.perf_counter()
        r = ground_state(h, bond=m, start=up + down, conserve=keep, seed=seed)
        corr = []
        for i in range(sites):
            words: dict[str, float] = {}
            for s, a in ((1, 0), (-1, 1)):
                for t, b in ((1, 2 * i), (-1, 2 * i + 1)):
                    w = "".join("Z" if (q == a) != (q == b) else "I" for q in range(n - 1, -1, -1))
                    words[w] = words.get(w, 0.0) + s * t / 16
            corr.append(r.expectation(PauliSum(n, {w: c for w, c in words.items() if c} or {"I" * n: 0.0})))
        note(f"DMRG, bond {m}", r.energy, corr, time.perf_counter() - began, quantum=False, numbers_stored=sum(t.size for t in r.tensors))
    for k in layers:
        r = circuit.train(k, seed=seed)
        note(f"circuit, {k} layer{'s' if k > 1 else ''}", r["energy"], circuit.correlations(circuit.state(r["angles"])), r["seconds"], quantum=True, two_qubit_gates=r["two_qubit_gates"],
             parameters=3 * k)
    return {"sites": sites, "interaction": interaction, "exact_energy": energy, "exact_correlations": right, "exact_seconds": exact_time, "qubits": n, "rows": rows,
            "assumptions": ["open chain, half filled, hopping 1", "the circuit is simulated without noise and its expectation values are exact"]}


__all__ = ["HubbardCircuit", "Lattice", "critical_temperature", "honeycomb", "hubbard_mean_field", "hubbard_study", "hubbard_words", "infinite_chain_energy", "path",
           "superconductor", "two_bond_chain"]
