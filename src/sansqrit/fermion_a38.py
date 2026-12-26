"""Fermions: their algebra, four mappings to qubits, networks of fermionic swaps, and circuits of fermionic gates.

A mode is empty or full. Creation and annihilation operators of different modes anticommute, which is where the signs come
from that qubits do not have. Everything here is exact; sizes are limited and named in the errors.

References: Bravyi and Kitaev, quant-ph/0003137; Seeley, Richard and Love, arXiv:1208.5986 (parity and Bravyi-Kitaev);
Jiang et al., arXiv:1910.10746 (ternary trees); Kivlichan et al., arXiv:1711.04789 (swap networks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.observables import PauliSum

Factor = tuple[int, bool]  # mode, creation
MAPPINGS = ("jordan_wigner", "parity", "bravyi_kitaev", "ternary_tree")


# ------------------------------------------------------------------ algebra
class FermionSum:
    """Sum of products of creation ``(mode, True)`` and annihilation ``(mode, False)`` operators.

    Sums, products and scalars work with + - * and are brought to normal order: creations first, each group with falling modes.
    Two sums are equal exactly when their normal orders are.
    """

    def __init__(self, modes: int, terms: Iterable[tuple[complex, Sequence[Factor]]] | Mapping[tuple[Factor, ...], complex] = (), *, limit: int = 200_000):
        if type(modes) is not int or not 1 <= modes <= 1000:
            raise ValidationError("the number of modes must be between 1 and 1000")
        self.modes, self.limit = modes, limit
        self.terms: dict[tuple[Factor, ...], complex] = {}
        items = [(c, f) for f, c in terms.items()] if isinstance(terms, Mapping) else list(terms)
        for c, factors in items:
            factors = tuple((m, bool(up)) for m, up in factors)
            if any(type(m) is not int or not 0 <= m < modes for m, _ in factors) or not np.isfinite(complex(c)):
                raise ValidationError(f"every factor needs a mode from 0 to {modes - 1} and every term a finite number")
            self._add(complex(c), factors)
        self._clean()

    def _clean(self):
        self.terms = {k: v for k, v in self.terms.items() if abs(v) > 1e-15}

    def _add(self, c, factors):
        """Insert one product in normal order: a_i a+_j = delta_ij - a+_j a_i."""
        stack = [(c, factors)]
        while stack:
            c, f = stack.pop()
            for k in range(len(f) - 1):
                (m, up), (n, vp) = f[k], f[k + 1]
                if up == vp and m == n:
                    break
                if (vp and not up) or (up == vp and m < n):
                    stack.append((-c, f[:k] + (f[k + 1], f[k]) + f[k + 2:]))
                    if up != vp and m == n:
                        stack.append((c, f[:k] + f[k + 2:]))
                    break
            else:
                self.terms[f] = self.terms.get(f, 0) + c
                if len(self.terms) > self.limit:
                    raise ResourceLimitExceeded(f"more than {self.limit} terms")

    def _new(self, items):
        out = FermionSum(self.modes, (), limit=self.limit)
        for c, f in items:
            out._add(c, f)
        out._clean()
        return out

    def _same(self, other):
        if other.modes != self.modes:
            raise ValidationError("the sums have different numbers of modes")

    def __add__(self, other):
        if not isinstance(other, FermionSum):
            return self + self._new([(complex(other), ())])
        self._same(other)
        return self._new([(c, f) for x in (self, other) for f, c in x.terms.items()])

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, FermionSum):
            return self._new([(c * complex(other), f) for f, c in self.terms.items()])
        self._same(other)
        if len(self.terms) * len(other.terms) > self.limit:
            raise ResourceLimitExceeded("the product has too many terms")
        return self._new([(a * b, f + g) for f, a in self.terms.items() for g, b in other.terms.items()])

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-1 * other if isinstance(other, FermionSum) else -other)

    def __eq__(self, other):
        return isinstance(other, FermionSum) and self.modes == other.modes and all(abs(v) < 1e-12 for v in (self - other).terms.values())

    __hash__ = None

    def adjoint(self) -> "FermionSum":
        return self._new([(c.conjugate(), tuple((m, not up) for m, up in reversed(f))) for f, c in self.terms.items()])

    def commutator(self, other) -> "FermionSum":
        return self * other - other * self

    def anticommutator(self, other) -> "FermionSum":
        return self * other + other * self

    @property
    def even(self) -> bool:
        """Only even products can be physical observables or generators of motion."""
        return all(len(f) % 2 == 0 for f in self.terms)

    @property
    def conserves_number(self) -> bool:
        return all(sum(1 if up else -1 for _, up in f) == 0 for f in self.terms)

    @property
    def hermitian(self) -> bool:
        return self == self.adjoint()

    def matrix(self, *, max_modes: int = 10) -> np.ndarray:
        """Matrix over occupations; mode k is bit k, and signs count the full modes below."""
        n = self.modes
        if n > max_modes:
            raise ResourceLimitExceeded(f"matrices are limited to {max_modes} modes")
        index = np.arange(1 << n)
        out = np.zeros((1 << n, 1 << n), complex)
        for f, c in self.terms.items():
            state, sign, alive = index.copy(), np.full(1 << n, c), np.ones(1 << n, bool)
            for m, up in reversed(f):
                full = state >> m & 1
                alive &= full == (0 if up else 1)
                below = np.array([(int(s) & ((1 << m) - 1)).bit_count() & 1 for s in state])
                sign = sign * (1 - 2 * below)
                state = state ^ (1 << m)
            out[state[alive], index[alive]] += sign[alive]
        return out


def ladder(modes: int, mode: int, create: bool = False) -> FermionSum:
    """A single creation or annihilation operator."""
    return FermionSum(modes, [(1.0, [(mode, create)])])


# ------------------------------------------------------------------ mappings to qubits
def _multiply(a, b):
    """Product of Pauli operators (x, z, power of i) that stand for i^power X^x Z^z."""
    return a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * (a[1] & b[0]).bit_count()) % 4


class QubitMapping:
    """A mapping of fermion modes to as many qubits; made by :func:`mapping`."""

    def __init__(self, kind: str, modes: int):
        self.kind, self.modes = kind, modes
        self.matrix = None if kind == "ternary_tree" else self._matrix(kind, modes)
        self.majoranas = self._tree(modes) if kind == "ternary_tree" else self._linear()

    @staticmethod
    def _matrix(kind, n):
        """Bit q of the qubits is the parity of the modes in row q."""
        a = np.eye(n, dtype=np.uint8)
        for q in range(n):
            if kind == "parity":
                a[q, :q + 1] = 1
            elif kind == "bravyi_kitaev":
                a[q, q + 1 - ((q + 1) & -(q + 1)):q + 1] = 1
        return a

    def _linear(self):
        n, a = self.modes, self.matrix
        inverse = np.zeros((n, n), np.uint8)  # a is lower triangular
        for k in range(n):
            row = np.eye(1, n, k, dtype=np.uint8)[0]
            for j in range(k):
                if a[k, j]:
                    row = row ^ inverse[j]
            inverse[k] = row
        mask = lambda v: sum(1 << q for q in np.nonzero(v)[0].tolist())
        out, below = [], np.zeros(n, np.uint8)
        for k in range(n):
            flip = mask(a[:, k])
            upto = below ^ inverse[k]
            first, second = mask(below), mask(upto)
            # a + a+ flips the mode with the sign of the modes below; i (a+ - a) has the sign of the mode itself as well.
            for z in (first, second):
                out.append((flip, z, (flip & z).bit_count() % 4))
            below = upto
        return out

    @staticmethod
    def _tree(n):
        """Strings along the 2n + 1 ways from the root to a leaf of a balanced ternary tree; the last one is not used."""
        out = []

        def walk(node, x, z):
            if node >= n:
                out.append((x, z, (x & z).bit_count() % 4))
                return
            for k, (dx, dz) in enumerate(((1, 0), (1, 1), (0, 1))):
                walk(3 * node + 1 + k, x | dx << node, z | dz << node)
        walk(0, 0, 0)
        return out[:2 * n]

    def word(self, factors: Sequence[Factor]) -> dict[str, complex]:
        """Pauli words of a product of creation and annihilation operators."""
        total = {(0, 0): 1 + 0j}
        for m, up in factors:
            new: dict[tuple[int, int], complex] = {}
            pair = ((self.majoranas[2 * m], 0.5), (self.majoranas[2 * m + 1], -0.5j if up else 0.5j))
            for (x, z), c in total.items():
                for op, w in pair:
                    a, b, power = _multiply((x, z, 0), op)
                    new[a, b] = new.get((a, b), 0) + c * w * 1j ** power
            total = new
        n = self.modes
        return {self._text(x, z, n): c * (-1j) ** (x & z).bit_count() for (x, z), c in total.items() if abs(c) > 1e-15}

    @staticmethod
    def _text(x, z, n):
        return "".join("IXZY"[(x >> q & 1) + 2 * (z >> q & 1)] for q in range(n - 1, -1, -1))

    def qubits(self, h: FermionSum) -> PauliSum:
        """The operator on qubits. It must be Hermitian."""
        if h.modes != self.modes:
            raise ValidationError(f"this mapping has {self.modes} modes, the operator {h.modes}")
        out: dict[str, complex] = {}
        for f, c in h.terms.items():
            for w, v in self.word(f).items():
                out[w] = out.get(w, 0) + c * v
        if any(abs(v.imag) > 1e-9 for v in out.values()):
            raise ValidationError("the operator is not Hermitian")
        return PauliSum(self.modes, {w: v.real for w, v in out.items() if abs(v) > 1e-14} or {"I" * self.modes: 0.0})

    def occupation(self, full: Iterable[int]) -> str:
        """Qubit values, highest qubit first, for the given full modes. A ternary tree has no such simple state."""
        if self.matrix is None:
            raise ValidationError("occupations are not product states of single bits in a ternary tree mapping")
        v = np.zeros(self.modes, np.uint8)
        v[list(full)] = 1
        return "".join(map(str, (self.matrix @ v % 2)[::-1]))

    def weights(self) -> dict[str, float]:
        """Largest and mean number of qubits that a single ladder operator touches."""
        w = [(x | z).bit_count() for x, z, _ in self.majoranas]
        return {"largest": max(w), "mean": sum(w) / len(w)}


def mapping(kind: str, modes: int) -> QubitMapping:
    """``jordan_wigner``, ``parity``, ``bravyi_kitaev`` or ``ternary_tree`` for up to 200 modes."""
    if kind not in MAPPINGS or type(modes) is not int or not 1 <= modes <= 200:
        raise ValidationError(f"the mapping must be one of {', '.join(MAPPINGS)} with 1 to 200 modes")
    return QubitMapping(kind, modes)


def spin_blocks(h: FermionSum) -> FermionSum:
    """Rename modes from up, down, up, down, ... to all up first, then all down."""
    if h.modes % 2:
        raise ValidationError("an even number of modes is required")
    half = h.modes // 2
    return FermionSum(h.modes, [(c, [(m // 2 + half * (m % 2), up) for m, up in f]) for f, c in h.terms.items()])


def two_qubit_reduction(h: FermionSum, up: int, down: int) -> dict[str, Any]:
    """Parity mapping with the two qubits removed that hold the numbers of electrons modulo 2.

    The modes must be ordered with all up modes first (:func:`spin_blocks`), and the operator must keep both numbers even or odd.
    """
    n, half = h.modes, h.modes // 2
    if n % 2 or n < 4 or not (0 <= up <= half and 0 <= down <= half):
        raise ValidationError("an even number of at least 4 modes and fitting numbers of electrons are required")
    full = mapping("parity", n).qubits(h)
    signs = {half - 1: (-1) ** up, n - 1: (-1) ** (up + down)}
    out: dict[str, float] = {}
    for w, c in full.terms.items():
        letters = {q: w[n - 1 - q] for q in signs}
        if any(x not in "IZ" for x in letters.values()):
            raise ValidationError("the operator changes the number of up or down electrons by an odd number")
        value = c
        for q, x in letters.items():
            value *= signs[q] if x == "Z" else 1
        small = "".join(x for k, x in enumerate(w) if n - 1 - k not in signs)
        out[small] = out.get(small, 0.0) + value
    return {"hamiltonian": PauliSum(n - 2, {w: c for w, c in out.items() if abs(c) > 1e-14} or {"I" * (n - 2): 0.0}), "qubits_before": n, "qubits_after": n - 2,
            "terms_before": len(full.terms), "terms_after": len(out)}


def mapping_study(h: FermionSum) -> list[dict[str, Any]]:
    """Terms and Pauli weights of the same operator in every mapping."""
    rows = []
    for kind in MAPPINGS:
        q = mapping(kind, h.modes).qubits(h)
        w = [sum(x != "I" for x in word) for word in q.terms]
        rows.append({"mapping": kind, "terms": len(w), "largest_weight": max(w), "mean_weight": sum(w) / len(w), "cnots_per_step": sum(2 * (x - 1) for x in w if x > 1)})
    return rows


# ------------------------------------------------------------------ networks of fermionic swaps
def swap_network_step(hopping, repulsion, time: float) -> dict[str, Any]:
    """One product-formula step for sum t_pq a+_p a_q + sum_{p<q} v_pq n_p n_q on qubits in a line.

    Neighbours interact and trade places in every layer. After as many layers as modes, every pair has met once and the order
    is reversed. All gates act on neighbours; nothing is routed. ``circuit`` starts in the Jordan-Wigner order.
    """
    t, v = np.asarray(hopping, float), np.asarray(repulsion, float)
    n = len(t)
    if t.shape != (n, n) or v.shape != (n, n) or not np.allclose(t, t.T) or not np.allclose(v, v.T) or n < 2 or not np.isfinite(t).all() or not np.isfinite(v).all():
        raise ValidationError("two symmetric matrices of equal size are required")
    if n > 200:
        raise ResourceLimitExceeded("at most 200 modes are supported")
    c, order = CircuitIR(n), list(range(n))
    for q in range(n):
        c.append("Phase", [q], [-time * float(t[q, q])])
    layers = 0
    for layer in range(n):
        busy = False
        for q in range(layer % 2, n - 1, 2):
            a, b = order[q], order[q + 1]
            angle = time * float(t[a, b])
            c.append("RXX", [q, q + 1], [angle])  # exp(-i angle (XX + YY) / 2) moves one electron between neighbours
            c.append("RYY", [q, q + 1], [angle])
            c.append("CP", [q, q + 1], [-time * float(v[a, b])])
            c.append("SWAP", [q, q + 1])
            c.append("CZ", [q, q + 1])
            order[q], order[q + 1], busy = b, a, True
        layers += busy
    return {"circuit": c, "order": order, "layers": layers, "neighbour_blocks": n * (n - 1) // 2}


def swap_network_unitary(hopping, repulsion, time: float) -> np.ndarray:
    """What :func:`swap_network_step` must do, from exact exponentials of the fermion terms (at most 8 modes)."""
    from scipy.linalg import expm
    t, v = np.asarray(hopping, float), np.asarray(repulsion, float)
    n = len(t)
    if n > 8:
        raise ResourceLimitExceeded("the comparison is limited to 8 modes")
    total = expm(-1j * time * FermionSum(n, [(t[q, q], [(q, True), (q, False)]) for q in range(n)]).matrix())
    order = list(range(n))
    for layer in range(n):
        for q in range(layer % 2, n - 1, 2):
            a, b = order[q], order[q + 1]
            h = FermionSum(n, [(t[a, b], [(a, True), (b, False)]), (t[a, b], [(b, True), (a, False)]), (v[a, b], [(a, True), (a, False), (b, True), (b, False)])])
            total = expm(-1j * time * h.matrix()) @ total
            order[q], order[q + 1] = b, a
    return total


# ------------------------------------------------------------------ circuits of fermionic gates
@dataclass
class FermionCircuit:
    """Gates on fermion modes, as a machine would apply them that computes with fermions instead of qubits.

    ``hop(a, b, angle)`` lets one particle move between any two modes, ``phase(a, angle)`` and ``interact(a, b, angle)`` turn the phase
    of full modes, ``pair(a, b, angle)`` creates and removes pairs. Each gate is exp(-i angle G) with an even generator G, so the
    parity of the number of particles never changes; states with mixed parity are refused.
    """
    modes: int
    gates: list[tuple[str, tuple[int, ...], float]] = field(default_factory=list)

    def __post_init__(self):
        if type(self.modes) is not int or not 1 <= self.modes <= 1000:
            raise ValidationError("the number of modes must be between 1 and 1000")

    def _put(self, name, modes, angle):
        if any(type(m) is not int or not 0 <= m < self.modes for m in modes) or len(set(modes)) != len(modes) or not math.isfinite(angle):
            raise ValidationError("different existing modes and a finite angle are required")
        self.gates.append((name, tuple(modes), float(angle)))
        return self

    def hop(self, a: int, b: int, angle: float) -> "FermionCircuit":
        return self._put("hop", (a, b), angle)

    def phase(self, a: int, angle: float) -> "FermionCircuit":
        return self._put("phase", (a,), angle)

    def interact(self, a: int, b: int, angle: float) -> "FermionCircuit":
        return self._put("interact", (a, b), angle)

    def pair(self, a: int, b: int, angle: float) -> "FermionCircuit":
        return self._put("pair", (a, b), angle)

    def generator(self, gate) -> FermionSum:
        name, m, _ = gate
        n = [(m[0], True), (m[0], False)]
        terms = {"phase": [(1, n)], "interact": [(1, n + [(m[-1], True), (m[-1], False)])],
                 "hop": [(1, [(m[0], True), (m[-1], False)]), (1, [(m[-1], True), (m[0], False)])],
                 "pair": [(1, [(m[0], True), (m[-1], True)]), (1, [(m[-1], False), (m[0], False)])]}[name]
        return FermionSum(self.modes, terms)

    def run(self, full: Sequence[int] = (), *, state=None, max_modes: int = 18) -> np.ndarray:
        """State over all occupations (mode k is bit k), starting from the given full modes or from ``state``."""
        n = self.modes
        if n > max_modes:
            raise ResourceLimitExceeded(f"{n} modes exceed the limit of {max_modes}; circuits without interaction and pairs can use one_body")
        index = np.arange(1 << n)
        ones = np.array([int(i).bit_count() for i in index])
        if state is None:
            if len(set(full)) != len(tuple(full)) or any(type(m) is not int or not 0 <= m < n for m in full):
                raise ValidationError("the full modes must exist and be different")
            v = np.zeros(1 << n, complex)
            v[sum(1 << m for m in full)] = 1
        else:
            v = np.array(state, complex)
            if v.shape != (1 << n,) or abs(np.linalg.norm(v) - 1) > 1e-9:
                raise ValidationError("a normalised state over all occupations is required")
            if min(np.linalg.norm(v[ones % 2 == p]) for p in (0, 1)) > 1e-9:
                raise ValidationError("no state of fermions mixes even and odd numbers of particles")
        for name, m, angle in self.gates:
            bits = [index >> k & 1 for k in m]
            if name == "phase":
                v = v * np.exp(-1j * angle * bits[0])
            elif name == "interact":
                v = v * np.exp(-1j * angle * bits[0] * bits[1])
            else:
                a, b = m
                low, high = min(a, b), max(a, b)
                active = bits[0] != bits[1] if name == "hop" else bits[0] == bits[1]
                between = np.array([(int(i) & ((1 << high) - (1 << low + 1))).bit_count() & 1 for i in index])
                sign = 1 - 2 * between
                if name == "pair" and a > b:
                    sign = -sign  # a+_b acts first, so a+_a also passes the new particle in b
                other = v[index ^ (1 << a | 1 << b)]
                v = np.where(active, math.cos(angle) * v - 1j * math.sin(angle) * sign * other, v)
        return v

    def one_body(self, full: Sequence[int]) -> np.ndarray:
        """Correlations <a+_p a_q> for circuits of hops and phases only, for up to 1000 modes."""
        if any(name not in ("hop", "phase") for name, *_ in self.gates):
            raise ValidationError("interactions and pairs need the full state")
        u = np.eye(self.modes, dtype=complex)[:, list(full)]
        for name, m, angle in self.gates:
            if name == "phase":
                u[m[0]] = u[m[0]] * np.exp(-1j * angle)
            else:
                a, b = u[m[0]].copy(), u[m[1]].copy()
                u[m[0]], u[m[1]] = math.cos(angle) * a - 1j * math.sin(angle) * b, math.cos(angle) * b - 1j * math.sin(angle) * a
        return u.conj() @ u.T

    def to_qubits(self, kind: str = "jordan_wigner") -> CircuitIR:
        """The same gates on qubits. The Pauli words of one gate commute, so nothing is approximated."""
        from .algorithms_a22 import _add
        from .quantum.advanced import pauli_evolution
        rule, c = mapping(kind, self.modes), CircuitIR(self.modes)
        for gate in self.gates:
            for w, v in rule.qubits(self.generator(gate)).terms.items():
                if set(w) != {"I"}:
                    _add(c, pauli_evolution(w, float(gate[2] * v)))
        return c

    def cost(self) -> dict[str, Any]:
        """Two-mode gates on a fermionic machine next to two-qubit gates after each mapping."""
        from .algorithms_a22 import gate_cost
        return {"fermionic_two_mode_gates": sum(len(m) == 2 for _, m, _ in self.gates),
                "qubit_cnots": {kind: gate_cost(self.to_qubits(kind))["cnots"] for kind in MAPPINGS} if self.modes <= 60 else None}


__all__ = ["FermionCircuit", "FermionSum", "MAPPINGS", "QubitMapping", "ladder", "mapping", "mapping_study", "spin_blocks", "swap_network_step", "swap_network_unitary", "two_qubit_reduction"]
