"""CSS and LDPC code families, detector error models, BP+OSD and union-find decoders, and logical-error experiments.

Everything here is classical simulation of stated Pauli noise. Rates come with 95 percent Wilson intervals and
the noise model that produced them; none of them describes a device, and no threshold is universal.

References: Bravyi et al. (arXiv:2308.07915) for bivariate bicycle codes; Panteleev and Kalachev (arXiv:1904.02703)
for generalised bicycle codes and BP+OSD; Roffe et al. (arXiv:2005.07016) for the combination sweep; Delfosse and
Nickerson (arXiv:1709.06218) for union-find; Wang, Harrington, Preskill (quant-ph/0207088) for the threshold fit.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .qec_a7 import binary_matrix
from .qec_a9 import wilson


# ------------------------------------------------------------------ linear algebra over GF(2)
def _pack(matrix) -> list[int]:
    return [int("".join("1" if x else "0" for x in row[::-1]), 2) if len(row) else 0 for row in np.asarray(matrix)]


def _unpack(rows, n: int) -> np.ndarray:
    return np.array([[r >> k & 1 for k in range(n)] for r in rows], np.uint8).reshape(-1, n)


class _Span:
    """Incrementally reduced row space of integer bit rows."""

    def __init__(self, rows=()):
        self.pivots: dict[int, int] = {}
        for r in rows:
            self.add(r)

    def reduce(self, r: int) -> int:
        while r:
            p = r.bit_length() - 1
            if p not in self.pivots:
                return r
            r ^= self.pivots[p]
        return 0

    def add(self, r: int) -> bool:
        r = self.reduce(r)
        if r:
            self.pivots[r.bit_length() - 1] = r
        return bool(r)


def gf2_rank(matrix) -> int:
    return len(_Span(_pack(binary_matrix(matrix))).pivots)


def _kernel(rows: list[int], n: int) -> list[int]:
    pivots: dict[int, int] = {}
    for r in rows:
        for p, v in pivots.items():
            if r >> p & 1:
                r ^= v
        if r:
            p = r.bit_length() - 1
            for k in pivots:
                if pivots[k] >> p & 1:
                    pivots[k] ^= r
            pivots[p] = r
    return [1 << f | sum(1 << p for p, v in pivots.items() if v >> f & 1) for f in range(n) if f not in pivots]


def _inverse(m: np.ndarray) -> np.ndarray:
    k = len(m)
    a = np.concatenate([m % 2, np.eye(k, dtype=np.uint8)], axis=1).astype(np.uint8)
    for c in range(k):
        p = c + int(np.argmax(a[c:, c]))
        if not a[p, c]:
            raise ValidationError("singular matrix over GF(2)")
        a[[c, p]] = a[[p, c]]
        for r in np.flatnonzero(a[:, c]):
            if r != c:
                a[r] ^= a[c]
    return a[:, k:]


# ------------------------------------------------------------------ codes
@dataclass
class CSSCode:
    """Checks ``hx`` (X type) and ``hz`` (Z type) with paired logical operators; ``lx @ lz.T`` is the identity."""
    name: str
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray = None
    lz: np.ndarray = None
    gauge_x: np.ndarray | None = None  # subsystem codes only
    gauge_z: np.ndarray | None = None

    def __post_init__(self):
        self.hx, self.hz = binary_matrix(self.hx), binary_matrix(self.hz)
        if self.hx.shape[1] != self.hz.shape[1] or self.n > 2000:
            raise ValidationError("X and Z checks must act on the same qubits (at most 2000)")
        if ((self.hx.astype(int) @ self.hz.T) % 2).any():
            raise ValidationError("X and Z checks do not commute")
        if self.lx is None:
            xs, zs = _pack(self.hx), _pack(self.hz)
            sx, sz = _Span(xs), _Span(zs)
            lx = [v for v in _kernel(zs, self.n) if sx.add(v)]
            lz = [v for v in _kernel(xs, self.n) if sz.add(v)]
            self.lx, self.lz = _unpack(lx, self.n), _unpack(lz, self.n)
            if len(lx):
                pairing = (self.lx.astype(int) @ self.lz.T % 2).astype(np.uint8)
                self.lz = (_inverse(pairing).T.astype(int) @ self.lz % 2).astype(np.uint8)
        else:
            self.lx, self.lz = binary_matrix(self.lx), binary_matrix(self.lz)
            if ((self.hx.astype(int) @ self.lz.T) % 2).any() or ((self.hz.astype(int) @ self.lx.T) % 2).any() \
                    or ((self.lx.astype(int) @ self.lz.T) % 2 != np.eye(len(self.lx))).any():
                raise ValidationError("logical operators do not match the checks")

    @property
    def n(self) -> int:
        return self.hx.shape[1]

    @property
    def k(self) -> int:
        return len(self.lx)

    def parameters(self) -> dict:
        return {"name": self.name, "n": self.n, "k": self.k, "x_checks": len(self.hx), "z_checks": len(self.hz),
                "largest_check": int(max(self.hx.sum(1).max(), self.hz.sum(1).max())), "gauge_qubits": self.n - gf2_rank(self.hx) - gf2_rank(self.hz) - self.k}


def _powers(size: int, exponents) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    for e in exponents:
        m ^= np.roll(np.eye(size, dtype=np.uint8), int(e), axis=1)
    return m


def bivariate_bicycle(l: int, m: int, a, b) -> CSSCode:
    """Code from two polynomials in x and y; ``a`` and ``b`` list (x power, y power) terms."""
    if not 1 <= l * m <= 400:
        raise ResourceLimitExceeded("bivariate bicycle codes are limited to l*m = 400")

    def poly(terms):
        out = np.zeros((l * m,) * 2, np.uint8)
        for i, j in terms:
            out ^= np.kron(_powers(l, [i]), _powers(m, [j]))
        return out
    pa, pb = poly(a), poly(b)
    return CSSCode(f"bivariate-bicycle-{l}x{m}", np.hstack([pa, pb]), np.hstack([pb.T, pa.T]))


def gross_family(name: str) -> CSSCode:
    """Published bivariate bicycle codes: '72', '90', '108', '144' by block length."""
    cubic = [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]
    table = {"72": (6, 6, *cubic), "90": (15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]),
             "108": (9, 6, *cubic), "144": (12, 6, *cubic)}
    if name not in table:
        raise ValidationError(f"choose from {sorted(table)}")
    return bivariate_bicycle(*table[name])


def conjugate_protograph(rows) -> list:
    """Transpose of a protograph with every circulant inverted."""
    return [[[-e for e in rows[r][c]] for r in range(len(rows))] for c in range(len(rows[0]))]


def lifted_product(size: int, a, b) -> CSSCode:
    """Lifted product of two protographs over circulants of the given size.

    Entries are lists of circulant exponents, with [] for zero. The checks are Hx = [A (x) I | I (x) B] and
    Hz = [I (x) B* | A* (x) I], where * transposes the protograph and inverts its circulants, so a 1x1 pair gives the
    generalised bicycle code [A | B]. Pass ``conjugate_protograph(a)`` as ``b`` for the symmetric construction.
    """
    ma, na, mb, nb = len(a), len(a[0]), len(b), len(b[0])
    if (na * mb + ma * nb) * size > 2000 or (na * nb + ma * mb) * size > 2000:
        raise ResourceLimitExceeded("lifted products are limited to 2000 qubits")
    zero = np.zeros((size, size), np.uint8)
    fa, fb, ta, tb = ([[_powers(size, e) for e in row] for row in m] for m in (a, b, conjugate_protograph(a), conjugate_protograph(b)))
    hx = np.block([[fa[r][c] if j == k else zero for c in range(na) for k in range(mb)] +
                   [fb[j][k] if r == c else zero for c in range(ma) for k in range(nb)] for r in range(ma) for j in range(mb)])
    hz = np.block([[tb[j][k] if r == c else zero for c in range(na) for k in range(mb)] +
                   [ta[r][c] if j == k else zero for c in range(ma) for k in range(nb)] for r in range(na) for j in range(nb)])
    return CSSCode(f"lifted-product-{size}", hx, hz)


def hypergraph_code(h1, h2) -> CSSCode:
    from .qec_a7 import hypergraph_product
    p = hypergraph_product(h1, h2)
    return CSSCode("hypergraph-product", p["hx"], p["hz"])


def color_code(distance: int) -> CSSCode:
    """Triangular 6.6.6 colour code; X and Z checks share the same faces."""
    if distance % 2 == 0 or not 3 <= distance <= 15:
        raise ValidationError("the distance must be odd, 3..15")
    top = 3 * (distance - 1) // 2
    points = [(r, c) for r in range(top + 1) for c in range(r + 1)]
    qubit = {p: k for k, p in enumerate(p for p in points if sum(p) % 3 != 1)}
    rows = []
    for r, c in (p for p in points if sum(p) % 3 == 1):
        row = np.zeros(len(qubit), np.uint8)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            if (r + d[0], c + d[1]) in qubit:
                row[qubit[r + d[0], c + d[1]]] = 1
        rows.append(row)
    everywhere = np.ones((1, len(qubit)), np.uint8)
    return CSSCode(f"color-666-d{distance}", np.array(rows), np.array(rows), everywhere, everywhere)


def rotated_surface(distance: int) -> CSSCode:
    """Rotated surface code from the package's own stabilizer table."""
    from .qec import _parse_pauli_term, surface_code
    return from_stabilizers(surface_code(distance))


def from_stabilizers(code) -> CSSCode:
    from .qec import _parse_pauli_term, get_code
    code = get_code(code) if isinstance(code, str) else code

    def row(terms):
        v = np.zeros(code.n, np.uint8)
        v[[q for _, q in terms]] = 1
        return v
    parsed = [_parse_pauli_term(s) for s in code.stabilizers]
    kinds = [{p for p, _ in s} for s in parsed]
    if any(k not in ({"X"}, {"Z"}) for k in kinds):
        raise FeatureNotAvailableError(f"{code.name} is not a CSS code")
    lx, lz = _parse_pauli_term(code.logical_x), _parse_pauli_term(code.logical_z)
    return CSSCode(code.name, np.array([row(s) for s, k in zip(parsed, kinds) if k == {"X"}]),
                   np.array([row(s) for s, k in zip(parsed, kinds) if k == {"Z"}]), np.array([row(lx)]), np.array([row(lz)]))


def bacon_shor(rows: int, columns: int) -> CSSCode:
    """Subsystem code on a grid. Only two-body gauge operators are measured; stabilizers are their products.

    ``gauge_x`` holds XX pairs along columns and ``gauge_z`` holds ZZ pairs along rows.
    """
    if not 2 <= min(rows, columns) or rows * columns > 400:
        raise ValidationError("the grid needs at least 2x2 and at most 400 qubits")
    grid = np.arange(rows * columns).reshape(rows, columns)

    def mark(*sets):
        out = np.zeros((len(sets), rows * columns), np.uint8)
        for k, s in enumerate(sets):
            out[k, np.ravel(s)] = 1
        return out
    gx = mark(*[(grid[r, c], grid[r + 1, c]) for r in range(rows - 1) for c in range(columns)])
    gz = mark(*[(grid[r, c], grid[r, c + 1]) for r in range(rows) for c in range(columns - 1)])
    hx = mark(*[grid[r:r + 2] for r in range(rows - 1)])
    hz = mark(*[grid[:, c:c + 2] for c in range(columns - 1)])
    return CSSCode(f"bacon-shor-{rows}x{columns}", hx, hz, mark(grid[0]), mark(grid[:, 0]), gx, gz)


def gauge_syndrome(code: CSSCode, gauge_outcomes, kind: str) -> np.ndarray:
    """Stabilizer values as parities of measured two-body gauge outcomes."""
    gauge, checks = (code.gauge_x, code.hx) if kind == "X" else (code.gauge_z, code.hz)
    if gauge is None:
        raise ValidationError(f"{code.name} has no gauge operators")
    outcomes = np.asarray(gauge_outcomes).astype(int) % 2
    if outcomes.shape != (len(gauge),):
        raise ValidationError("one outcome per gauge operator is required")
    use = (gauge.astype(int) @ checks.T == 2).T  # a gauge pair inside a stabilizer's support
    if not np.array_equal(use.astype(int) @ gauge % 2, checks):
        raise ValidationError("stabilizers are not products of the listed gauge operators")
    return (use.astype(int) @ outcomes % 2).astype(np.uint8)


def distance_bound(code: CSSCode, *, trials: int = 200, seed: int = 0) -> dict:
    """Upper bounds on the X and Z distance by random information sets, each with an explicit witness operator."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind, checks, partner in (("X", code.hz, code.lz), ("Z", code.hx, code.lx)):
        space = _unpack(_kernel(_pack(checks), code.n), code.n)
        best, witness = code.n + 1, None
        for _ in range(trials):
            order = rng.permutation(code.n)
            g = space[:, order].copy()
            row = 0
            for c in range(code.n):
                hit = np.flatnonzero(g[row:, c])
                if not len(hit):
                    continue
                g[[row, row + hit[0]]] = g[[row + hit[0], row]]
                others = np.flatnonzero(g[:, c])
                others = others[others != row]
                g[others] ^= g[row]
                row += 1
                if row == len(g):
                    break
            back = np.empty_like(g)
            back[:, order] = g
            logical = ((back.astype(int) @ partner.T) % 2).any(1)
            for r in back[logical]:
                if r.sum() < best:
                    best, witness = int(r.sum()), r
        out[kind] = {"weight": best, "witness": witness}
    return {"upper_bound": min(out["X"]["weight"], out["Z"]["weight"]), **out, "trials": trials, "exact": False}


def certify_distance(code: CSSCode, below: int, *, max_patterns: int = 3_000_000) -> bool:
    """True if no logical operator has weight smaller than ``below`` (exhaustive, meeting in the middle)."""
    half, other = below // 2, (below - 1) // 2
    if sum(math.comb(code.n, w) for w in range(half + 1)) * 2 > max_patterns:
        raise ResourceLimitExceeded("too many error patterns for an exhaustive distance check")
    for checks, partner in ((code.hz, code.lz), (code.hx, code.lx)):
        columns = _pack(np.concatenate([checks, partner]).T)
        syndrome = (1 << len(checks)) - 1
        table: dict[int, dict[int, int]] = {}
        for w in range(half + 1):
            for s in combinations(columns, w):
                v = 0
                for c in s:
                    v ^= c
                table.setdefault(v & syndrome, {}).setdefault(v >> len(checks), w)
        # Two patterns with equal syndrome and different logical action combine into a logical operator.
        for entry in table.values():
            weights = sorted(entry.values())
            if len(weights) > 1 and weights[0] + weights[1] < below:
                return False
    return True


# ------------------------------------------------------------------ detector error models
@dataclass
class DetectorModel:
    """Independent faults with the detectors and observables they flip.

    Each fault is (probability, parts); a part is (detectors, observables). Several parts record a suggested
    decomposition, and the fault's effect is their symmetric difference.
    """
    detectors: int
    observables: int
    faults: list
    coordinates: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.detectors > 50000 or len(self.faults) > 500000:
            raise ResourceLimitExceeded("detector model too large")
        for p, parts in self.faults:
            if not 0 <= p <= 1 or not math.isfinite(p):
                raise ValidationError("fault probability must be in [0, 1]")
            if any(not 0 <= d < self.detectors for part in parts for d in part[0]) or any(not 0 <= o < self.observables for part in parts for o in part[1]):
                raise ValidationError("fault target out of range")

    @staticmethod
    def _effect(parts):
        d, o = set(), set()
        for dets, obs in parts:
            d ^= set(dets); o ^= set(obs)
        return tuple(sorted(d)), tuple(sorted(o))

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(check matrix, observable matrix, probabilities); faults with the same effect are merged."""
        if not hasattr(self, "_arrays"):
            merged: dict = {}
            for p, parts in self.faults:
                key = self._effect(parts)
                q = merged.get(key, 0.0)
                merged[key] = p * (1 - q) + q * (1 - p)
            merged = {k: p for k, p in merged.items() if p > 0 and (k[0] or k[1])}
            h = np.zeros((self.detectors, len(merged)), np.uint8)
            l = np.zeros((self.observables, len(merged)), np.uint8)
            for j, (d, o) in enumerate(merged):
                h[list(d), j] = 1
                l[list(o), j] = 1
            self._arrays = h, l, np.array(list(merged.values()))
        return self._arrays

    def graphlike(self) -> "DetectorModel":
        """Replace decomposed faults by their parts, as matching decoders do; undecomposed hyperedges are refused."""
        faults = []
        for p, parts in self.faults:
            for part in parts:
                if len(part[0]) > 2:
                    raise FeatureNotAvailableError("a fault flips more than two detectors and carries no decomposition")
                faults.append((p, (part,)))
        return DetectorModel(self.detectors, self.observables, faults, dict(self.coordinates))

    def text(self) -> str:
        """Stim detector-error-model text."""
        lines = []
        for p, parts in self.faults:
            body = " ^ ".join(" ".join([f"D{d}" for d in ds] + [f"L{o}" for o in os]) for ds, os in parts)
            lines.append(f"error({p!r}) {body}".rstrip())
        for d in range(self.detectors):
            if d in self.coordinates:
                lines.append(f"detector({', '.join(repr(float(x)) for x in self.coordinates[d])}) D{d}")
        used = {d for _, parts in self.faults for part in parts for d in part[0]} | set(self.coordinates)
        if self.detectors and self.detectors - 1 not in used:
            lines.append(f"detector D{self.detectors - 1}")
        seen = {o for _, parts in self.faults for part in parts for o in part[1]}
        if self.observables and self.observables - 1 not in seen:
            lines.append(f"logical_observable L{self.observables - 1}")
        return "\n".join(lines) + "\n"

    @classmethod
    def parse(cls, text: str, *, max_instructions: int = 500000) -> "DetectorModel":
        """Read Stim detector-error-model text, including repeat blocks, shifts, tags and ``^`` separators."""
        if len(text) > 1 << 26:
            raise ResourceLimitExceeded("detector model text too large")
        lines = [re.sub(r"#.*", "", x).strip() for x in text.splitlines()]
        faults, coordinates = [], {}
        state = {"offset": 0, "shift": (), "detectors": 0, "observables": 0, "count": 0}
        pattern = re.compile(r"(\w+)(?:\[[^\]]*\])?(?:\(([^)]*)\))?(?:\s+(.*))?")

        def shifted(values):
            s = state["shift"]
            return tuple(v + (s[k] if k < len(s) else 0.0) for k, v in enumerate(values))

        def run(start, stop):
            k = start
            while k < stop:
                line = lines[k]
                if not line:
                    k += 1
                    continue
                m = re.fullmatch(r"repeat(?:\[[^\]]*\])?\s+(\d+)\s*\{", line)
                if m:
                    depth, end = 1, k
                    while depth:
                        end += 1
                        if end >= stop:
                            raise ValidationError("unterminated repeat block")
                        depth += lines[end].endswith("{") - (lines[end] == "}")
                    for _ in range(int(m[1])):
                        run(k + 1, end)
                    k = end + 1
                    continue
                state["count"] += 1
                if state["count"] > max_instructions:
                    raise ResourceLimitExceeded("detector model expands to too many instructions")
                m = pattern.fullmatch(line)
                if not m:
                    raise ValidationError(f"cannot read detector model line {k + 1}: {line[:80]!r}")
                name, targets = m[1], (m[3] or "").split()
                try:
                    values = [float(x) for x in m[2].split(",")] if m[2] else []
                    if name == "error":
                        parts, d, o = [], set(), set()
                        for t in targets + ["^"]:
                            if t == "^":
                                parts.append((tuple(sorted(d)), tuple(sorted(o))))
                                d, o = set(), set()
                            elif t[0] == "D":
                                d ^= {int(t[1:]) + state["offset"]}
                            elif t[0] == "L":
                                o ^= {int(t[1:])}
                            else:
                                raise ValueError(t)
                        (p,) = values
                        faults.append((p, tuple(parts)))
                        for ds, os in parts:
                            state["detectors"] = max([state["detectors"], *(x + 1 for x in ds)])
                            state["observables"] = max([state["observables"], *(x + 1 for x in os)])
                    elif name == "detector":
                        for t in targets:
                            if t[0] != "D":
                                raise ValueError(t)
                            index = int(t[1:]) + state["offset"]
                            if values:
                                coordinates[index] = shifted(values)
                            state["detectors"] = max(state["detectors"], index + 1)
                    elif name == "logical_observable":
                        for t in targets:
                            if t[0] != "L":
                                raise ValueError(t)
                            state["observables"] = max(state["observables"], int(t[1:]) + 1)
                    elif name == "shift_detectors":
                        state["offset"] += int(targets[0]) if targets else 0
                        size = max(len(values), len(state["shift"]))
                        old = state["shift"] + (0.0,) * (size - len(state["shift"]))
                        state["shift"] = tuple(a + (values[i] if i < len(values) else 0.0) for i, a in enumerate(old))
                    else:
                        raise ValidationError(f"unsupported detector model instruction {name!r}")
                except (ValueError, IndexError) as exc:
                    if isinstance(exc, ValidationError):
                        raise
                    raise ValidationError(f"cannot read detector model line {k + 1}: {line[:80]!r}") from exc
                k += 1
        run(0, len(lines))
        return cls(state["detectors"], state["observables"], faults, coordinates)


def code_capacity_model(code: CSSCode, p: float, *, errors: str = "X") -> DetectorModel:
    """One round of independent X or Z errors with perfect checks."""
    checks, logical = (code.hz, code.lz) if errors == "X" else (code.hx, code.lx)
    return DetectorModel(len(checks), len(logical), [(p, ((tuple(np.flatnonzero(checks[:, q]).tolist()), tuple(np.flatnonzero(logical[:, q]).tolist())),))
                                                     for q in range(code.n)])


def phenomenological_model(code: CSSCode, rounds: int, p: float, q: float, *, errors: str = "X") -> DetectorModel:
    """``rounds`` noisy check rounds (data rate p, readout rate q) followed by one perfect round."""
    checks, logical = (code.hz, code.lz) if errors == "X" else (code.hx, code.lx)
    m, faults = len(checks), []
    for t in range(rounds + 1):
        for j in range(code.n):
            faults.append((p, ((tuple((np.flatnonzero(checks[:, j]) + t * m).tolist()), tuple(np.flatnonzero(logical[:, j]).tolist())),)))
        if t < rounds:
            faults += [(q, (((i + t * m, i + (t + 1) * m), ()),)) for i in range(m)]
    return DetectorModel(m * (rounds + 1), len(logical), faults, {i + t * m: (float(i), float(t)) for t in range(rounds + 1) for i in range(m)})


def depolarizing_model(code: CSSCode, p: float) -> DetectorModel:
    """X, Y and Z errors with probability p/3 each. Detectors list Z checks then X checks; Y flips both kinds.

    The three outcomes are treated as independent faults, which matches depolarizing noise to first order in p.
    """
    faults, m, k = [], len(code.hz), code.k
    for q in range(code.n):
        x = np.flatnonzero(code.hz[:, q]).tolist(), np.flatnonzero(code.lz[:, q]).tolist()
        z = (np.flatnonzero(code.hx[:, q]) + m).tolist(), (np.flatnonzero(code.lx[:, q]) + k).tolist()
        faults += [(p / 3, ((tuple(x[0]), tuple(x[1])),)), (p / 3, ((tuple(z[0]), tuple(z[1])),)),
                   (p / 3, ((tuple(x[0]), tuple(x[1])), (tuple(z[0]), tuple(z[1]))))]
    return DetectorModel(m + len(code.hx), 2 * k, faults)


# ------------------------------------------------------------------ decoders
def _reliabilities(p):
    if (p >= 0.5).any():
        raise ValidationError("decoders need fault probabilities below one half")
    return np.log((1 - p) / p)


class OSDDecoder:
    """Sum-product belief propagation, then ordered-statistics decoding with a combination sweep.

    ``sweep`` is the number of least reliable columns tried in pairs; every single column is always tried.
    ``sweep=0`` is order-zero OSD. Belief propagation can settle on a valid but needlessly heavy correction when
    checks overlap; with ``polish`` such answers are compared with the OSD answer and the lighter one is used.

    This is a heuristic: it always returns a correction that matches the syndrome, but not always the lightest one.
    On the distance-7 colour code the defaults miss about 0.5 percent of three-qubit errors.
    """

    def __init__(self, model: DetectorModel, *, iterations: int = 30, sweep: int = 10, polish: bool = True):
        self.h, self.l, p = model.arrays()
        if self.h.size > 40_000_000 or not 1 <= iterations <= 1000 or not 0 <= sweep <= 60:
            raise ResourceLimitExceeded("decoder limits exceeded")
        self.weights, self.iterations, self.sweep = _reliabilities(p), iterations, sweep
        self.row, self.col = np.nonzero(self.h)
        self.columns = _pack(self.h.T)
        self.name = f"bp{iterations}+osd-cs{sweep}"
        self.osd_calls = 0
        self.polish = polish
        self.degree = int(self.h.sum(0).max(initial=1))

    def _propagate(self, s):
        prior, m, n = self.weights, *self.h.shape
        q = prior[self.col]
        sign = 1 - 2 * s.astype(float)
        for _ in range(self.iterations):
            t = np.tanh(np.clip(np.abs(q), 1e-9, 40) / 2)
            logs = np.log(t)
            total = np.bincount(self.row, logs, m)
            parity = np.bincount(self.row, q < 0, m) % 2
            size = 2 * np.arctanh(np.minimum(np.exp(total[self.row] - logs), 1 - 1e-15))
            r = sign[self.row] * (1 - 2 * ((parity[self.row] + (q < 0)) % 2)) * size
            belief = prior + np.bincount(self.col, r, n)
            guess = belief < 0
            if np.array_equal(self.h[:, guess].sum(1) % 2, s):
                return guess.astype(np.uint8), belief, True
            q = belief[self.col] - r
        return guess.astype(np.uint8), belief, False

    def _statistics(self, s, belief):
        """Solve on the most likely independent columns, then improve by flipping the remaining ones."""
        order = np.argsort(belief, kind="stable")
        m, n = self.h.shape
        rows = [0] * m
        for position, j in enumerate(order):
            c, i = self.columns[j], 0
            while c:
                low = c & -c
                rows[low.bit_length() - 1] |= 1 << position
                c ^= low
        rhs = 1 << n
        rows = [r | rhs if b else r for r, b in zip(rows, s)]
        pivots, rank = [], 0
        for position in range(n):
            bit = 1 << position
            hit = next((i for i in range(rank, m) if rows[i] & bit), None)
            if hit is None:
                continue
            rows[rank], rows[hit] = rows[hit], rows[rank]
            v = rows[rank]
            for i in range(m):
                if i != rank and rows[i] & bit:
                    rows[i] ^= v
            pivots.append(position)
            rank += 1
            if rank == m:
                break
        if any(r & rhs for r in rows[rank:]):
            return None
        table = _unpack(rows[:rank], n + 1)
        base, w = table[:, n].astype(bool), self.weights[order]
        chosen = set(pivots)
        free = [k for k in range(n) if k not in chosen]
        pivot_w = w[pivots]
        best, flips = float(pivot_w[base].sum()), ()
        if free and self.sweep:
            t = table[:, free].astype(bool)
            single = (pivot_w[:, None] * (t ^ base[:, None])).sum(0) + w[free]
            k = int(np.argmin(single))
            if single[k] < best - 1e-12:
                best, flips = float(single[k]), (k,)
            pairs = list(combinations(range(min(self.sweep, len(free))), 2))
            if pairs:
                a, b = np.array(pairs).T
                double = (pivot_w[:, None] * (t[:, a] ^ t[:, b] ^ base[:, None])).sum(0) + w[free][a] + w[free][b]
                k = int(np.argmin(double))
                if double[k] < best - 1e-12:
                    best, flips = float(double[k]), pairs[k]
            for f in flips:
                base = base ^ t[:, f]
        out = np.zeros(n, np.uint8)
        out[order[np.array(pivots, int)[base]]] = 1
        out[order[[free[f] for f in flips]] if flips else []] = 1
        return out

    def decode(self, syndrome) -> np.ndarray | None:
        s = np.asarray(syndrome).astype(np.uint8)
        if not s.any():
            return np.zeros(self.h.shape[1], np.uint8)
        guess, belief, done = self._propagate(s)
        cost = float(self.weights[guess.astype(bool)].sum())
        # No correction can cost less than the cheapest fault times the fewest faults that touch every defect.
        floor = float(self.weights.min()) * -(-int(s.sum()) // self.degree)
        if done and (not self.polish or cost <= floor + 1e-9):
            return guess
        self.osd_calls += 1
        better = self._statistics(s, belief)
        return guess if done and (better is None or cost <= self.weights[better.astype(bool)].sum()) else better


class UnionFindDecoder:
    """Weighted-growth union-find with peeling, for faults that flip one or two detectors.

    At each step the clusters with the fewest open edges grow together, by at most half of the shortest edge
    and never past the point where an edge fills. Growing them one at
    a time in a fixed order lets one cluster run ahead of its equals, which raises the logical error rate noticeably.
    """

    def __init__(self, model: DetectorModel, *, weighted: bool = True):
        self.h, self.l, p = model.arrays()
        weights = _reliabilities(p)
        if (self.h.sum(0) > 2).any():
            raise FeatureNotAvailableError("union-find needs faults on at most two detectors; use graphlike() or BP+OSD")
        self.boundary = len(self.h)
        best: dict = {}
        for j in range(self.h.shape[1]):
            ends = np.flatnonzero(self.h[:, j]).tolist()
            if ends:
                key = (ends[0], ends[1] if len(ends) == 2 else self.boundary)
                if key not in best or p[j] > p[best[key]]:
                    best[key] = j
        self.edges = [(a, b, j, float(weights[j]) if weighted else 1.0) for (a, b), j in best.items()]
        self.near = [[] for _ in range(self.boundary + 1)]
        for e, (a, b, _, _) in enumerate(self.edges):
            self.near[a].append(e); self.near[b].append(e)
        self.unit = min((e[3] for e in self.edges), default=1.0)
        self.name = "union-find"

    def decode(self, syndrome) -> np.ndarray | None:
        out = np.zeros(self.h.shape[1], np.uint8)
        defects = np.flatnonzero(syndrome).tolist()
        if not defects:
            return out
        parent = list(range(self.boundary + 1))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        members = {v: [v] for v in range(self.boundary + 1)}
        odd = [False] * (self.boundary + 1)
        for d in defects:
            odd[d] = True
        grown = [0.0] * len(self.edges)
        done = [False] * len(self.edges)
        # Only edges that merged two clusters are kept: they form a forest in which defects that met first stay paired,
        # and each cluster reaches the boundary through at most one edge.
        forest: dict[int, list[int]] = {}
        active = set(defects)
        while active:
            options = [[e for v in members[root] for e in self.near[v] if not done[e]] for root in active]
            low = min((len(x) for x in options if x), default=0)
            rate: dict[int, int] = {}  # an edge reached from both ends fills twice as fast
            for x in options:
                if len(x) == low:
                    for e in x:
                        rate[e] = rate.get(e, 0) + 1
            if not rate:
                return None  # an odd cluster has nowhere to grow
            step = min(self.unit / 2, min((self.edges[e][3] - grown[e]) / k for e, k in rate.items()))
            full = []
            for e, k in rate.items():
                grown[e] += k * step
                if grown[e] >= self.edges[e][3] - 1e-9:
                    done[e] = True
                    full.append(e)
            for e in full:
                a, b = find(self.edges[e][0]), find(self.edges[e][1])
                if a != b:
                    for v in self.edges[e][:2]:
                        forest.setdefault(v, []).append(e)
                    if len(members[a]) < len(members[b]):
                        a, b = b, a
                    parent[b] = a
                    members[a] += members.pop(b)
                    odd[a] ^= odd[b]
            free = find(self.boundary)
            active = {r for r in map(find, active) if odd[r] and r != free}
        flagged = set(defects)
        seen = [False] * (self.boundary + 1)
        for start in [self.boundary] + defects:  # trees touching the boundary are rooted there
            if seen[start]:
                continue
            seen[start] = True
            tree = [(start, None, None)]
            for v, _, _ in tree:
                for e in forest.get(v, ()):
                    u = self.edges[e][0] + self.edges[e][1] - v
                    if not seen[u]:
                        seen[u] = True
                        tree.append((u, v, e))
            for v, up, e in reversed(tree[1:]):
                if v in flagged:
                    flagged.discard(v)
                    out[self.edges[e][2]] ^= 1
                    if up != self.boundary:
                        flagged ^= {up}
        return out


def logical_error_rate(model: DetectorModel, decoder, *, shots: int = 1000, seed: int = 0) -> dict:
    """Sample faults, decode each shot and count wrong logical outcomes; a missing or invalid correction is a failure."""
    if not 1 <= shots <= 10_000_000:
        raise ResourceLimitExceeded("shot budget")
    h, l, p = model.arrays()
    rng = np.random.default_rng(seed)
    wrong = invalid = 0
    times = []
    for first in range(0, shots, 1000):
        faults = rng.random((min(1000, shots - first), len(p))) < p
        syndromes, truth = faults.astype(np.int64) @ h.T % 2, faults.astype(np.int64) @ l.T % 2
        for s, t in zip(syndromes, truth):
            start = time.perf_counter()
            c = decoder.decode(s)
            times.append(time.perf_counter() - start)
            if c is None or ((h[:, c.astype(bool)].sum(1) % 2) != s).any():
                invalid += 1
                wrong += 1
            else:
                wrong += bool(((l[:, c.astype(bool)].sum(1) % 2) != t).any())
    return {"logical_errors": wrong, "shots": shots, "logical_error_rate": wrong / shots, "interval95": wilson(wrong, shots),
            "invalid_corrections": invalid, "median_latency_seconds": float(np.median(times)), "p99_latency_seconds": float(np.quantile(times, 0.99)),
            "decoder": getattr(decoder, "name", type(decoder).__name__), "faults": len(p), "detectors": len(h), "seed": seed}


def corrects_all(model: DetectorModel, decoder, weight: int) -> bool:
    """Exhaustive check that every set of at most ``weight`` faults is corrected."""
    h, l, p = model.arrays()
    if math.comb(len(p), weight) > 200_000:
        raise ResourceLimitExceeded("too many fault sets to enumerate")
    for w in range(1, weight + 1):
        for s in combinations(range(len(p)), w):
            c = decoder.decode(h[:, s].sum(1) % 2)
            if c is None or ((h[:, c.astype(bool)].sum(1) + h[:, s].sum(1)) % 2).any() or ((l[:, c.astype(bool)].sum(1) + l[:, s].sum(1)) % 2).any():
                return False
    return True


def correlated_comparison(code: CSSCode, p: float, *, shots: int = 1000, seed: int = 0, iterations: int = 30, sweep: int = 10) -> dict:
    """Decode the same depolarizing samples jointly (using X-Z correlation from Y errors) and as two separate problems."""
    joint_model = depolarizing_model(code, p)
    joint = OSDDecoder(joint_model, iterations=iterations, sweep=sweep)
    parts = [OSDDecoder(code_capacity_model(code, 2 * p / 3, errors=e), iterations=iterations, sweep=sweep) for e in "XZ"]
    rng = np.random.default_rng(seed)
    draw = rng.random((shots, code.n))
    x, z = (draw < 2 * p / 3).astype(int), ((draw >= p / 3) & (draw < p)).astype(int)
    failures = {"joint": 0, "separate": 0}
    only = [0, 0]
    for ex, ez in zip(x, z):
        sx, sz = code.hz @ ex % 2, code.hx @ ez % 2
        truth = np.concatenate([code.lz @ ex % 2, code.lx @ ez % 2])
        c = joint.decode(np.concatenate([sx, sz]))
        a = c is None or bool(((joint.l[:, c.astype(bool)].sum(1) % 2) != truth).any())
        halves = [d.decode(s) for d, s in zip(parts, (sx, sz))]
        b = any(c is None for c in halves) or bool((np.concatenate([d.l[:, c.astype(bool)].sum(1) % 2 for d, c in zip(parts, halves)]) != truth).any())
        failures["joint"] += a; failures["separate"] += b
        only[0] += a and not b; only[1] += b and not a
    return {k: {"logical_errors": v, "logical_error_rate": v / shots, "interval95": wilson(v, shots)} for k, v in failures.items()} | {
        "only_joint_failed": only[0], "only_separate_failed": only[1], "shots": shots, "physical_error": p, "seed": seed,
        "noise": "independent single-qubit depolarizing errors, perfect checks"}


def threshold_experiment(distances=(3, 5, 7), rates=(0.07, 0.085, 0.1, 0.115, 0.13), *, family=rotated_surface, noise: str = "code-capacity",
                         decoder=UnionFindDecoder, shots: int = 2000, seed: int = 0, bootstrap: int = 100) -> dict:
    """Logical error table and a finite-size-scaling fit p_L = A + B x + C x^2 with x = (p - p_c) d^(1/nu).

    ``threshold_interval95`` is a parametric bootstrap over the binomial counts. It covers sampling error only,
    not the bias from small distances: union-find on surface-code patches of distance 3 to 7 gives about 0.08 for bit
    flips, while the toric code at distance 8 to 16 gives 0.0995, against the published 0.099.
    """
    from scipy.optimize import least_squares
    if noise not in {"code-capacity", "phenomenological"} or len(distances) < 2 or len(rates) < 3:
        raise ValidationError("need a known noise model, two distances and three rates")
    rows = []
    for d in distances:
        code = family(d)
        for p in rates:
            model = code_capacity_model(code, p) if noise == "code-capacity" else phenomenological_model(code, d, p, p)
            r = logical_error_rate(model, decoder(model), shots=shots, seed=seed + 1000 * d + round(1e5 * p))
            rows.append({"distance": d, "physical_error": p, **{k: r[k] for k in ("logical_errors", "logical_error_rate", "interval95", "median_latency_seconds")}})
    d = np.array([r["distance"] for r in rows], float)
    p = np.array([r["physical_error"] for r in rows])
    y = np.array([r["logical_error_rate"] for r in rows])

    def fit(values):
        error = np.sqrt(np.maximum(values * (1 - values), 1 / shots) / shots)

        def miss(t):
            x = (p - t[0]) * d ** (1 / t[1])
            return (t[2] + t[3] * x + t[4] * x ** 2 - values) / error
        return least_squares(miss, [np.median(p), 1.5, values.mean(), 1.0, 0.0], bounds=([min(p) * 0.5, 0.5, 0, 0, -np.inf], [max(p) * 1.5, 4, 1, np.inf, np.inf]))
    best = fit(y)
    rng = np.random.default_rng(seed)
    samples = [fit(rng.binomial(shots, y) / shots).x[0] for _ in range(bootstrap)]
    return {"rows": rows, "threshold": float(best.x[0]), "threshold_interval95": tuple(float(v) for v in np.quantile(samples, [0.025, 0.975])),
            "nu": float(best.x[1]), "reduced_chi2": float(2 * best.cost / max(1, len(rows) - 5)), "noise": noise, "shots_per_point": shots,
            "decoder": decoder.__name__, "seed": seed,
            "scope": "Applies to this code family, noise model, decoder and these distances only; not a universal threshold."}


# ------------------------------------------------------------------ magic states
def distill_15_to_1(p: float) -> dict:
    """Exact output error and acceptance of the 15-to-1 protocol for independent Z errors on ideal Clifford circuits."""
    if not 0 <= p <= 0.5:
        raise ValidationError("input error must be in [0, 0.5]")
    u = 1 - 2 * p
    accept = (1 + 15 * u ** 8) / 16
    return {"input_error": p, "accept": accept, "output_error": (1 - 15 * u ** 7 + 15 * u ** 8 - u ** 15) / (2 * (1 + 15 * u ** 8)),
            "leading_order": 35 * p ** 3, "regime": "independent Z errors on the 15 inputs, perfect Clifford gates and measurements"}


def _reed_muller_checks() -> np.ndarray:
    return np.array([[(j >> k) & 1 for j in range(1, 16)] for k in range(4)], np.uint8)


def distill_enumeration(p: float) -> dict:
    """The same quantities by summing over all 2^15 error patterns of the punctured Reed-Muller code."""
    index = np.arange(1 << 15)
    bits = (index[:, None] >> np.arange(15) & 1).astype(np.uint8)
    good = ~((bits.astype(int) @ _reed_muller_checks().T) % 2).any(1)
    weight = bits.sum(1, dtype=np.int64)
    odd = weight % 2 == 1
    chance = p ** weight * (1 - p) ** (15 - weight)
    accept = float(chance[good].sum())
    counts = np.bincount(weight[good & odd], minlength=16)
    return {"accept": accept, "output_error": float(chance[good & odd].sum()) / accept, "harmful_patterns_by_weight": counts.tolist(),
            "undetected_patterns_by_weight": np.bincount(weight[good], minlength=16).tolist()}


def distill_simulation(p: float, *, shots: int = 100000, seed: int = 0) -> dict:
    """Monte Carlo run of one round, with Wilson intervals on acceptance and output error."""
    if not 1 <= shots <= 5_000_000:
        raise ResourceLimitExceeded("shot budget")
    rng = np.random.default_rng(seed)
    accepted = bad = 0
    for first in range(0, shots, 100000):
        e = rng.random((min(100000, shots - first), 15)) < p
        ok = ~((e.astype(int) @ _reed_muller_checks().T) % 2).any(1)
        accepted += int(ok.sum())
        bad += int((e[ok].sum(1) % 2).sum())
    return {"shots": shots, "accepted": accepted, "accept_interval95": wilson(accepted, shots), "output_errors": bad,
            "output_error_interval95": wilson(bad, accepted) if accepted else None, "seed": seed}


def magic_state_plan(t_count: int, *, physical_error: float = 1e-3, injected_error: float | None = None, failure_budget: float = 0.01,
                     runtime_cycles: int | None = None, cycle_seconds: float = 1e-6, threshold: float = 1e-2, prefactor: float = 0.1) -> dict:
    """Rounds, code distances, factory footprint and count needed to supply ``t_count`` T states.

    Model: 15-to-1 rounds; surface-code failure prefactor*(p/threshold)^((d+1)/2) per logical qubit per cycle;
    2d^2 physical qubits per logical qubit; 16 logical qubits and 6d cycles per round (about one Clifford layer per d
    cycles). These are planning assumptions, not measurements, and other factory layouts are smaller.
    """
    injected = physical_error if injected_error is None else injected_error
    if type(t_count) is not int or not 1 <= t_count <= 10 ** 15 or not 0 < physical_error < threshold or not 0 < injected < 0.1 or not 0 < failure_budget < 1:
        raise ValidationError("need a positive T count, physical error below threshold, injected error below 0.1 and a budget in (0, 1)")
    target = failure_budget / t_count
    levels, error = [], injected
    while error > target:
        if len(levels) == 5:
            raise ResourceLimitExceeded("target not reached within five rounds")
        r = distill_15_to_1(error)
        # Let the encoded Clifford circuit add no more than the distillation error itself.
        allowance, d = max(r["output_error"], target / 2), 3
        while 16 * 6 * d * prefactor * (physical_error / threshold) ** ((d + 1) / 2) > allowance:
            d += 2
            if d > 101:
                raise ResourceLimitExceeded("code distance above 101; physical error is too close to threshold")
        clifford = 16 * 6 * d * prefactor * (physical_error / threshold) ** ((d + 1) / 2)
        levels.append({"input_error": error, "output_error": r["output_error"] + clifford, "accept": r["accept"], "distance": d, "cycles": 6 * d})
        if levels[-1]["output_error"] >= error:
            raise ResourceLimitExceeded("distillation does not improve this input")
        error = levels[-1]["output_error"]
    qubits, inputs, units = 0, 1.0, 1
    for k in range(len(levels) - 1, -1, -1):  # enough units of each round to keep the round above it busy
        level = levels[k]
        level["units"] = units
        qubits += units * 16 * 2 * level["distance"] ** 2
        inputs *= 15 / level["accept"]
        if k:
            units = math.ceil(units * 15 / level["cycles"] * levels[k - 1]["cycles"] / levels[k - 1]["accept"])
    cycles = levels[-1]["cycles"] / levels[-1]["accept"] if levels else 0.0
    copies = 1 if runtime_cycles is None else max(1, math.ceil(t_count * cycles / runtime_cycles))
    return {"t_count": t_count, "target_error_per_state": target, "output_error": error, "rounds": levels, "raw_states_per_output": inputs if levels else 1.0,
            "cycles_per_output": cycles, "physical_qubits_per_factory": int(qubits), "factories": copies, "physical_qubits": int(qubits) * copies,
            "seconds": t_count * cycles / copies * cycle_seconds, "assumptions": magic_state_plan.__doc__.split("Model: ")[1].strip()}


# ------------------------------------------------------------------ hook errors and flag circuits
def hook_analysis(code: CSSCode, check: int, order=None, *, kind: str = "X") -> dict:
    """Data errors left by one ancilla fault part-way through a check, for a given order of the CNOT gates.

    ``faults_to_logical`` is one plus the fewest extra data errors that complete a logical operator. If it is below
    the code distance, this gate order lowers the distance of the circuit.
    """
    checks, logical, partner = (code.hx, code.lx, code.hz) if kind == "X" else (code.hz, code.lz, code.hx)
    support = np.flatnonzero(checks[check]).tolist()
    order = support if order is None else [int(q) for q in order]
    if sorted(order) != support:
        raise ValidationError("the order must list the check's own data qubits once each")
    span = _Span(_pack(checks))
    dual = _pack(code.lz if kind == "X" else code.lx)
    closed = _pack(partner)
    rows = []
    for cut in range(1, len(order)):
        residual = sum(1 << q for q in order[cut:])
        flipped = residual ^ sum(1 << q for q in support)
        smallest = min(bin(residual).count("1"), bin(flipped).count("1"))
        rows.append({"after_gate": cut, "data_error": order[cut:] if bin(residual).count("1") <= bin(flipped).count("1") else order[:cut],
                     "weight": smallest, "faults_to_logical": 1 + _completion(residual, code.n, closed, dual)})
    return {"check": check, "kind": kind, "order": order, "faults": rows, "largest_weight": max(r["weight"] for r in rows),
            "faults_to_logical": min(r["faults_to_logical"] for r in rows), "stabilizer_rank": len(span.pivots)}


def _completion(residual, n, checks, dual, limit: int = 6) -> int:
    odd = lambda a, b: bin(a & b).count("1") & 1
    columns = [sum(odd(1 << q, c) << i for i, c in enumerate(checks + dual)) for q in range(n)]
    target = sum(odd(residual, c) << i for i, c in enumerate(checks + dual))
    low = (1 << len(checks)) - 1
    for w in range(limit + 1):
        if math.comb(n, w) > 500_000:
            raise ResourceLimitExceeded("code too large for the exhaustive hook search")
        for s in combinations(columns, w):
            v = target
            for c in s:
                v ^= c
            if not v & low and v >> len(checks):
                return w
    raise ResourceLimitExceeded("no logical completion within the search limit")


class FlagProtocol:
    """Steane-code error correction with one syndrome ancilla and, optionally, one flag qubit per check.

    Checks run in turn. The first non-trivial syndrome or flag stops the sequence, all checks are then measured without
    flags, and the correction uses the table belonging to the flag that fired (Chao and Reichardt, arXiv:1705.02329).
    Faults follow every preparation, CNOT and measurement; idle locations are noiseless.
    """
    CHECKS = ((3, 4, 5, 6), (1, 2, 5, 6), (0, 2, 4, 6))

    def __init__(self, *, flagged: bool = True):
        self.flagged = flagged
        self.supports = [("X", s) for s in self.CHECKS] + [("Z", s) for s in self.CHECKS]
        self.programs = {(k, f): self._program(*self.supports[k], f) for k in range(6) for f in (False, True)}
        self.tables = {k: self._flag_table(k) for k in range(6)} if flagged else {}

    @staticmethod
    def _program(kind, data, flag):
        a, f = 7, 8
        plus, zero = (a, f) if kind == "X" else (f, a)
        gate = (lambda q: ("CX", a, q)) if kind == "X" else (lambda q: ("CX", q, a))
        link = ("CX", a, f) if kind == "X" else ("CX", f, a)
        ops = [("P+", a) if kind == "X" else ("P0", a)]
        if flag:
            ops.append(("P0", f) if kind == "X" else ("P+", f))
        ops.append(gate(data[0]))
        if flag:
            ops.append(link)
        ops += [gate(data[1]), gate(data[2])]
        if flag:
            ops.append(link)
        ops += [gate(data[3]), ("MX", a) if kind == "X" else ("MZ", a)]
        if flag:
            ops.append(("MZ", f) if kind == "X" else ("MX", f))
        return ops

    @staticmethod
    def _choices(op):
        if op[0] == "CX":
            return [(p, q) for p in range(4) for q in range(4) if p or q]
        return [1] if op[0] in {"P0", "MZ"} else [2]  # bit 0 is an X error, bit 1 is a Z error

    def _measure(self, frame, program, draw):
        x, z = frame
        results = []
        for op in program:
            name = op[0]
            if name[0] == "P":
                x &= ~(1 << op[1]); z &= ~(1 << op[1])
            elif name == "CX":
                x ^= (x >> op[1] & 1) << op[2]
                z ^= (z >> op[2] & 1) << op[1]
            fault = draw(op)
            if fault is not None:
                for q, e in zip(op[1:], fault if name == "CX" else (fault,)):
                    x ^= (e & 1) << q; z ^= (e >> 1) << q
            if name[0] == "M":
                results.append((x if name == "MZ" else z) >> op[1] & 1)
        frame[:] = x & 127, z & 127
        return results

    @classmethod
    def _syndrome(cls, error):
        return tuple(sum(error >> q & 1 for q in s) & 1 for s in cls.CHECKS)

    @classmethod
    def _smallest(cls, syndrome):
        # The three checks read out the position of a single error in binary.
        position = syndrome[0] * 4 + syndrome[1] * 2 + syndrome[2]
        return 1 << (position - 1) if position else 0

    def _flag_table(self, k):
        table = {}
        program = self.programs[k, True]
        for place, op in enumerate(program):
            for fault in self._choices(op):
                step = iter(range(len(program)))
                frame = [0, 0]
                _, flag = self._measure(frame, program, lambda o: fault if next(step) == place else None)
                if flag:
                    key = self._syndrome(frame[1]) + self._syndrome(frame[0])
                    old = table.setdefault(key, tuple(frame))
                    if self._harmful(old[0] ^ frame[0], old[1] ^ frame[1]):
                        raise ValidationError("two single faults with the same flag and syndrome need different corrections")
        return table

    @classmethod
    def _harmful(cls, x, z):
        """True if the error, after ideal minimum-weight correction, is a logical operator."""
        return any(bin(e ^ cls._smallest(cls._syndrome(e))).count("1") & 1 for e in (x, z))

    def run(self, draw) -> bool:
        """One round with faults chosen by ``draw(op)``; returns True on a logical error."""
        frame = [0, 0]
        for k in range(6):
            result = self._measure(frame, self.programs[k, self.flagged], draw)
            if any(result):
                syndrome = tuple(self._measure(frame, self.programs[j, False], draw)[0] for j in range(6))
                fix = self.tables[k].get(syndrome) if self.flagged and result[1] else None
                if fix is None:  # X-type checks see Z errors, and the other way round
                    fix = self._smallest(syndrome[3:]), self._smallest(syndrome[:3])
                frame[0] ^= fix[0]; frame[1] ^= fix[1]
                break
        return self._harmful(*frame)

    def single_faults(self) -> dict:
        """Try every single fault on the fault-free path."""
        path = [op for k in range(6) for op in self.programs[k, self.flagged]]
        bad = []
        for place, op in enumerate(path):
            for fault in self._choices(op):
                step = iter(range(10 ** 6))
                if self.run(lambda o: fault if next(step) == place else None):
                    bad.append((place, op, fault))
        return {"locations": len(path), "faults_tried": sum(len(self._choices(op)) for op in path), "harmful": bad, "fault_tolerant": not bad}

    def experiment(self, p: float, *, shots: int = 20000, seed: int = 0) -> dict:
        import random
        if not 0 <= p <= 0.2 or not 1 <= shots <= 5_000_000:
            raise ResourceLimitExceeded("error rate at most 0.2 and at most 5 million shots")
        rng = random.Random(seed)
        draw = lambda op: rng.choice(self._choices(op)) if rng.random() < p else None
        wrong = sum(self.run(draw) for _ in range(shots))
        return {"physical_error": p, "logical_errors": wrong, "shots": shots, "logical_error_rate": wrong / shots, "interval95": wilson(wrong, shots),
                "flagged": self.flagged, "seed": seed, "noise": "depolarizing after CNOT, flips on preparation and measurement, noiseless idling"}


__all__ = ["gf2_rank", "CSSCode", "bivariate_bicycle", "gross_family", "conjugate_protograph", "lifted_product", "hypergraph_code", "color_code", "rotated_surface",
           "from_stabilizers", "bacon_shor", "gauge_syndrome", "distance_bound", "certify_distance", "DetectorModel", "code_capacity_model",
           "phenomenological_model", "depolarizing_model", "OSDDecoder", "UnionFindDecoder", "logical_error_rate", "corrects_all",
           "correlated_comparison", "threshold_experiment", "distill_15_to_1", "distill_enumeration", "distill_simulation", "magic_state_plan",
           "hook_analysis", "FlagProtocol"]
