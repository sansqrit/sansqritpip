"""Experiments with error correction: which results must agree, and which fault changes them.

    e = Experiment(3)                        # two checks on three qubits
    e.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
    for _ in range(3):
        e.noise1(range(3), 0.01)
        e.measure(["Z0 Z1", "Z1 Z2"], flip=0.01)
    e.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
    e.model()                                # a DetectorModel for the decoders of qec_a22

You write gates, measurements of Pauli products and noise. The relations between results are found by following the stabilizers of the state, so a
wrong schedule does not give wrong rates silently: a relation that does not hold cannot appear, and a logical value that was destroyed is an error.
Only Clifford gates, Pauli measurements and Pauli noise.
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .qec_a22 import DetectorModel, OSDDecoder, UnionFindDecoder


# ------------------------------------------------------------------ Pauli words as integers
def pauli(word: Any) -> tuple[int, int, int]:
    """``"X0 Z3"``, ``{0: "X", 3: "Z"}`` or (x, z, phase) as integers (x, z, phase): the operator i^phase X^x Z^z."""
    if isinstance(word, tuple) and len(word) == 3 and all(isinstance(k, int) for k in word):
        return word
    if isinstance(word, str):
        sign, text = (2, word.strip()[1:]) if word.strip().startswith("-") else (0, word)
        parts = text.replace("*", " ").split()
        if not parts or any(not re.fullmatch(r"[XYZ]\d+", p) for p in parts) or len({p[1:] for p in parts}) < len(parts):
            raise ValidationError(f"not a Pauli word: {word!r}; write for example 'X0 Z3'")
        pairs = [(int(p[1:]), p[0]) for p in parts]
    elif isinstance(word, Mapping):
        sign, pairs = 0, list(word.items())
    else:
        raise ValidationError("a Pauli word is a text or a dictionary")
    x = z = 0
    for q, letter in pairs:
        if letter not in ("X", "Y", "Z") or q < 0:
            raise ValidationError("Pauli letters are X, Y and Z")
        x |= (letter in "XY") << q
        z |= (letter in "YZ") << q
    return x, z, (sign + (x & z).bit_count()) % 4


def product(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * (a[1] & b[0]).bit_count()) % 4


def commute(a: Sequence[int], b: Sequence[int]) -> bool:
    return not ((a[0] & b[1]).bit_count() + (a[1] & b[0]).bit_count()) & 1


def word_text(p: Sequence[int]) -> str:
    out = [f"{'IXZY'[(p[0] >> q & 1) + 2 * (p[1] >> q & 1)]}{q}" for q in range(max(p[0].bit_length(), p[1].bit_length())) if (p[0] | p[1]) >> q & 1]
    return ("-" if (p[2] - (p[0] & p[1]).bit_count()) % 4 == 2 else "") + (" ".join(out) or "1")


class _Solver:
    """Writes a Pauli word as a product of given ones. Rows are (x, z, phase, record); the record says which results give its value."""

    def __init__(self, rows: Sequence[tuple[int, int, int, int]], n: int):
        self.rows, self.n, self.echelon = rows, n, {}
        for k, r in enumerate(rows):
            v, used = r[0] | r[1] << n, 1 << k
            while v:
                top = v.bit_length()
                if top not in self.echelon:
                    self.echelon[top] = v, used
                    break
                v, used = v ^ self.echelon[top][0], used ^ self.echelon[top][1]

    def find(self, p: Sequence[int]) -> tuple[int, int] | None:
        """(bits of the rows, record with the sign in bit 0), or None."""
        v, used = p[0] | p[1] << self.n, 0
        while v:
            e = self.echelon.get(v.bit_length())
            if e is None:
                return None
            v, used = v ^ e[0], used ^ e[1]
        total, record, u = (0, 0, 0), 0, used
        while u:
            k = u.bit_length() - 1
            u ^= 1 << k
            total, record = product(total, self.rows[k][:3]), record ^ self.rows[k][3]
        return used, record ^ ((total[2] - p[2]) % 4 == 2)


class Tracker:
    """The stabilizers of a state and, for each, the results that fix its value. Bit 0 of a record is a constant sign, bit k + 1 is result k."""

    def __init__(self, n: int):
        self.n, self.rows = n, []  # rows: (x, z, phase, record)
        self._cache: _Solver | None = None
        self._last_value: dict[tuple[int, int, int], int] = {}
        self._keep, self._first = 0, 1 << 30  # results with logical values; first result of the present layer
        self.last: list[tuple[int, int, int, int]] = []

    def _solver(self) -> _Solver:
        if self._cache is None:
            self._cache = _Solver(self.rows, self.n)
        return self._cache

    def value(self, p: Any) -> int | None:
        """Which results give the value of this product? None if it is random."""
        found = self._solver().find(pauli(p))
        return None if found is None else found[1]

    def map(self, change: Any) -> None:
        self.rows = [(*change(r[:3]), r[3]) for r in self.rows]
        self.last, self._last_value = [], {}
        self._cache = None

    def _measure(self, p: tuple[int, int, int], record: int, keep: int = 0, logical: bool = False) -> int | None:
        """One measurement. Returns the record of a relation (whose results must give an even sum), or None for a random result."""
        hit = [k for k, r in enumerate(self.rows) if not commute(p, r)]
        if hit:
            pivot = min(hit, key=lambda k: (bool(self.rows[k][3] & keep), (self.rows[k][0] | self.rows[k][1]).bit_count()))
            row = self.rows[pivot]
            for k in hit:
                if k != pivot:
                    self.rows[k] = (*product(row[:3], self.rows[k][:3]), row[3] ^ self.rows[k][3])
            self.rows[pivot] = (*p, record)
            self._cache = None
            return None
        found = self._solver().find(p)
        if found is None:
            self.rows.append((*p, record))
            self._cache = None
            return None
        self._renew(p, record, found[0], logical)
        return found[1] ^ record

    def _renew(self, p: tuple[int, int, int], record: int, used: int, logical: bool = False) -> None:
        """Put p with a newer record in place of one of the rows whose product it is: the one with the oldest results, then one that is exact, then a
        logical one, and one of this layer last. If p itself is a logical word, the checks have to stay and an exact row goes first."""
        rows = [k for k in range(len(self.rows)) if used >> k & 1]
        same = [k for k in rows if self.rows[k][:2] == p[:2]]

        def age(k):
            r = self.rows[k][3] >> 1
            kind = 2 if r & self._keep >> 1 else (0 if logical else 1) if not r else 3 if r.bit_length() > self._first else (1 if logical else 0)
            return kind, r
        self.rows[(same or [min(rows, key=age)])[0]] = (*p, record)
        self._cache = None

    def reset(self, q: int, basis: str) -> None:
        """Set a qubit to 0 (Z) or + (X). What was known only together with this qubit is lost."""
        p, hidden = pauli({q: basis}), 1 << 20_100
        value = self.value(p)
        record = hidden if value is None else value
        self._measure(p, record)
        rows = [(*product(r[:3], p), r[3] ^ record) if (r[0] | r[1]) >> q & 1 else r for r in self.rows if r[:2] != p[:2]]
        tied = [r for r in rows if r[3] >= hidden]  # only products of two of these are still known
        self.rows = [r for r in rows if r[3] < hidden] + [(*product(tied[0][:3], r[:3]), tied[0][3] ^ r[3]) for r in tied[1:]] + [(*p, 0)]
        self.last, self._last_value = [], {}
        self._cache = None

    def layer(self, words: Sequence[tuple[int, int, int]], first: int, *, stabilizers: Sequence[tuple[int, int, int]] = (), keep: int = 0, logical: bool = False) -> list[int]:
        """Measure commuting words at the same time as results first, first + 1, ... Returns the relations, each as local as possible."""
        for i, a in enumerate(words):
            if any(not commute(a, b) for b in words[:i]):
                raise ValidationError("words that are measured together must commute")
        self._keep, self._first = keep, first
        before, old = _Solver(list(self.rows), self.n), list(self.rows)
        now = [(*w, 1 << (first + k + 1)) for k, w in enumerate(words)]
        plain = [r for r in (self._measure(w[:3], w[3], keep, logical) for w in now) if r is not None]
        candidates, given, fresh = [], 0, _Solver(now, self.n)
        both = _Solver(now + self.last, self.n) if stabilizers else fresh
        own = {s[:2] for s in stabilizers}
        for s in stabilizers:
            a, b = before.find(s), both.find(s)
            if a is None:
                self._last_value.pop(s, None)
            elif s in self._last_value:  # its last reading, even if this word is also a product of the others
                a = a[0], self._last_value[s]
            if a is not None and b is not None and b[1] >> (first + 1):
                candidates.append(a[1] ^ b[1])
                given += 1
            newest = b if b is not None and b[1] >> (first + 1) else a
            here = self._solver().find(s) if newest is not None else None
            if here is not None:
                self._last_value[s] = newest[1]
            if here is not None:  # keep each of these words as a row of its own
                rows = [k for k in range(len(self.rows)) if here[0] >> k & 1]
                free = [k for k in rows if self.rows[k][:2] == s[:2]] or [k for k in rows if self.rows[k][:2] not in own]
                if free:
                    self.rows[min(free, key=lambda k: self.rows[k][3] >> 1)] = (*s, newest[1])
                    self._cache = None
        for w in now:
            a = before.find(w)
            if a is not None:
                candidates.append(a[1] ^ w[3])
        for r in old:
            b = fresh.find(r)
            if b is not None:
                candidates.append(r[3] ^ b[1])
        if not logical:  # logical words commute with the last layer, whose values stay valid
            self.last = now
        chosen, span = [], {}

        def new(v):
            v >>= 1  # the sign does not matter for independence
            while v:
                e = span.get(v.bit_length())
                if e is None:
                    span[v.bit_length()] = v
                    return True
                v ^= e
            return False
        for r in [*candidates[:given], *sorted(candidates[given:], key=int.bit_count), *sorted(plain, key=int.bit_count)]:
            if len(chosen) < len(plain) and new(r):
                chosen.append(r)
        return chosen


# ------------------------------------------------------------------ circuits with noise
class Experiment:
    """Clifford gates, measurements of Pauli products and Pauli noise in the order in which they are written.

    All qubits start in an unknown state. ``detectors`` are the relations between results that hold without noise; ``observables`` are relations that
    contain a result of :meth:`known`, that is logical values that were known before."""

    def __init__(self, n: int):
        if not 1 <= n <= 2000:
            raise ResourceLimitExceeded("1 to 2000 qubits")
        self.n, self.ops, self.results = n, [], 0
        self.detectors: list[int] = []
        self.observables: list[int] = []
        self.where: list[tuple[int, int]] = []  # (layer, smallest qubit) of each detector
        self.tracker, self._known, self._layers = Tracker(n), 0, 0

    def _qubits(self, qubits: Any) -> list[int]:
        out = [qubits] if isinstance(qubits, int) else [int(q) for q in qubits]
        if any(not 0 <= q < self.n for q in out) or len(set(out)) < len(out):
            raise ValidationError("different qubits of the experiment are needed")
        return out

    def _change(self, name: str, a: int, b: int = 0) -> Any:
        A, B = 1 << a, 1 << b

        def h(p):
            x, z = p[0] & A, p[1] & A
            return p[0] & ~A | z, p[1] & ~A | x, (p[2] + 2 * bool(x and z)) % 4

        def s(p):  # X -> Y = i X Z
            return (p[0], p[1] ^ A, (p[2] + 1) % 4) if p[0] & A else p

        def cx(p):  # no sign appears in the form i^phase X^x Z^z
            return p[0] ^ (B if p[0] & A else 0), p[1] ^ (A if p[1] & B else 0), p[2]

        def cz(p):
            x, z = p[0], p[1]
            return x, z ^ (B if x & A else 0) ^ (A if x & B else 0), (p[2] + 2 * bool(x & A and x & B)) % 4
        return {"H": h, "S": s, "CX": cx, "CZ": cz}[name]

    def gate(self, name: str, *pairs: Any) -> "Experiment":
        """H and S on qubits, CX and CZ on pairs, all at the same time."""
        if name not in ("H", "S", "CX", "CZ"):
            raise ValidationError("the gates are H, S, CX and CZ")
        rows = [(q,) for q in self._qubits(pairs)] if name in "HS" else [tuple(p) for p in pairs]
        self._qubits([q for r in rows for q in r])
        for r in rows:
            self.tracker.map(self._change(name, *r))
            self.ops.append((name, r))
        return self

    def reset(self, qubits: Any, basis: str = "Z") -> "Experiment":
        if basis not in ("X", "Z"):
            raise ValidationError("the basis is X or Z")
        for q in self._qubits(qubits):
            self.tracker.reset(q, basis)
            self.ops.append(("R" + basis, (q,)))
        return self

    def noise1(self, qubits: Any, p: float) -> "Experiment":
        """X, Y or Z with p/3 each."""
        return self._noise([(q,) for q in self._qubits(qubits)], p, 0.75, 2)

    def noise2(self, pairs: Iterable[tuple[int, int]], p: float) -> "Experiment":
        """One of the 15 errors of two qubits with p/15 each."""
        return self._noise([tuple(x) for x in pairs], p, 15 / 16, 8)

    def _noise(self, groups, p, most, power):
        if not 0 <= p <= most:
            raise ValidationError(f"the chance of an error is between 0 and {most}")
        for g in groups:
            self._qubits(g)
        each = (1 - (1 - p / most) ** (1 / power)) / 2  # independent errors with the same total effect
        if p:
            for g in groups:
                words = [{q: c for q, c in zip(g, w) if c != "I"} for w in (("X", "Y", "Z") if len(g) == 1 else [a + b for a in "IXYZ" for b in "IXYZ"][1:])]
                self.ops += [("E", pauli(w), each) for w in words]
        return self

    def error(self, word: Any, p: float) -> "Experiment":
        """One Pauli word with chance p."""
        if not 0 <= p <= 1:
            raise ValidationError("a chance is between 0 and 1")
        self.ops.append(("E", self._word(word), p))
        return self

    def _word(self, word: Any) -> tuple[int, int, int]:
        p = pauli(word)
        if (p[0] | p[1]) >> self.n or not p[0] | p[1]:
            raise ValidationError("the word has qubits outside the experiment")
        return p

    def measure(self, words: Iterable[Any], *, flip: float = 0.0, stabilizers: Iterable[Any] = (), known: bool = False, final: bool = False) -> list[int]:
        """Measure commuting words at the same time; each result is read wrongly with chance ``flip``. Returns the numbers of the results.

        ``stabilizers``: words whose value follows from this and the last layer together, as in Floquet codes. ``known`` and ``final`` are for :meth:`known`."""
        if not 0 <= flip <= 1:
            raise ValidationError("a chance is between 0 and 1")
        rows, first = [self._word(w) for w in words], self.results
        if first + len(rows) > 20_000:
            raise ResourceLimitExceeded("more than 20000 results")
        found = self.tracker.layer(rows, first, stabilizers=[self._word(s) for s in stabilizers], keep=self._known, logical=known)
        self.ops += [("M", w, flip, first + k) for k, w in enumerate(rows)]
        self.results += len(rows)
        self._layers += 1
        if known:
            self._known |= sum(1 << (first + k + 1) for k in range(len(rows)))
            return list(range(first, first + len(rows)))  # what they are is not a relation to check
        if final:  # nobody reads logical values without errors, so they may not help the decoder
            self.observables += found
            return list(range(first, first + len(rows)))
        # relations with known values are observables; make as many as possible free of them
        pivots: dict[int, int] = {}
        for r in found:
            for bit, e in pivots.items():
                if r >> bit & 1:
                    r ^= e
            if r & self._known:
                pivots[(r & self._known).bit_length() - 1] = r
            else:
                self.detectors.append(r)
                newest = max(k for k in range(len(rows)) if r >> (first + k + 1) & 1)
                self.where.append((self._layers, ((rows[newest][0] | rows[newest][1]) & -(rows[newest][0] | rows[newest][1])).bit_length() - 1))
        self.observables += pivots.values()
        return list(range(first, first + len(rows)))

    def known(self, words: Iterable[Any], *, checks: Iterable[Any] = ()) -> list[int]:
        """Measure ``checks`` and then logical words, all without errors. The first call records the logical values; later calls compare them, and it is
        an error if a value was lost. Name the checks in the first call, otherwise their relations count as logical ones."""
        rows, checks = [self._word(w) for w in words], list(checks)
        if checks:
            self.measure(checks)
        start = not self._known
        if not start:
            for r in rows:
                value = self.tracker.value(r)
                if value is None:
                    raise ValidationError(f"the value of {word_text(r)} is lost: the schedule measures or destroys it")
                if not value & self._known:
                    raise ValidationError(f"the value of {word_text(r)} does not depend on what was known before")
        return self.measure(rows, known=start, final=not start)

    def followed(self) -> list[tuple[int, int, int]]:
        """Words whose values now carry the logical values that were known at the start."""
        out, span = [], {}
        for r in self.tracker.rows:
            v = r[3] & self._known
            while v and v.bit_length() in span:
                v ^= span[v.bit_length()]
            if v:
                span[v.bit_length()] = v
                out.append(r[:3])
        return out

    # -- faults
    def model(self, *, split: bool = True) -> DetectorModel:
        """Every fault with the relations it breaks, found by one pass from the end to the start. With ``split`` faults with more than two
        detectors are written as several that also occur alone, if possible, as matching needs it. ``new_edges`` counts faults for which a part had to be
        added that does not occur alone, ``unsplit`` those that stay as they are."""
        d, total = len(self.detectors), len(self.detectors) + len(self.observables)
        by_result = [0] * self.results
        for k, r in enumerate([*self.detectors, *self.observables]):
            r >>= 1
            while r:
                low = r & -r
                by_result[low.bit_length() - 1] |= 1 << k
                r ^= low
        fx, fz = [0] * self.n, [0] * self.n  # what an X or Z error at this point breaks

        def effect(p):
            out, m = 0, p[0] | p[1]
            while m:
                low = m & -m
                q = low.bit_length() - 1
                out ^= (fx[q] if p[0] & low else 0) ^ (fz[q] if p[1] & low else 0)
                m ^= low
            return out
        chances: dict[int, float] = {}

        def add(e, p):
            if e and p:
                q = chances.get(e, 0.0)
                chances[e] = p * (1 - q) + q * (1 - p)
        for op in reversed(self.ops):
            name = op[0]
            if name == "E":
                add(effect(op[1]), op[2])
            elif name == "M":
                p, mask = op[1], by_result[op[3]]
                add(mask, op[2])
                if effect(p):  # a relation that the measurement itself would disturb
                    raise ValidationError("a relation does not hold; this is an error of the package")
                m = p[0] | p[1]
                while m:
                    low = m & -m
                    q = low.bit_length() - 1
                    if p[1] & low:
                        fx[q] ^= mask
                    if p[0] & low:
                        fz[q] ^= mask
                    m ^= low
            elif name in ("RX", "RZ"):
                q = op[1][0]
                if (fz if name == "RZ" else fx)[q]:
                    raise ValidationError("a relation does not hold; this is an error of the package")
                fx[q] = fz[q] = 0
            elif name == "H":
                q = op[1][0]
                fx[q], fz[q] = fz[q], fx[q]
            elif name == "S":
                fx[op[1][0]] ^= fz[op[1][0]]
            elif name == "CX":
                a, b = op[1]
                fx[a] ^= fx[b]
                fz[b] ^= fz[a]
            else:
                a, b = op[1]
                fx[a] ^= fz[b]
                fx[b] ^= fz[a]
        if any(fx) or any(fz):
            raise ValidationError("a relation depends on the unknown state at the start; this is an error of the package")
        only = (1 << d) - 1
        bits = lambda v: tuple(k for k in range(v.bit_length()) if v >> k & 1)
        known = {e for e in chances if (e & only).bit_count() <= 2}
        by_detector: dict[int, list[int]] = {}
        for e in known:
            for k in bits(e & only):
                by_detector.setdefault(k, []).append(e)

        def pieces(e, depth):
            if e in known:
                return [e]
            if not e & only or depth == 0:
                return None
            first = (e & only & -(e & only)).bit_length() - 1
            for f in by_detector.get(first, ()):
                if not f & only & ~e:
                    rest = [] if e == f else pieces(e ^ f, depth - 1)
                    if rest is not None:
                        return [f, *rest]
            return None
        faults, self.unsplit, self.new_edges = [], 0, 0
        for e, p in chances.items():
            parts = [e]
            if split and (e & only).bit_count() > 2:
                found = pieces(e, 4)
                if found is None:  # one known part and a rest that is a new edge
                    self.new_edges += 1
                    found = next(([f, e ^ f] for k in bits(e & only) for f in by_detector.get(k, ()) if not f & only & ~e and ((e ^ f) & only).bit_count() <= 2), None)
                parts = found or [e]
                self.unsplit += found is None
            faults.append((p, tuple((bits(f & only), bits(f >> d)) for f in parts)))
        return DetectorModel(d, total - d, faults, {k: (float(q), float(layer)) for k, (layer, q) in enumerate(self.where)})

    # -- an independent way: follow the state itself
    def play(self, seed: int = 0, *, errors: Mapping[int, bool] | None = None, noise: bool = True) -> tuple[list[int], list[int], list[int]]:
        """One run with real random results: (results, broken detectors, broken observables). ``errors`` chooses the faults by position in ``ops``."""
        rng, t, out = np.random.default_rng(seed), Tracker(self.n), []
        for k, op in enumerate(self.ops):
            name = op[0]
            if name == "E":
                if errors.get(k, False) if errors is not None else noise and rng.random() < op[2]:
                    t.rows = [(*r[:3], r[3] ^ (not commute(op[1], r))) for r in t.rows]
                    t._cache = None
            elif name == "M":
                bit = int(rng.integers(2))
                relation = t._measure(op[1], bit)
                if relation is not None:  # the value was fixed: relation = value xor bit
                    bit ^= relation
                    t.rows = [(*r[:3], bit) if r[:3] == op[1] else r for r in t.rows]
                wrong = errors.get(k, False) if errors is not None else noise and rng.random() < op[2]
                out.append(bit ^ bool(wrong))
            elif name in ("RX", "RZ"):
                p = pauli({op[1][0]: name[1]})
                if t.value(p) is None:
                    t._measure(p, int(rng.integers(2)))
                if t.value(p):  # turn it over
                    flip = pauli({op[1][0]: "X" if name == "RZ" else "Z"})
                    t.rows = [(*r[:3], r[3] ^ (not commute(flip, r))) for r in t.rows]
                t._cache = None
            else:
                t.map(self._change(name, *op[1]))
        value = lambda r: (r & 1) ^ (sum(out[k] for k in range(len(out)) if r >> (k + 1) & 1) & 1)
        return out, [k for k, r in enumerate(self.detectors) if value(r)], [k for k, r in enumerate(self.observables) if value(r)]


# ------------------------------------------------------------------ rates
def best_decoder(model: DetectorModel) -> Any:
    """Union-find if all faults can be written as pairs of detectors, otherwise belief propagation with ordered statistics."""
    try:
        return UnionFindDecoder(model.graphlike())
    except FeatureNotAvailableError:
        return OSDDecoder(model)


def failure_rate(model: DetectorModel, *, decoder: Any = None, shots: int = 1000, seed: int = 0, keep: Any = None) -> dict[str, Any]:
    """Draw faults, decode, compare the logical values. ``keep(syndrome)`` can throw runs away (postselection); their share is reported."""
    from .qec_a9 import wilson
    if not 1 <= shots <= 10_000_000:
        raise ResourceLimitExceeded("shot budget")
    h, l, p = model.arrays()
    decoder = best_decoder(model) if decoder is None else decoder
    direct = getattr(decoder, "logical", None)  # decoders that predict the logical values themselves
    rng, wrong, kept, times = np.random.default_rng(seed), 0, 0, []
    from scipy import sparse
    hs, ls = sparse.csr_matrix(h.astype(np.int32)), sparse.csr_matrix(l.astype(np.int32))
    each = np.zeros(len(l), np.int64)
    for first in range(0, shots, 2000):
        faults = sparse.csr_matrix((rng.random((min(2000, shots - first), len(p))) < p).astype(np.int32))
        for s, t in zip(np.asarray((faults @ hs.T).todense()) % 2, np.asarray((faults @ ls.T).todense()) % 2):
            if keep is not None and not keep(s):
                continue
            kept += 1
            start = time.perf_counter()
            c = direct(s.astype(np.uint8)) if direct else decoder.decode(s.astype(np.uint8))
            times.append(time.perf_counter() - start)
            bad = c != t if direct else np.ones(len(l), bool) if c is None else (decoder.l[:, c.astype(bool)].sum(1) % 2) != t
            each += bad
            wrong += bool(bad.any())
    return {"shots": shots, "kept": kept, "logical_errors": wrong, "rate": wrong / kept if kept else math.nan, "interval95": wilson(wrong, kept) if kept else (0.0, 1.0),
            "each": (each / max(kept, 1)).tolist(), "median_latency_seconds": float(np.median(times)) if times else math.nan, "p99_latency_seconds": float(np.quantile(times, 0.99)) if times else math.nan,
            "decoder": getattr(decoder, "name", type(decoder).__name__), "faults": len(p), "detectors": len(h), "seed": seed}


def fewest_faults(model: DetectorModel, *, limit: int = 12) -> int | None:
    """Smallest number of faults that changes a logical value and breaks no relation, for faults on at most two detectors after splitting.

    This is a search for the shortest way in a graph; None if there is none up to ``limit``."""
    h, l, _ = model.graphlike().arrays()
    d, ways = len(h), {}
    for j in range(h.shape[1]):
        ends = [*np.flatnonzero(h[:, j]).tolist(), d, d][:2]
        o = sum(1 << int(k) for k in np.flatnonzero(l[:, j]))
        for a, b in (ends, ends[::-1]):
            ways.setdefault(a, set()).add((b, o))
    best = None
    for start in range(d + 1):
        seen, border, steps = {(start, 0)}, [(start, 0)], 0
        while border and steps < min(limit, best or limit):
            steps += 1
            new = []
            for v, o in border:
                for w, change in ways.get(v, ()):
                    s = (w, o ^ change)
                    if s not in seen:
                        seen.add(s)
                        new.append(s)
            if any(v == start and o for v, o in new):
                best = steps if best is None else min(best, steps)
                break
            border = new
    return best


@dataclass(frozen=True)
class Noise:
    """Chances of errors per step: on waiting or one-qubit gates, on two-qubit gates, on reading and on preparing."""

    idle: float = 0.0
    pair: float = 0.0
    read: float = 0.0
    start: float = 0.0

    @classmethod
    def same(cls, p: float) -> "Noise":
        return cls(p, p, p, p)


__all__ = ["pauli", "product", "commute", "word_text", "Tracker", "Experiment", "best_decoder", "failure_rate", "fewest_faults", "Noise"]
