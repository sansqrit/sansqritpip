"""Gauge fixing, careful preparation of T states, and two more decoders.

    code = reed_muller_15()                  # one gauge allows T on every qubit, the other H
    CosetDecoder(rotated_surface(5), 0.1)    # adds up all errors with the same effect, exactly
    NeuralDecoder(model).train(100_000)      # learns from simulated runs

Both decoders have ``logical(syndrome)``: they predict which logical values are flipped, not a correction.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .faults_a36 import Experiment, Noise
from .qec_a22 import CSSCode, DetectorModel, bacon_shor, gf2_rank


def _solve(rows: np.ndarray, wanted: np.ndarray) -> np.ndarray | None:
    """x with rows x = wanted (mod 2), or None."""
    a = np.concatenate([rows % 2, wanted.reshape(-1, 1) % 2], axis=1).astype(np.uint8)
    pivots, r = [], 0
    for c in range(rows.shape[1]):
        hit = np.flatnonzero(a[r:, c])
        if not len(hit):
            continue
        a[[r, r + hit[0]]] = a[[r + hit[0], r]]
        others = np.flatnonzero(a[:, c])
        a[others[others != r]] ^= a[r]
        pivots.append(c)
        r += 1
        if r == len(a):
            break
    if a[r:, -1].any():
        return None
    x = np.zeros(rows.shape[1], np.uint8)
    x[pivots] = a[:r, -1]
    return x


def _independent(rows: Any, given: Any = ()) -> np.ndarray:
    """The rows that are not products of ``given`` and earlier rows."""
    seen, out = [np.asarray(r, np.uint8) for r in given], []
    for r in rows:
        if gf2_rank(np.array([*seen, r])) > len(seen):
            seen.append(np.asarray(r, np.uint8))
            out.append(np.asarray(r, np.uint8))
    return np.array(out, np.uint8)


# ------------------------------------------------------------------ gauge fixing
class GaugeCode:
    """A code with spare (gauge) qubits. Measuring its Z gauge words, or its X gauge words, turns it into one of two ordinary codes with the same logical
    qubit. ``fixers`` are the words that turn a wrong result right without touching checks or logical values."""

    def __init__(self, name: str, sx: Any, sz: Any, gx: Any, gz: Any, lx: Any, lz: Any):
        self.name = name
        self.sx, self.sz, self.gx, self.gz = (np.atleast_2d(np.asarray(m, np.uint8)) for m in (sx, sz, gx, gz))
        self.lx, self.lz = (np.asarray(v, np.uint8).reshape(-1) for v in (lx, lz))
        self.n = len(self.lx)
        even = lambda a, b: not (a.astype(int) @ b.T % 2).any()
        x, z = np.vstack([self.sx, self.gx]), np.vstack([self.sz, self.gz])
        if not (even(self.sx, z) and even(x, self.sz) and even(self.lx[None], z) and even(x, self.lz[None]) and self.lx.astype(int) @ self.lz % 2 == 1):
            raise ValidationError("checks, gauge words and logical words do not fit together")
        if gf2_rank(x) < len(x) or gf2_rank(z) < len(z):
            raise ValidationError("the words must be independent")
        if len(self.gx) != len(self.gz) or len(self.sx) + len(self.sz) + len(self.gx) + 1 != self.n:
            raise ValidationError("the numbers of checks and gauge words do not fit to one logical qubit")
        self.fixers = {"Z": self._fixers(self.gx, self.sx, self.gz), "X": self._fixers(self.gz, self.sz, self.gx)}

    def _fixers(self, own, checks, wanted):
        """For each word of ``wanted`` a product of ``own`` words that anticommutes with it alone."""
        table = wanted.astype(int) @ own.T % 2
        out = []
        for k in range(len(wanted)):
            c = _solve(table, np.eye(len(wanted), dtype=np.uint8)[k])
            if c is None:
                raise ValidationError("the gauge words do not form pairs")
            out.append(c.astype(int) @ own % 2)
        return np.array(out, np.uint8)

    def checks(self, basis: str) -> list[dict[int, str]]:
        """Checks of the ordinary code after the Z or X gauge words were fixed."""
        rows = [(self.sx, "X"), (self.sz, "Z"), (self.gz, "Z") if basis == "Z" else (self.gx, "X")]
        return [{int(q): c for q in np.flatnonzero(r)} for m, c in rows for r in m]

    # -- on a full state
    def _act(self, state, word, kind):
        mask = sum(1 << int(q) for q in np.flatnonzero(word))
        index = np.arange(len(state))
        if kind == "X":
            return state[index ^ mask]
        from .layouts_a35 import _popcount
        return state * (1 - 2 * (_popcount((index & mask).astype(np.uint64)).astype(int) & 1))

    def encode(self, amplitudes: Sequence[complex], basis: str = "Z") -> np.ndarray:
        """Logical state a|0> + b|1> with all checks and the gauge words of ``basis`` at +1."""
        if self.n > 20:
            raise ResourceLimitExceeded("up to 20 qubits")
        zero = np.zeros(1 << self.n, complex)
        zero[0] = 1
        for w in (*self.sx, *(self.gx if basis == "X" else [])):
            zero = zero + self._act(zero, w, "X")
        zero /= np.linalg.norm(zero)
        out = amplitudes[0] * zero + amplitudes[1] * self._act(zero, self.lx, "X")
        return out / np.linalg.norm(out)

    def fix(self, state: Any, basis: str, *, seed: int = 0) -> tuple[np.ndarray, list[int]]:
        """Measure the gauge words of one kind, turn wrong results right. Returns the state and the results."""
        rng, state, results = np.random.default_rng(seed), np.asarray(state, complex), []
        words = self.gz if basis == "Z" else self.gx
        for w in words:
            turned = self._act(state, w, basis)
            chance = (1 + np.vdot(state, turned).real) / 2
            r = int(rng.random() >= chance)
            state = state + (1 - 2 * r) * turned
            state = state / np.linalg.norm(state)
            results.append(r)
        for r, f in zip(results, self.fixers[basis]):
            if r:
                state = self._act(state, f, "X" if basis == "Z" else "Z")
        return state, results


def reed_muller_15() -> GaugeCode:
    """15 qubits, distance 3. With the Z gauge fixed, T-dagger on every qubit is a logical T; H on every qubit is a logical H and exchanges the gauges."""
    bits = np.array([[q >> k & 1 for q in range(1, 16)] for k in range(4)], np.uint8)
    pairs = np.array([bits[a] & bits[b] for a, b in combinations(range(4), 2)], np.uint8)
    return GaugeCode("Reed-Muller 15", bits, bits, pairs, pairs, np.ones(15), np.ones(15))


def gauge_bacon_shor(size: int = 3) -> GaugeCode:
    """The Bacon-Shor code on a square, whose gauge words have two qubits each."""
    c = bacon_shor(size, size)
    sx, sz = _independent(c.hx), _independent(c.hz)
    return GaugeCode(f"Bacon-Shor {size}", sx, sz, _independent(c.gauge_x, sx), _independent(c.gauge_z, sz), c.lx[0], c.lz[0])


def gauge_switch(code: GaugeCode, noise: Noise = Noise(), *, rounds: int = 3, known: str = "Z") -> Experiment:
    """Z gauge, X gauge, Z gauge, each for some rounds, with a logical value that must survive both changes."""
    if known not in ("X", "Z") or not 1 <= rounds <= 50:
        raise ValidationError("X or Z and 1 to 50 rounds")
    e, z, x = Experiment(code.n), code.checks("Z"), code.checks("X")
    word = [{int(q): known for q in np.flatnonzero(code.lz if known == "Z" else code.lx)}]
    e.known(word, checks=z)
    for checks in (z, x, z):
        for _ in range(rounds):
            e.noise1(range(code.n), noise.idle)
            e.measure(checks, flip=noise.read)
    e.known(word, checks=z)
    return e


# ------------------------------------------------------------------ T states that check themselves
_STEANE = ((0, 2, 4, 6), (1, 2, 5, 6), (3, 4, 5, 6))


@dataclass(frozen=True)
class CultivationStep:
    name: str
    qubits: tuple[int, ...]


class Cultivation:
    """A T state in the seven-qubit colour code. It is made by a plain, unprotected circuit and then asked ``checks`` times whether it is a T state:
    T-dagger on every qubit, a joint X measurement of all seven with a chain of helpers, T on every qubit. Runs with any wrong result are thrown away.

    Noise: after each gate, reset and before each reading one Pauli error with chance p (p/3 or p/15 each). At the end the checks of the code are measured
    without noise and runs with a wrong check are thrown away too; in a real machine this is the next stage, which also makes errors."""

    def __init__(self, checks: int = 1, helpers: int = 7):
        if not 0 <= checks <= 3 or helpers not in (1, 7):
            raise ValidationError("0 to 3 checks, with 1 or 7 helper qubits")
        self.n, self.checks, self.helpers = 7 + helpers, checks, helpers
        s: list[CultivationStep] = []
        add = lambda name, *q: s.append(CultivationStep(name, q))
        # encoder: qubit 2 holds the state, X2 X4 X5 is the logical X, then the three X checks are added. S on all qubits is a logical S-dagger here, so
        # the state that passes the check below is T-dagger|+>
        add("H", 2)
        add("Tdg", 2)
        for q in (4, 5):
            add("CX", 2, q)
        for row, lead in zip(_STEANE, (0, 1, 3)):
            add("H", lead)
            for q in row:
                if q != lead:
                    add("CX", lead, q)
        for _ in range(checks):
            for q in range(7):
                add("Tdg", q)
            h = list(range(7, self.n))
            add("R", *h)
            add("H", h[0])
            if helpers == 7:
                chain = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
                for a, b in chain:
                    add("CX", h[a], h[b])
                for q in range(7):
                    add("CX", h[q], q)
                for a, b in reversed(chain):
                    add("CX", h[a], h[b])
            else:
                for q in range(7):
                    add("CX", h[0], q)
            add("H", h[0])
            for q in h:
                add("M", q)
            for q in range(7):
                add("T", q)
        self.steps = s
        self.faults = self._list()
        self.ideal = self._run([None])[0][0]
        self.goal, self.other = self._basis()

    def _list(self) -> list[tuple[int, dict[int, str], float]]:
        """All single errors: (step after or, for readings, before which it happens, letters, share of p)."""
        out = []
        for k, s in enumerate(self.steps):
            if s.name == "CX":
                a, b = s.qubits
                out += [(k, {q: c for q, c in ((a, x), (b, y)) if c != "I"}, 1 / 15) for x in "IXYZ" for y in "IXYZ" if x + y != "II"]
            else:
                out += [(k, {q: c}, 1 / 3) for q in s.qubits for c in "XYZ"]
        return out

    def _run(self, sets: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """States of the seven qubits (not normalised) and chance that all results are right, for several sets of faults at once."""
        from .quantum.matrices import gate_matrix
        b, n = len(sets), self.n
        v = np.zeros((b,) + (2,) * n, complex)
        v[(slice(None),) + (0,) * n] = 1
        axis = lambda q: 1 + q
        one = {g: gate_matrix(g, [], 1) for g in ("H", "T", "Tdg", "X", "Y", "Z")}

        def apply(v, m, q):
            return np.moveaxis(np.tensordot(m, v, axes=(1, axis(q))), 0, axis(q))
        by_step: dict[int, list[tuple[int, dict[int, str]]]] = {}
        for j, faults in enumerate(sets):
            for f in faults or ():
                by_step.setdefault(f[0], []).append((j, f[1]))

        def errors(k):
            for j, letters in by_step.get(k, ()):
                for q, c in letters.items():
                    v[j] = np.moveaxis(np.tensordot(one[c], v[j], axes=(1, q)), 0, q)
        for k, s in enumerate(self.steps):
            if s.name == "M":
                errors(k)
                cut = [slice(None)] * (n + 1)
                cut[axis(s.qubits[0])] = 1
                v[tuple(cut)] = 0
            elif s.name == "R":  # the helpers are in 0 here, as all other results were thrown away
                errors(k)
            else:
                if s.name == "CX":
                    a, c = s.qubits
                    cut = [slice(None)] * (n + 1)
                    cut[axis(a)] = 1
                    part = v[tuple(cut)]
                    v[tuple(cut)] = np.flip(part, axis=axis(c) - (axis(c) > axis(a))).copy()
                else:
                    v = apply(v, one[s.name], s.qubits[0])
                errors(k)
        return v.reshape((b, 128, -1))[:, :, 0], (abs(v.reshape(b, -1)) ** 2).sum(1)

    def _project(self, states: np.ndarray) -> np.ndarray:
        """Keep the part for which all six checks are right."""
        out, index = states, np.arange(128)
        for row in _STEANE:
            mask = sum(1 << (6 - q) for q in row)
            out = (out + out[:, index ^ mask]) / 2
            sign = np.array([1 - 2 * ((i & mask).bit_count() & 1) for i in index])
            out = (out + out * sign) / 2
        return out

    def _basis(self):
        """The wanted logical state and the one orthogonal to it."""
        index = np.arange(128)
        zero = np.zeros((1, 128), complex)
        zero[0, 0] = 1
        zero = self._project(zero)
        zero = (zero / np.linalg.norm(zero))[0]
        one = zero[index ^ 127]
        t = np.exp(1j * np.pi / 4)
        good, bad = (zero + t * one) / math.sqrt(2), (zero - t * one) / math.sqrt(2)
        turned = (zero + t.conjugate() * one) / math.sqrt(2), (zero - t.conjugate() * one) / math.sqrt(2)
        return max(((good, bad), (bad, good), turned, turned[::-1]), key=lambda p: abs(np.vdot(p[0], self.ideal)))

    def outcome(self, sets: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        """For each set of faults: chance to be kept, and chance to be kept with the wrong logical state."""
        states = np.concatenate([self._project(self._run(sets[k:k + 64])[0]) for k in range(0, len(sets), 64)])
        wrong = abs(states @ self.other.conj()) ** 2
        return wrong + abs(states @ self.goal.conj()) ** 2, wrong

    @cached_property
    def singles(self) -> tuple[np.ndarray, np.ndarray]:
        """``outcome`` for every single fault."""
        return self.outcome([[f] for f in self.faults])

    @property
    def first_order(self) -> float:
        """The part of the logical error that is proportional to p, from all single faults."""
        return float(self.singles[1] @ np.array([f[2] for f in self.faults]))

    def rate(self, p: float, *, samples: int = 2000, seed: int = 0, most: int = 4) -> dict[str, Any]:
        """Logical error of kept runs for noise p. No and single faults are counted exactly; sets of 2 to ``most`` faults are drawn, the rest is a limit."""
        if not 0 < p <= 0.05 or not 100 <= samples <= 200_000 or not 1 <= most <= 6:
            raise ValidationError("p up to 0.05, 100 to 200000 samples and at most 6 faults")
        places: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        for k, (step, letters, _) in enumerate(self.faults):
            s = self.steps[step]
            places.setdefault((step, () if s.name == "CX" else tuple(letters)), []).append(k)
        spots, n = list(places.values()), len(places)
        chance = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(most + 1)]
        rng = np.random.default_rng(seed)
        keep0, wrong0 = self.outcome([None])
        share = np.array([f[2] for f in self.faults])
        keep1, wrong1 = self.singles
        kept, wrong, spread = chance[0] * keep0[0] + chance[1] * float(keep1 @ share) / n, chance[0] * wrong0[0] + chance[1] * float(wrong1 @ share) / n, 0.0
        orders = {1: float(wrong1 @ share)}
        for k in range(2, most + 1):
            sets = [[self.faults[int(rng.choice(spots[j]))] for j in rng.choice(n, k, replace=False)] for _ in range(max(100, samples // (k - 1)))]
            a, b = self.outcome([sorted(s, key=lambda f: f[0]) for s in sets])
            kept, wrong = kept + chance[k] * a.mean(), wrong + chance[k] * b.mean()
            spread += (chance[k] * b.std() / math.sqrt(len(sets))) ** 2
            orders[k] = float(b.mean() * math.comb(n, k))
        rest = 1 - sum(chance)
        return {"p": p, "kept": kept, "logical_error": wrong / kept, "standard_error": math.sqrt(spread) / kept, "limit_of_the_rest": max(rest, 0.0) / kept, "places": n, "orders": orders, "qubits": self.n, "steps": len(self.steps)}


# ------------------------------------------------------------------ all errors with the same effect
class CosetDecoder:
    """The most likely logical effect under independent X, Y and Z errors of p/3 each on every qubit, by adding up all errors that differ by checks.

    The sum is a network with one index per check, contracted exactly check by check. The cost grows with 2^width; for a rotated surface code the width is
    about its distance. Perfect syndromes only. Nothing is cut off: a code that is too wide is refused."""

    name = "coset sum"

    def __init__(self, code: CSSCode, p: float, *, max_width: int = 16):
        if not 0 < p < 0.75 or code.k > 3:
            raise ValidationError("a chance between 0 and 0.75 and at most 3 logical qubits")
        self.code, self.p = code, p
        self.hx, self.hz = _independent(code.hx), _independent(code.hz)
        self.checks = len(self.hx) + len(self.hz)
        rows = np.vstack([np.hstack([self.hx, 0 * self.hx]), np.hstack([0 * self.hz, self.hz])]).astype(np.uint8)  # as (x part, z part)
        n = code.n
        self.touch = [np.flatnonzero(rows[:, q] | rows[:, n + q]).tolist() for q in range(n)]
        self._bits = [(rows[t, q], rows[t, n + q]) for q, t in enumerate(self.touch)]
        order, sets, left = [], [set(t) for t in self.touch], set(range(len(rows)))
        self.width = 0
        while left:
            size = lambda c: len(set().union(*(s for s in sets if c in s)) or {c})
            c = min(left, key=lambda c: (size(c), c))
            joined = set().union(*(s for s in sets if c in s)) - {c}
            self.width = max(self.width, len(joined) + 1)
            sets = [s for s in sets if c not in s] + [joined]
            order.append(c)
            left.remove(c)
        if self.width > max_width:
            raise ResourceLimitExceeded(f"this code needs tables with 2^{self.width} entries")
        self.order = order
        self.chance = np.array([[1 - p, p / 3], [p / 3, p / 3]])  # [x][z]
        k = code.k
        self.effects = [(np.array([e >> j & 1 for j in range(k)], np.uint8), np.array([e >> (k + j) & 1 for j in range(k)], np.uint8)) for e in range(4**k)]

    def error_for(self, syndrome_x: np.ndarray, syndrome_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Some error with the given results of the X checks and of the Z checks."""
        z, x = _solve(self.code.hx, np.asarray(syndrome_x, np.uint8)), _solve(self.code.hz, np.asarray(syndrome_z, np.uint8))
        if x is None or z is None:
            raise ValidationError("no error gives this syndrome")
        return x, z

    def chances(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Chance of the error (x, z) times each logical word, summed over all products of checks."""
        shifts = np.array([[(x + a.astype(int) @ self.code.lx) % 2, (z + b.astype(int) @ self.code.lz) % 2] for a, b in self.effects])  # effect, part, qubit
        tensors = []
        for q, t in enumerate(self.touch):
            grid = np.indices((2,) * len(t)).reshape(len(t), -1) if t else np.zeros((0, 1), int)
            gx, gz = (np.asarray(b, int) @ grid % 2 for b in self._bits[q])
            values = self.chance[(shifts[:, 0, q, None] + gx) % 2, (shifts[:, 1, q, None] + gz) % 2]
            tensors.append((t, values.reshape((len(shifts),) + (2,) * len(t))))
        for c in self.order:
            mine, rest = [x for x in tensors if c in x[0]], [x for x in tensors if c not in x[0]]
            names = sorted(set().union(*(t for t, _ in mine)))
            total = 1.0
            for t, v in mine:
                shape = [v.shape[0]] + [2 if i in t else 1 for i in names]
                total = total * np.transpose(v, [0] + [1 + t.index(i) for i in names if i in t]).reshape(shape)
            tensors = [*rest, ([i for i in names if i != c], total.sum(1 + names.index(c)))]
        out = np.ones(len(shifts))
        for _, v in tensors:
            out = out * v.reshape(len(shifts))
        return out

    def decode(self, syndrome_x: Any, syndrome_z: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A correction (x part, z part) in the most likely class, and the chance of each class."""
        x, z = self.error_for(syndrome_x, syndrome_z)
        w = self.chances(x, z)
        a, b = self.effects[int(np.argmax(w))]
        return (x + a.astype(int) @ self.code.lx) % 2, (z + b.astype(int) @ self.code.lz) % 2, w / w.sum()


def compare_with_coset(code: CSSCode, p: float, *, shots: int = 1000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """The same random X, Y, Z errors for the coset sum and for belief propagation with ordered statistics."""
    import time

    from .qec_a22 import OSDDecoder, depolarizing_model
    from .qec_a9 import wilson
    if not 1 <= shots <= 1_000_000:
        raise ResourceLimitExceeded("shot budget")
    best, model = CosetDecoder(code, p), depolarizing_model(code, p)
    other, rng = OSDDecoder(model), np.random.default_rng(seed)
    h, l, chance = model.arrays()
    wrong, times = {"coset sum": 0, other.name: 0}, {"coset sum": [], other.name: []}
    m = len(code.hz)
    # the detector order of depolarizing_model is found by looking at it: Z checks see X errors
    draw = rng.random((shots, code.n))
    x, z = (draw < 2 * p / 3).astype(np.uint8), ((draw >= p / 3) & (draw < p)).astype(np.uint8)
    for ex, ez in zip(x, z):
        sx, sz = code.hx.astype(int) @ ez % 2, code.hz.astype(int) @ ex % 2
        t = time.perf_counter()
        cx, cz, _ = best.decode(sx, sz)
        times["coset sum"].append(time.perf_counter() - t)
        wrong["coset sum"] += bool((code.lz.astype(int) @ (cx ^ ex) % 2).any() or (code.lx.astype(int) @ (cz ^ ez) % 2).any())
        full = np.concatenate([sz, sx]).astype(np.uint8)
        t = time.perf_counter()
        c = other.decode(full)
        times[other.name].append(time.perf_counter() - t)
        flips = np.concatenate([code.lz.astype(int) @ ex % 2, code.lx.astype(int) @ ez % 2])
        wrong[other.name] += c is None or bool(((l[:, c.astype(bool)].sum(1) % 2) != flips).any())
    assert h.shape[0] == m + len(code.hx)
    return {k: {"rate": wrong[k] / shots, "interval95": wilson(wrong[k], shots), "median_latency_seconds": float(np.median(times[k])), "p99_latency_seconds": float(np.quantile(times[k], 0.99)), "shots": shots} for k in wrong}


# ------------------------------------------------------------------ learned from simulated runs
class NeuralDecoder:
    """Two hidden layers that predict from the broken relations which logical values are flipped. Trained with runs of the model itself, in NumPy.

    It knows nothing about the code. It is only as good as its training runs, for the noise and the number of rounds it has seen."""

    def __init__(self, model: DetectorModel, *, hidden: int = 128, seed: int = 0):
        self.h, self.l, self.p = model.arrays()
        if len(self.h) > 2000 or not 4 <= hidden <= 1024:
            raise ResourceLimitExceeded("up to 2000 relations and 1024 hidden units")
        rng, sizes = np.random.default_rng(seed), [len(self.h), hidden, hidden, len(self.l)]
        self.weights = [rng.normal(0, math.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.offsets = [np.zeros(b) for b in sizes[1:]]
        self.name, self.trained, self.seed, self.seconds = f"network {hidden}+{hidden}", 0, seed, 0.0

    def draw(self, shots: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        faults = (rng.random((shots, len(self.p))) < self.p).astype(np.float32)
        return (faults @ self.h.T.astype(np.float32)) % 2, (faults @ self.l.T.astype(np.float32)) % 2

    def _forward(self, x):
        layers = [x * 2.0 - 1.0]
        for k, (w, b) in enumerate(zip(self.weights, self.offsets)):
            y = layers[-1] @ w + b
            layers.append(np.maximum(y, 0) if k < 2 else y)
        return layers

    def train(self, shots: int = 100_000, *, batch: int = 256, rate: float = 1e-3, seed: int = 1) -> list[float]:
        """New random runs in every step, so no run is seen twice. Returns the mean loss of each tenth of the training."""
        import time
        if not batch <= shots <= 50_000_000 or not 8 <= batch <= 8192:
            raise ResourceLimitExceeded("training budget")
        start, rng = time.perf_counter(), np.random.default_rng([self.seed, seed])
        parts = self.weights + self.offsets
        first, second, losses = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts], []
        steps = shots // batch
        for t in range(1, steps + 1):
            x, y = self.draw(batch, rng)
            layers = self._forward(x)
            chance = 1 / (1 + np.exp(-np.clip(layers[-1], -30, 30)))
            losses.append(float(-(y * np.log(chance + 1e-12) + (1 - y) * np.log(1 - chance + 1e-12)).mean()))
            g, grads_w, grads_b = (chance - y) / batch, [None] * 3, [None] * 3
            for k in (2, 1, 0):
                grads_w[k], grads_b[k] = layers[k].T @ g, g.sum(0)
                if k:
                    g = (g @ self.weights[k].T) * (layers[k] > 0)
            step = rate * min(1.0, 2 * (1 - t / (steps + 1)))
            for p, d, a, b in zip(parts, grads_w + grads_b, first, second):
                a += 0.1 * (d - a)
                b += 0.001 * (d * d - b)
                p -= step * (a / (1 - 0.9**t)) / (np.sqrt(b / (1 - 0.999**t)) + 1e-8)
        self.trained += steps * batch
        self.seconds += time.perf_counter() - start
        cut = max(1, len(losses) // 10)
        return [float(np.mean(losses[k:k + cut])) for k in range(0, len(losses), cut)]

    def logical(self, syndrome: Any) -> np.ndarray:
        return (self._forward(np.atleast_2d(np.asarray(syndrome, float)))[-1] > 0).astype(np.uint8).reshape(-1)


class BestTable:
    """The best possible answer for every syndrome, from all sets of faults of a small model. A yardstick for other decoders."""

    name = "best possible"

    def __init__(self, model: DetectorModel, *, max_detectors: int = 20):
        self.h, self.l, p = model.arrays()
        d, k = self.h.shape[0], self.l.shape[0]
        if d + k > max_detectors + 2 or d > max_detectors:
            raise ResourceLimitExceeded(f"up to {max_detectors} relations")
        table = np.zeros(1 << (d + k))
        table[0] = 1.0
        index = np.arange(len(table))
        for j in range(self.h.shape[1]):
            effect = sum(1 << int(i) for i in np.flatnonzero(self.h[:, j])) | sum(1 << (d + int(i)) for i in np.flatnonzero(self.l[:, j]))
            table = (1 - p[j]) * table + p[j] * table[index ^ effect]
        table = table.reshape(1 << k, 1 << d)
        self.best, self.d, self.k = table.argmax(0), d, k
        self.failure = float(1 - table.max(0).sum())  # exact failure rate of the best decoder

    def logical(self, syndrome: Any) -> np.ndarray:
        b = int(self.best[sum(1 << int(i) for i in np.flatnonzero(syndrome))])
        return np.array([b >> j & 1 for j in range(self.k)], np.uint8)


# ------------------------------------------------------------------ what is there
@lru_cache(maxsize=1)
def code_library() -> tuple[dict[str, Any], ...]:
    """All code families of the package with a small example: where they are, n, k, distance and how the distance is known."""
    from . import qec_a22 as q
    rows = []

    def add(name, call, code, distance, known):
        rows.append({"family": name, "call": call, "n": code.n, "k": code.k, "distance": distance, "distance_from": known, "largest_check": code.parameters()["largest_check"]})
    add("rotated surface", "qec_a22.rotated_surface(3)", q.rotated_surface(3), 3, "all smaller errors tried")
    add("rotated surface", "qec_a22.rotated_surface(5)", q.rotated_surface(5), 5, "all smaller errors tried")
    add("colour", "qec_a22.color_code(5)", q.color_code(5), 5, "all smaller errors tried")
    add("Bacon-Shor", "qec_a22.bacon_shor(3, 3)", q.bacon_shor(3, 3), 3, "construction")
    add("hypergraph product", "qec_a22.hypergraph_code(h, h)", q.hypergraph_code([[1, 1, 0], [0, 1, 1], [1, 0, 1]], [[1, 1, 0], [0, 1, 1], [1, 0, 1]]), 3, "all smaller errors tried")
    add("bivariate bicycle", "qec_a22.gross_family('72')", q.gross_family("72"), 6, "all smaller errors tried")
    return tuple(rows)


def library_example(p: float = 0.05, *, shots: int = 2000, seed: int = 0) -> list[dict[str, Any]]:
    """The same X, Y, Z errors on codes of the library, decoded, next to qubits without a code. One round, perfect checks: better than any real machine."""
    from . import qec_a22 as q
    from .faults_a36 import failure_rate
    if not 0 < p < 0.5:
        raise ValidationError("a chance between 0 and 0.5")
    rows = []
    for name, code in (("rotated surface 3", q.rotated_surface(3)), ("rotated surface 5", q.rotated_surface(5)), ("colour 5", q.color_code(5)), ("bivariate bicycle 72", q.gross_family("72"))):
        model = q.depolarizing_model(code, p)
        r = failure_rate(model, decoder=q.OSDDecoder(model), shots=shots, seed=seed)
        bare = 1 - (1 - p) ** code.k
        rows.append({"code": name, "qubits": code.n, "logical_qubits": code.k, "rate": r["rate"], "interval95": r["interval95"], "without_code": bare, "gain": bare / r["rate"] if r["rate"] else math.inf, "median_latency_seconds": r["median_latency_seconds"], "p99_latency_seconds": r["p99_latency_seconds"], "decoder": r["decoder"]})
    return rows


__all__ = ["GaugeCode", "reed_muller_15", "gauge_bacon_shor", "gauge_switch", "CultivationStep", "Cultivation", "CosetDecoder", "compare_with_coset", "NeuralDecoder", "BestTable", "code_library", "library_example"]
